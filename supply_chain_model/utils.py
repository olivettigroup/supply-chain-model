import numpy as np
from scipy.optimize import root_scalar, least_squares
from scipy.stats import norm

# Parameters to generate random cost curves. Taken from global Cu cost curve from S&P
MINE_DISTRIBUTION_MEAN = np.array([-7.6971, 0.323])
MINE_DISTRIBUTION_COV = np.array([[ 4.6362, -0.0874],
                                  [-0.0874,  0.0164]])
MINE_DISTRIBUTION_COST_MIN = 0.0647

# A plant supplies nothing below MIN_PRICE_FACTOR * its cost, and switches on along a smootherstep
# that reaches its capacity at its cost (plant_quantities)
MIN_PRICE_FACTOR = 0.8

# Numerical guard only: a plant's total cost can never fall below this fraction of its cost at last
# year's upstream prices, however low the upstream prices the solver probes. Without it, a plant with a
# negative conversion cost would get a negative total cost and the curve would return nan.
# SupplyChain.solve_prices warns if it binds at a solved price.
MIN_COST_FACTOR = 0.05

# A stage's market counts as cleared when supply - demand is within this fraction of its capacity.
# SupplyChain.solve_prices warns otherwise.
CLEARING_TOLERANCE = 1e-6

# Truncation of a sector's fate curve, in standard deviations past the mean lifetime: what would return
# later is spread back over the ages kept by the rescaling. A numerical guard, not a model parameter.
FATE_CURVE_SDS = 4

def generate_cost_curve(n_plants, total_capacity=300, cost_bounds=(1000, 5000), rng=None, cost_quantiles=None,
                        capacity_log_sd=None):
    """Randomly generates a number of plants for any supply chain stage

    Capacities and costs are drawn jointly from a distribution fitted to the global copper cost curve,
    then the costs are rescaled linearly: either onto cost_bounds (the cheapest plant at the lower
    bound, the dearest at the upper), or so that two percentiles of the drawn costs hit given values.

    Args:
        n_plants (int): Number of plants to generate
        total_capacity (float, optional): Total capacity to distribute among the plants. Defaults to 300.
        cost_bounds (tuple, optional): Bounds for the generated costs. Defaults to (1000, 5000).
        rng (numpy.random.Generator, optional): Random generator, for reproducible draws. Defaults to a
            fresh unseeded one.
        cost_quantiles (tuple, optional): ((q_low, cost_low), (q_high, cost_high)): the q_low-th and
            q_high-th percentiles (0-100) of the costs land exactly on cost_low and cost_high (a single
            plant gets cost_low). Replaces cost_bounds when given. Costs outside the two percentiles
            follow the drawn shape, unclipped.
        capacity_log_sd (float, optional): Standard deviation of log capacity, i.e. how uneven plant
            sizes are. The correlation between capacity and cost stays that of the copper fit. Defaults
            to the copper fit's own (about 2.15, which can put a fifth of the capacity in one plant).

    Returns:
        arrays: Arrays of length n_plants for capacities and costs
    """

    if rng is None:
        rng = np.random.default_rng()
    
    cov = MINE_DISTRIBUTION_COV
    if capacity_log_sd is not None:
        scale = capacity_log_sd/np.sqrt(cov[0, 0])
        cov = cov*np.array([[scale**2, scale], [scale, 1.0]])

    # Generate random samples in log space
    samples = rng.multivariate_normal(mean=MINE_DISTRIBUTION_MEAN, cov=cov, size=(n_plants))

    # Clip to bounds or transform back into normal space
    samples[:, 0] = np.exp(samples[:, 0])
    samples[:, 1] = np.clip(samples[:, 1], MINE_DISTRIBUTION_COST_MIN, None)

    # Rescale the samples to fit the desired total capacity and cost bounds or percentiles
    if cost_quantiles is not None:
        (q_low, cost_low), (q_high, cost_high) = cost_quantiles
        x_low, x_high = np.percentile(samples[:, 1], [q_low, q_high])
        # A single plant (or identical draws) has no spread to rescale: it gets cost_low
        slope = (cost_high - cost_low)/(x_high - x_low) if x_high > x_low else 0.0
        samples[:, 1] = cost_low + (samples[:, 1] - x_low)*slope
    else:
        cost_min, cost_max = cost_bounds
        samples[:, 1] = (samples[:, 1] - samples[:, 1].min()) / (samples[:, 1].max() - samples[:, 1].min() + 1e-12)
        samples[:, 1] = cost_min + samples[:, 1] * (cost_max - cost_min)

    return samples[:, 0]*total_capacity/samples[:, 0].sum(), samples[:, 1]

def plant_quantities(p, capacities, costs, eta):
    """Per-plant quantities supplied at the given price(s): the plant supply response.

    From its cost up, a plant supplies capacity * (p / cost)**eta, so it supplies its capacity at
    p = cost. Below MIN_PRICE_FACTOR * cost it supplies nothing. In between, that curve is multiplied
    by the quintic smootherstep 6t^5 - 15t^4 + 10t^3 of t = (p / cost - MIN_PRICE_FACTOR) /
    (1 - MIN_PRICE_FACTOR). The smootherstep's slope and curvature are zero at both ends, so supply
    and its elasticity join the zero and the power-law parts smoothly, and a plant gives about half its
    capacity midway, at (1 + MIN_PRICE_FACTOR) / 2 * cost.

    Args:
        p (array): Prices to evaluate at.
        capacities (array): Capacity of each plant.
        costs (array): Total cost of each plant.
        eta (float): Elasticity of each plant's marginal price curve.

    Returns:
        array: Quantities per plant, shape (len(p), n_plants).
    """
    ratio = np.atleast_1d(np.asarray(p, dtype=float))[:, np.newaxis]/costs  # (m, n_plants)
    t = np.clip((ratio - MIN_PRICE_FACTOR)/(1.0 - MIN_PRICE_FACTOR), 0.0, 1.0)
    ramp = t**3*(6*t**2 - 15*t + 10)
    return ramp*capacities*ratio**eta

class SupplyCurve:
    def __init__(self, plants, eta=0.1):
        """Basic supply curve composed of a horizontal sum of marginal price curves.

        Args:
            plants (list): List of supply plants.
            eta (float, optional): Elasticity for the marginal price curves. Defaults to 0.1.
        """
        self.eta = eta
        self.set_plants(plants)

    def refresh(self):
        """Recompute the cached arrays from the current plants.

        The plants are mutated in place every year, so anything derived from them
        (capacities, costs) goes stale unless this is called afterwards.
        """
        self.capacities = np.array([plant.usable_capacity for plant in self.plants], dtype=float)
        self.costs = np.array([plant.cost for plant in self.plants], dtype=float)

    def set_plants(self, plants):
        """Replace the plant list and refresh the cached arrays."""
        self.plants = np.array(list(plants), dtype=object)
        self.refresh()

    def add_plants(self, new_plants):
        """Append plants and refresh the cached arrays."""
        self.set_plants(list(self.plants) + list(new_plants))

    def _plant_quantities(self, p):
        """Per-plant quantities supplied at the given price(s).

        Args:
            p (array): Prices to evaluate the curve at.

        Returns:
            array: Quantities per plant, shape (len(p), n_plants).
        """
        return plant_quantities(p, self.capacities, self.costs, self.eta)

    def __call__(self, p):
        """Evaluation of the supply curve.

        Args:
            p (array): Prices to evaluate the curve at.

        Returns:
            array: Resulting quantities for each price.
        """

        supply = self._plant_quantities(p).sum(axis=-1)
        return supply.item() if np.isscalar(p) else supply

class SupplyCurve2D():
    def __init__(self, plants, intensities, ref_parent_prices, eta=0.1):
        """Supply curve of a stage that buys from one or more parent stages.

        Each plant's primitive cost is its conversion cost (non-material cost per unit of output). Its
        total cost at parent prices p_k is conversion_cost + sum over parents k of intensity_k * p_k.

        Args:
            plants (list): List of supply plants. Their cost is the total cost quoted at ref_parent_prices.
            intensities (dict): {parent stage name: parent material per unit of output}. Its keys are the
                stage's parents; plants that don't set their own intensities (plant.intensities is None)
                get these.
            ref_parent_prices (dict): {parent stage name: price} the plants' costs are quoted at. Only used
                here, to split each total cost into conversion cost and input cost.
            eta (float, optional): Elasticity for the marginal price curves. Defaults to 0.1.
        """
        self.intensities = dict(intensities)
        self.parent_names = list(self.intensities)
        # Last year's parent prices, in parent_names order; the stage moves them with its parents' prices
        # every year
        self.p_u = np.array([ref_parent_prices[name] for name in self.parent_names], dtype=float)
        self.eta = eta
        plants = list(plants)
        self._quote(plants)
        self.set_plants(plants)

    def refresh(self):
        """Recompute the cached arrays from the current plants and upstream prices.

        The plants are mutated in place every year, so every array derived from them has to be
        rebuilt afterwards. plant_intensities has one row per plant and one column per parent.
        """
        self.capacities = np.array([plant.usable_capacity for plant in self.plants], dtype=float)
        self.conversion_costs = np.array([plant.conversion_cost for plant in self.plants], dtype=float)
        self.plant_intensities = np.array(
            [[(plant.intensities or {}).get(name, 0.0) for name in self.parent_names] for plant in self.plants],
            dtype=float).reshape(len(self.plants), len(self.parent_names))
        self.costs = self.conversion_costs + self.plant_intensities @ self.p_u

    def _quote(self, plants):
        """Split each new plant's total cost, quoted at the curve's upstream prices, into conversion
        cost and input cost. Plants without their own intensities get the curve's.

        Args:
            plants (list): Plants joining the curve for the first time.
        """
        quoted_at = dict(zip(self.parent_names, self.p_u))
        for plant in plants:
            if plant.intensities is None:
                plant.intensities = dict(self.intensities)
            plant.conversion_cost = plant.cost - plant.input_cost(quoted_at)

    def set_plants(self, plants):
        """Replace the plant list and refresh the cached arrays. Conversion costs are kept as they are,
        so this also takes back plants that sat off the curve for a while (e.g. under construction).

        Args:
            plants (list): Plants whose conversion cost and intensities are already set.
        """
        self.plants = np.array(list(plants), dtype=object)
        for plant in self.plants:
            plant.upstream_prices = dict(zip(self.parent_names, self.p_u))
        self.refresh()

    def add_plants(self, new_plants):
        """Append new plants, with costs quoted at the curve's current upstream prices, and refresh the
        cached arrays.

        Args:
            new_plants (list): Plants joining the curve for the first time.
        """
        new_plants = list(new_plants)
        self._quote(new_plants)
        self.set_plants(list(self.plants) + new_plants)

    def set_upstream_prices(self, p_u):
        """Move the curve and its plants to new upstream prices. Conversion costs are unchanged.

        Args:
            p_u (array): The new upstream prices (last year's parent prices), in parent_names order.
        """
        self.p_u = np.atleast_1d(np.asarray(p_u, dtype=float))
        self.set_plants(self.plants)

    def costs_at(self, p_u=None):
        """Per-plant total cost at given upstream prices.

        Floored at MIN_COST_FACTOR of the cost at the curve's own upstream prices, so the curve stays
        defined (and positive) even when the solver probes very low upstream prices.

        Args:
            p_u (array, optional): Upstream prices, in parent_names order (a number for one parent).
                Defaults to the curve's upstream prices.

        Returns:
            array: Cost of each plant.
        """
        p_u = self.p_u if p_u is None else np.atleast_1d(np.asarray(p_u, dtype=float))
        return np.maximum(self.conversion_costs + self.plant_intensities @ p_u, MIN_COST_FACTOR*self.costs)

    def _plant_quantities(self, p_d, p_u=None):
        """Per-plant quantities supplied at the given price(s).

        Args:
            p_d (array): Prices to evaluate the curve at.
            p_u (array, optional): Upstream prices, in parent_names order. Defaults to None.

        Returns:
            array: Quantities per plant, shape (len(p_d), n_plants).
        """
        return plant_quantities(p_d, self.capacities, self.costs_at(p_u), self.eta)

    def __call__(self, p_d, p_u=None):
        """Evaluation of the supply curve.

        Args:
            p_d (array): Prices to evaluate the curve at.
            p_u (array, optional): Upstream prices, in parent_names order. Defaults to None.

        Returns:
            array: Resulting quantities for each price.
        """
        supply = self._plant_quantities(p_d, p_u).sum(axis=-1)

        return supply.item() if np.isscalar(p_d) else supply

    def upstream_demand(self, parent, p_d, p_u=None):
        """Quantity of one parent's material consumed to produce this stage's output at the given price(s).

        Plants that don't use that parent's material (e.g. a WasteStream) contribute nothing.

        Args:
            parent (str): Name of the parent stage.
            p_d (array): Prices to evaluate the curve at.
            p_u (array, optional): Upstream prices, in parent_names order. Defaults to None.

        Returns:
            array: Resulting upstream quantities for each price.
        """
        k = self.parent_names.index(parent)
        demand = (self._plant_quantities(p_d, p_u)*self.plant_intensities[:, k]).sum(axis=-1)

        return demand.item() if np.isscalar(p_d) else demand
    
def run_fraction(t, params):
    """How far year t is through the run: x = (t - start_year) / (end_year - start_year), not clipped
    (negative before the run, above 1 after it). end_year - start_year is taken as at least 1."""
    return (t - params.start_year)/max(params.end_year - params.start_year, 1)


class RecyclingTechnology():
    def __init__(self, name, recovery_rates):
        """A recycling technology: the share of each element in collected, disassembled scrap that it
        recovers. Several sectors can send their scrap through the same technology.

        Args:
            name (str): Technology name.
            recovery_rates (dict): {stage name: recovery rate}. An element not listed is not recovered.
        """
        self.name = name
        self.recovery_rates = dict(recovery_rates)

    def recovery(self, stage_name):
        """Recovery rate of the element of the named stage (0 if the technology doesn't recover it)."""
        return self.recovery_rates.get(stage_name, 0.0)


class Sector():
    def __init__(self, name, elasticity, V0, cagr, intensities, phi=1.0, chi=1.0, material_cost_share=1.0,
                 lifetime=None, lifetime_sd=None, collection_rate=1.0, disassembly_rate=1.0, technology=None,
                 recycling_targets=None, history_growth=None):
        """A demand sector (e.g. a product): one volume that responds to the price of its
        inputs, drawing material from one or more stages, and whose products come back as end-of-life
        scrap.

        Its input price is P = other_cost + sum over drawn stages e of I_e * p_e, where other_cost is
        the fixed non-material cost per volume unit that makes the materials material_cost_share of P
        at the first-year base prices. Its volume is
        V = V_nom * (P / P_nom)**elasticity. The curve passes through (P_nom, V_nom): P_nom is the
        input price at the drawn stages' base prices in the first year, and at last year's equilibrium
        prices after that. Stage e draws I_e * V.

        What the sector consumed comes back at end of life spread around its lifetime (fate curve),
        and collection, disassembly and the technology's recovery turn it into secondary material.

        Args:
            name (str): Sector name, used in the records.
            elasticity (float): Price elasticity of the sector's volume to its input price.
            V0 (float): Driver volume in the first year (e.g. units sold).
            cagr (float): Driver growth rate at the start of the run.
            intensities (dict): {stage name: material drawn per volume unit in the first year}.
                Zero allowed.
            phi (float, optional): Factor by which volume growth is scaled by the end of the run.
                Defaults to 1 (constant growth).
            chi (float, optional): Factor by which every intensity has changed by the end of the run.
                Defaults to 1 (constant intensity).
            material_cost_share (float, optional): Share of the sector's input price that its materials
                make up at the base prices (e.g. 0.02 if the drawn materials are 2% of a product's
                cost). Above 0, at most 1. Defaults to 1 (materials only).
            lifetime (float, optional): Mean product lifetime L in years. Defaults to None (no end of life).
            lifetime_sd (float, optional): Standard deviation of the lifetime. Defaults to
                params.lifetime_sd_fraction * lifetime.
            collection_rate (float, optional): Share of end-of-life products collected. Defaults to 1.
            disassembly_rate (float, optional): Share of the collected material that can be physically
                extracted. Defaults to 1.
            technology (RecyclingTechnology, optional): Technology the scrap goes through. Defaults to
                None (nothing is recovered).
            recycling_targets (dict, optional): {drawn stage: stage the recycled material re-enters}.
                Defaults to each element re-entering its own stage.
            history_growth (float, optional): Driver growth rate before the run, used by the backcast
                instead of cagr * phi**x. Defaults to None.
        """
        self.name = name
        self.elasticity = elasticity
        self.V = float(V0)
        self.cagr = cagr
        self.phi = phi
        self.chi = chi
        if not 0 < material_cost_share <= 1:
            raise ValueError(f"Sector {name!r}: material_cost_share must be above 0 and at most 1, got {material_cost_share}.")
        self.material_cost_share = material_cost_share
        # Set with the first-year anchor (set_base_price)
        self.other_cost = 0.0
        self.I0 = {stage: float(I) for stage, I in intensities.items()}
        self.k = 1.0
        # Prices of the drawn stages the curve is anchored at, filled in with base prices as the
        # stages are built; P_nom is set once every drawn stage has one
        self.prices = {}
        self.P_nom = None

        self.lifetime = lifetime
        self.lifetime_sd = lifetime_sd
        self.collection_rate = collection_rate
        self.disassembly_rate = disassembly_rate
        self.technology = technology
        self.history_growth = history_growth
        unknown = set(recycling_targets or {}) - set(self.I0)
        if unknown:
            raise ValueError(f"Sector {name!r} has recycling targets for stages it doesn't draw from: {sorted(unknown)}.")
        self.recycling_targets = {stage: (recycling_targets or {}).get(stage, stage) for stage in self.I0}
        # {year: (volume, {stage: intensity})}: backcast years, then each model year's realised volume
        self.history = {}
        # Set by set_params: fate-curve ages and weights, and this year's end-of-life flows per drawn stage
        self.ages = np.array([], dtype=int)
        self.fate = np.array([])
        self.eol = {stage: 0.0 for stage in self.I0}
        self.secondary = {stage: 0.0 for stage in self.I0}

    @property
    def intensities(self):
        """This year's intensity per drawn stage: I0 * k."""
        return {stage: I*self.k for stage, I in self.I0.items()}

    def price(self, prices):
        """The sector's input price at stage prices {stage name: price}."""
        return self.other_cost + sum(I*prices[stage] for stage, I in self.intensities.items())

    def volume(self, prices):
        """The sector's volume at stage prices {stage name: price}. A sector whose input price
        is zero (every intensity and other_cost zero) has nothing to respond to and stays at V_nom."""
        if self.P_nom == 0:
            return self.V
        return self.V*(self.price(prices)/self.P_nom)**self.elasticity

    def demand_on(self, stage_name, prices):
        """Quantity the sector draws from a stage at stage prices {stage name: price}."""
        return self.I0[stage_name]*self.k*self.volume(prices)

    def set_base_price(self, stage_name, base_price):
        """Record a drawn stage's base price; the first-year anchor is set once every drawn stage has one.

        Args:
            stage_name (str): A stage the sector draws from.
            base_price (float): That stage's price at which V0 applies.
        """
        self.prices[stage_name] = base_price
        if set(self.prices) == set(self.I0):
            # The non-material cost is fixed here, so later material price changes move P by their own share
            material = sum(I*self.prices[stage] for stage, I in self.intensities.items())
            self.other_cost = material*(1/self.material_cost_share - 1)
            self.P_nom = self.price(self.prices)

    def set_params(self, params):
        """Give the sector its model parameters. A sector with a lifetime builds its fate curve,
        backcasts its history (_backcast) and works out the first year's end of life (_end_of_life).

        Fate curve: the share of a year's consumption reaching end of life at age a is
            f(a) = Phi(a + 1/2) - Phi(a - 1/2),   a = 1 ... ceil(L + FATE_CURVE_SDS * l)
        with Phi the cumulative normal of mean L and standard deviation l, rescaled to sum to 1.

        Args:
            params (ModelParams): Model parameters; uses start_year, end_year and lifetime_sd_fraction.
        """
        if self.lifetime is None:
            return
        sd = self.lifetime_sd if self.lifetime_sd is not None else params.lifetime_sd_fraction*self.lifetime
        self.ages = np.arange(1, int(np.ceil(self.lifetime + FATE_CURVE_SDS*sd)) + 1)
        fate = norm.cdf(self.ages + 0.5, self.lifetime, sd) - norm.cdf(self.ages - 0.5, self.lifetime, sd)
        self.fate = fate/fate.sum()
        self._backcast(params)
        self._end_of_life(params.start_year)

    def _backcast(self, params):
        """Backcast: fill the history for the fate curve's span before start_year by running the
        sector's own equations backwards from V0 and I0, with x negative and not clipped:

            g(t)     = cagr * phi**x(t), or history_growth when given
            V(t - 1) = V(t) / (1 + g(t))
            I_e(t)   = I0_e * chi**x(t)

        Args:
            params (ModelParams): Model parameters; uses start_year and end_year.
        """
        V = self.V
        for t in range(params.start_year, params.start_year - len(self.ages), -1):
            growth = self.history_growth if self.history_growth is not None else self.cagr*self.phi**run_fraction(t, params)
            V = V/(1 + growth)
            k = self.chi**run_fraction(t - 1, params)
            self.history[t - 1] = (V, {stage: I*k for stage, I in self.I0.items()})

    def _end_of_life(self, t):
        """End of life in year t, per drawn stage, from the consumption of years up to t - 1:

            EOL(e, t)       = sum over ages a of f(a) * V(t - a) * I_e(t - a)
            secondary(e, t) = EOL * collection_rate * disassembly_rate * recovery rate of e

        Args:
            t (int): Year.
        """
        for stage in self.I0:
            eol = sum(f*self.history[t - a][0]*self.history[t - a][1][stage] for a, f in zip(self.ages, self.fate))
            recovery = self.technology.recovery(stage) if self.technology is not None else 0.0
            self.eol[stage] = eol
            self.secondary[stage] = eol*self.collection_rate*self.disassembly_rate*recovery

    def step(self, ctx, params):
        """Sector update for year ctx.year: record last year's realised volume, advance the volume and
        the intensities, re-anchor the curve at last year's equilibrium prices, then work out this
        year's end of life (_end_of_life).

            history(t-1) = V at last year's prices, with last year's intensities
            x            = (t - t0) / (T - t0), clipped at 1, with t0 = start_year and T = end_year
            V_nom(t)     = V_nom(t-1) * (1 + cagr * phi**x)
            I_e(t)       = I0_e * chi**x
            P_nom(t)     = other_cost + sum of I_e(t) * p_e(t-1)

        Args:
            ctx (StageContext): Read-only view of last year's solved chain.
            params (ModelParams): Model parameters; uses start_year and end_year.
        """
        prices = {stage: ctx.price_of(stage) for stage in self.I0}
        self.history[ctx.year - 1] = (self.volume(prices), self.intensities)

        x = min(run_fraction(ctx.year, params), 1.0)
        self.V = self.V*(1 + self.cagr*self.phi**x)
        self.k = self.chi**x
        self.prices = prices
        self.P_nom = self.price(self.prices)
        if self.lifetime is not None:
            self._end_of_life(ctx.year)

def find_intersection(supply_curve, demand_curve, bracket):
    """Finds the intersection of a supply and demand curve.

    Args:
        supply_curve (callable): Supply curve.
        demand_curve (callable): Demand curve.
        bracket (tuple): Initial bracket for the root finding.

    Returns:
        float: Intersection price.
    """
    f = lambda p: demand_curve(p) - supply_curve(p)
    p_lo, p_hi = bracket
    f_lo, f_hi = f(p_lo), f(p_hi)

    # Safeguard: expand outward if the cost-based bracket misses the root
    for _ in range(50):
        if f_lo * f_hi < 0:
            break
        if f_hi > 0:
            p_hi *= 2; f_hi = f(p_hi)
        elif f_lo < 0:
            p_lo *= 0.5; f_lo = f(p_lo)
        else:
            break
    else:
        raise ValueError(f"Could not bracket root in [{p_lo}, {p_hi}]: "
                         f"f_lo={f_lo}, f_hi={f_hi}")

    return root_scalar(f, bracket=(p_lo, p_hi), method="brentq").root

class CompositeDemand():
    def __init__(self, downstreams, base_price=None):
        """The demand on a stage: what its child stages and the sectors drawing from it take.

        Args:
            downstreams (list): Child SupplyChainStages and Sectors.
            base_price (float, optional): The stage's price at which its sectors' V0 apply. Required
                when sectors draw from the stage.
        """
        self.downstreams = list(downstreams)
        self.base_price = base_price

    @property
    def stages(self):
        """The child stages."""
        return [d for d in self.downstreams if not isinstance(d, Sector)]

    @property
    def sectors(self):
        """The sectors drawing from the stage."""
        return [d for d in self.downstreams if isinstance(d, Sector)]

def cheapest_covering(plants, gap, cost):
    """Greedy gap fill: the cheapest plants whose combined capacity covers a gap.

    Plants are taken in order of cost until their nameplate capacity reaches the gap, including the
    plant that crosses it.

    Args:
        plants (list): Candidate plants.
        gap (float): Capacity to cover. Nothing is selected if it is not positive.
        cost (callable): cost(plant) -> the cost the plants are ranked on.

    Returns:
        list: The selected plants, cheapest first.
    """
    if gap <= 0 or len(plants) == 0:
        return []

    ordered = sorted(plants, key=cost)
    capacities = np.array([plant.capacity for plant in ordered], dtype=float)

    # Capacity already committed before each plant, so the one straddling the gap is included
    committed = np.cumsum(capacities) - capacities
    return [plant for plant, before in zip(ordered, committed) if before < gap]

def build_chain(start_node):
    """Given any stage in the graph, list every stage connected to it, each after all its parents, with the
    indices of its parents.

    Stages are visited depth first from the root, children in the order their parent's demand lists them;
    a stage with several parents is placed once the last of them is.

    Args:
        start_node (SupplyChainStage): Any stage in the supply chain graph.

    Returns:
        tuple: (stages, parents), where parents[i] lists the indices of stage i's parents in the order of
            its supply curve's parent_names (empty for a stage with no parent).

    Raises:
        ValueError: If the parents form a loop, or a stage's supply curve doesn't buy from exactly the
            stages whose demand lists it.
    """
    connected, stack = [], [start_node]
    while stack:
        node = stack.pop()
        if node not in connected:
            connected.append(node)
            stack += node.parents + node.demand.stages

    nodes = []

    def visit(node):
        if node in nodes or any(p not in nodes for p in node.parents):
            return
        nodes.append(node)
        for child in node.demand.stages:
            visit(child)

    for node in connected:
        if not node.parents:
            visit(node)
    if len(nodes) < len(connected):
        raise ValueError(f"The parents of stages {[n.name for n in connected if n not in nodes]} form a loop.")

    index = {node.name: i for i, node in enumerate(nodes)}
    parents = []
    for node in nodes:
        listed = list(getattr(node.supply, "parent_names", []))
        if sorted(listed) != sorted(p.name for p in node.parents):
            raise ValueError(f"Stage {node.name!r} is a child of {[p.name for p in node.parents]}, but its supply "
                             f"curve buys from {listed}.")
        parents.append([index[name] for name in listed])
    return nodes, parents

def _residuals(logp, nodes, parents):
    """Price residuals for every stage.

    Args:
        logp (array): Log of prices.
        nodes (array): List of SupplyChainStages.
        parents (list): Parent indices of every stage (build_chain).

    Returns:
        array: Residuals between supply and demand for every stage at prices logp.
    """

    # Transform back into regular space
    p = np.exp(logp)
    prices = {node.name: pi for node, pi in zip(nodes, p)}

    # Get the supply at each stage
    S = np.array([nodes[i].supply(p[i], p[parents[i]]) if parents[i] else nodes[i].supply(p[i])
                  for i in range(len(nodes))])

    # For convergence, we scale the residuals
    scale = np.array([n.supply.capacities.sum() for n in nodes])

    # Demand on each stage: what its child stages and sectors draw from it at these prices
    res = np.empty(len(nodes))
    for i, node in enumerate(nodes):
        D = sum(d.demand_on(node.name, prices) for d in node.demand.downstreams)
        res[i] = (S[i] - D) / scale[i]

    return res

def solve_chain(nodes, parents, p0=None):
    """Solves the prices for one SupplyChain

    Args:
        nodes (array): List of SupplyChainStages, each after all its parents.
        parents (list): Parent indices of every stage (build_chain).
        p0 (array, optional): Initial guesses. Defaults to None.

    Returns:
        tuple: (dict of SupplyChainStages to their equilibrium prices, array of each stage's
            remaining imbalance (supply - demand) / capacity at those prices).
    """

    # A price can't sit far below the stage's cheapest plant. For a child, take the cheapest cost at
    # its parents' own lower bounds, so the bound holds however far the parents' prices fall this year.
    # nodes lists every parent before its children, so the parents' bounds are always ready.
    lb = np.empty(len(nodes))
    for i, n in enumerate(nodes):
        costs = n.supply.costs_at(lb[parents[i]]) if parents[i] else n.supply.costs
        lb[i] = 0.5 * costs.min()
    lb = np.log(lb)
    
    # Get x0 as log or create it from the means. Passing last year's prices matters once the chain
    # has run for a while: the cost means can sit far enough from the answer that the solver starts
    # outside the region where every stage's curve is well behaved.
    if p0 is None:
        p0 = np.array([n.supply.costs.mean() for n in nodes])
    x0 = np.clip(np.log(np.asarray(p0, dtype=float)), lb, None)
    
    # Solve
    sol = least_squares(_residuals, x0, args=(nodes, parents), method="trf", bounds=(lb, np.inf), xtol=1e-12, ftol=1e-12)
    
    # The solver stops when its steps get small, which is not proof that the markets cleared, so the
    # residuals at the answer go back too
    p = np.exp(sol.x)
    return {n: pi for n, pi in zip(nodes, p)}, sol.fun