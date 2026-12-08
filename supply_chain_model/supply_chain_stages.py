import copy
import itertools

import numpy as np
from scipy.optimize import least_squares

from .utils import (
    MIN_PRICE_FACTOR, CoProductCurve, Sector, SupplyCurve2D, cheapest_covering, coproduct_feed_value,
    coproduct_output_capacities, coproduct_quantities, find_intersection,
)

# Numerical guard: a mine whose remaining reserves fall below this fraction of its capacity is exhausted
EXHAUSTION_TOLERANCE = 1e-9


class SupplyPlant:
    # Shared counter so every plant ever built gets a different uid
    _uid_counter = itertools.count()

    def __init__(self, capacity, cost, intensities=None, capex=None, years_in_pool=0, synthetic=False, uid=None,
                 name=None, route=None):
        """Generic type for a plant that produces a material.

        The plant's primitive cost is its conversion cost, the non-material cost per unit of output.
        Its total cost (the cost property) adds the parent material it uses at last year's parent
        prices. A plant that uses no parent material has total cost = conversion cost.

        Args:
            capacity (float): Avaialble capacity.
            cost (float): Total marginal cost. When the plant is given to a SupplyCurve2D constructor or
                add_plants, it is taken as quoted at the curve's upstream prices and split into
                conversion cost and input cost; otherwise it is the conversion cost.
            intensities (dict, optional): {parent stage name: parent material per unit of output}; {} for
                a plant that uses none. Defaults to None: the stage's own, set when the plant joins its
                supply curve.
            capex (float, optional): Total capex in currency. Only plants the model builds need one;
                an existing plant's capex is sunk and never used. Defaults to None.
            years_in_pool (int, optional): Full years spent in the current pool. Defaults to 0.
            synthetic (bool, optional): True for plants the model or the data generator created.
                Defaults to False.
            uid (int, optional): Stable identifier, kept for the plant's whole life so it can be tracked
                across years in the chain's records. Defaults to the next value of the shared counter.
            name (str, optional): Label from the input data, kept in the records. Defaults to None.
            route (str, optional): The route the plant follows, for a stage with several (its supply curve's
                routes). Defaults to None.
        """
        self.uid = next(SupplyPlant._uid_counter) if uid is None else uid
        self.name = name
        self.route = route
        self.capacity = capacity
        self.intensities = intensities
        self.conversion_cost = cost
        # Inputs whose intensity follows their price, {parent: (response, base price)}; see intensities_at
        self.price_responses = {}
        # Last year's parent prices {parent stage name: price}, set by the supply curve
        self.upstream_prices = {}
        self.capex = capex
        self.years_in_pool = years_in_pool
        self.synthetic = synthetic
        self.pool_history = []

    @property
    def cost(self):
        """Total cost per unit of output, at last year's upstream prices."""
        return self.conversion_cost + self.input_cost(self.upstream_prices)

    def intensities_at(self, parent_prices):
        """Parent material per unit of output at the given parent prices: the plant's intensities, each input in
        price_responses scaled by (its price / its base price)**response, so the recipe follows the price both ways.

        Args:
            parent_prices (dict): {parent stage name: price, or an array of prices}. An input left out keeps its
                given intensity.

        Returns:
            dict: {parent stage name: intensity, or an array of intensities}.
        """
        out = {}
        for name, I in (self.intensities or {}).items():
            if name in self.price_responses and name in parent_prices:
                response, base = self.price_responses[name]
                I = I*(np.asarray(parent_prices[name], dtype=float)/base)**response
            out[name] = I
        return out

    def input_cost(self, parent_prices):
        """Cost of the parent material in one unit of output: the sum over parents of intensity * price, with
        the intensities at those prices (intensities_at).

        Args:
            parent_prices (dict): {parent stage name: price, or an array of prices}. A parent left out
                counts at 0.

        Returns:
            float or array: The input cost (an array when the prices are).
        """
        return sum(I*parent_prices.get(name, 0.0) for name, I in self.intensities_at(parent_prices).items())

    @property
    def usable_capacity(self):
        """Capacity the supply curve can use this year."""
        return self.capacity

    @classmethod
    def reset_uids(cls):
        """Restart the uid counter. Call before building a chain if you want uids to be reproducible."""
        SupplyPlant._uid_counter = itertools.count()


class CoProductPlant(SupplyPlant):
    def __init__(self, capacity, cost, yields=None, extraction_costs=None, output_capacities=None, intensities=None,
                 capex=None, years_in_pool=0, synthetic=False, uid=None, name=None, route=None):
        """A processing plant that turns one feed into several separately sold outputs (co-products). It is one
        physical facility: one capacity, one capex, one pool history.

        Quantities are per tonne of feed: the plant's capacity is its feed capacity, its conversion cost the common
        processing cost per tonne of feed, and its intensities the parent material per tonne of feed, so its total
        cost (the cost property) is the cost of processing one tonne of feed. Each output can be extracted from the
        feed, up to its yield and its own capacity, or left in it; the plant decides on its feed from the value of
        all the outputs worth extracting, and buys the feed once (utils.coproduct_quantities).

        Args:
            capacity (float): Feed capacity per year.
            cost (float): Cost per tonne of feed. Given to a supply curve (CoProductCurve), it is taken as quoted at the
                curve's upstream prices and split into conversion cost and input cost, as for SupplyPlant.
            yields (dict, optional): {output: output per tonne of feed}. Defaults to None: the stage's own, set when
                the plant joins its supply curve.
            extraction_costs (dict, optional): {output: extra cost per tonne of that output}. Defaults to None: the
                stage's own, set when the plant joins its supply curve.
            output_capacities (dict, optional): {output: capacity per year of that output}. Outputs left out are
                limited by the feed only. Defaults to None.
            intensities (dict, optional): {parent market: parent material per tonne of feed}. Defaults to None: the
                stage's own.
            capex (float, optional): Total capex of the facility. Defaults to None.
            years_in_pool (int, optional): Full years spent in the current pool. Defaults to 0.
            synthetic (bool, optional): True for plants the model or the data generator created. Defaults to False.
            uid (int, optional): Stable identifier. Defaults to the next value of the shared counter.
            name (str, optional): Label from the input data, kept in the records. Defaults to None.
            route (str, optional): The route the plant follows (SupplyPlant). Defaults to None.
        """
        super().__init__(capacity, cost, intensities=intensities, capex=capex, years_in_pool=years_in_pool,
                         synthetic=synthetic, uid=uid, name=name, route=route)
        self.yields = None if yields is None else dict(yields)
        self.extraction_costs = None if extraction_costs is None else dict(extraction_costs)
        self.output_capacities = dict(output_capacities or {})

    def output_arrays(self, outputs):
        """(yields, extraction costs, own output capacities) as one-row arrays over the given outputs."""
        return (np.array([[self.yields.get(o, 0.0) for o in outputs]], dtype=float),
                np.array([[self.extraction_costs.get(o, 0.0) for o in outputs]], dtype=float),
                np.array([[self.output_capacities.get(o, np.inf) for o in outputs]], dtype=float))

    def output_capacity(self):
        """{output: capacity per year} (utils.coproduct_output_capacities)."""
        outputs = list(self.yields)
        yields, _, own = self.output_arrays(outputs)
        return dict(zip(outputs, coproduct_output_capacities([self.capacity], yields, own)[0].tolist()))

    def feed_value(self, prices):
        """What a tonne of feed is worth at given output prices {output: price} (utils.coproduct_feed_value)."""
        outputs = list(self.yields)
        yields, extraction, own = self.output_arrays(outputs)
        return float(coproduct_feed_value([prices[o] for o in outputs], [self.capacity], yields, extraction, own)[0][0])

    def quantities(self, prices, parent_prices, eta):
        """Outputs made and feed processed at given prices (utils.coproduct_quantities).

        Args:
            prices (dict): {output: price}.
            parent_prices (dict): {parent market: price}.
            eta (float): The stage's supply elasticity.

        Returns:
            tuple: ({output: quantity}, feed processed).
        """
        outputs = list(self.yields)
        yields, extraction, own = self.output_arrays(outputs)
        made, feed = coproduct_quantities([prices[o] for o in outputs], [self.capacity],
                                          [self.conversion_cost + self.input_cost(parent_prices)], yields, extraction,
                                          own, eta)
        return dict(zip(outputs, made[0].tolist())), float(feed[0])

    def operating_profit(self, prices, parent_prices, eta):
        """Yearly operating profit at given prices: sum over outputs of (price - extraction cost) * quantity, less
        (common processing cost + input cost per tonne of feed) * feed. The feed is paid for once.

        Args:
            prices (dict): {output: price}.
            parent_prices (dict): {parent market: price}.
            eta (float): The stage's supply elasticity.

        Returns:
            float: The profit.
        """
        made, feed = self.quantities(prices, parent_prices, eta)
        revenue = sum((prices[o] - self.extraction_costs.get(o, 0.0))*q for o, q in made.items())
        return revenue - (self.conversion_cost + self.input_cost(parent_prices))*feed


class Mine(SupplyPlant):
    def __init__(self, capacity, cost, grade=1.0, reserves=None, capex=None, years_in_pool=0,
                 synthetic=False, uid=None, name=None):
        """A deposit, described by its ore and its reserves.

        The primitives are ore_throughput, grade and ore_cost; capacity and cost are derived from them,
        so a change in grade moves both. Given only capacity and cost (grade 1), the mine behaves like a
        plain plant with that capacity and cost.

        Args:
            capacity (float): Nameplate capacity at the given grade (saleable product per year).
            cost (float): Cost per unit of saleable product at the given grade.
            grade (float, optional): Metal content of the ore. Defaults to 1.
            reserves (float, optional): Saleable product still in the deposit. Defaults to
                params.default_reserve_life * capacity, filled in when the stage gets its parameters.
            capex (float, optional): Total capex in currency. Defaults to the stage's
                capex_intensity * capacity, filled in when the stage is built.
            years_in_pool (int, optional): Full years spent in the current pool. Defaults to 0.
            synthetic (bool, optional): True for mines the data generator created. Defaults to False.
            uid (int, optional): Stable identifier. Defaults to the next value of the shared counter.
            name (str, optional): Label from the input data, kept in the records. Defaults to None.
        """
        self.uid = next(SupplyPlant._uid_counter) if uid is None else uid
        self.name = name
        self.synthetic = synthetic
        self.grade = grade
        self.ore_throughput = capacity/grade
        self.ore_cost = cost*grade
        self.reserves = reserves
        self.capex = capex
        self.years_in_pool = years_in_pool
        # Set when the mine passes the NPV gate, and on every move between pools
        self.npv_at_decision = None
        # Years in a row an operating mine has cost more than the decision price (close_unprofitable)
        self.loss_years = 0
        # True once the mine has closed and come back; it then pays restart_fraction of its capex and
        # pipeline times (mine_capex, mine_years)
        self.restarted = False
        self.pool_history = []

    @property
    def capacity(self):
        """Nameplate capacity: ore_throughput * grade."""
        return self.ore_throughput*self.grade

    @property
    def cost(self):
        """Cost per unit of saleable product: ore_cost / grade."""
        return self.ore_cost/self.grade

    @property
    def usable_capacity(self):
        """Nameplate capacity capped at the remaining reserves (uncapped while reserves are unknown)."""
        return self.capacity if self.reserves is None else min(self.capacity, self.reserves)


class WasteStream(SupplyPlant):
    def __init__(self, capacity, cost, capacity_ratio=None, source=None, mode="flow", stock=None, uid=None,
                 name=None):
        """Subtype of plant specifically for a waste stream stage.

        Args:
            capacity (float): Available capacity. In stock mode this is the current reservoir.
            cost (float): Marginal cost.
            capacity_ratio (float): Fraction of the source stage's production that becomes collectable scrap.
            source (str, optional): Name of the stage whose production feeds this stream. By default it is the stream's own stage.
            mode (str): "flow" (capacity = this year's inflow) or "stock" (capacity = running reservoir).
            stock (float, optional): Current reservoir size (stock mode only). Defaults to the initial capacity.
            uid (int, optional): Stable identifier. Defaults to the next value of the shared counter.
            name (str, optional): Label from the input data, kept in the records. Defaults to None.
        """
        # Recycled feedstock: doesn't consume the parents' material, so its cost is independent of their prices
        super().__init__(capacity, cost, intensities={}, uid=uid, name=name)
        self.capacity_ratio = capacity_ratio
        self.source = source
        self.mode = mode
        self.stock = capacity if stock is None else stock

    def step(self, ctx):
        """Waste-stream capacity: set this year's capacity from the source stage's production last year.

        Args:
            ctx (StageContext): Read-only view of last year's solved chain.
        """

        # Inflow feeds off the source stage's production; source=None means this stream's own stage
        source = self.source if self.source is not None else ctx.stage_name_of(self)
        inflow = self.capacity_ratio * ctx.production_of(source)

        if self.mode == "stock":
            # Reservoir grows by inflow, shrinks by what this plant actually recycled last year
            self.stock = max(self.stock + inflow - ctx.consumed_by(self), 0.0)
            self.capacity = self.stock
        else:
            self.capacity = inflow


class RecycledSupply(SupplyPlant):
    def __init__(self, stock, cost, uid=None, name=None):
        """End-of-life supply at a processing stage: the stage's whole stock of secondary material from
        the sectors' end of life, offered at a fixed cost. It uses no parent material.

        Args:
            stock (float): Secondary material available, which is the plant's capacity.
            cost (float): Cost per unit, fixed for the whole run.
            uid (int, optional): Stable identifier. Defaults to the next value of the shared counter.
            name (str, optional): Label kept in the records. Defaults to None.
        """
        super().__init__(stock, cost, intensities={}, uid=uid, name=name)
        self.stock = stock

    def step(self, ctx):
        """Stock accounting: stock = stock + this year's secondary inflow to the stage - what the plant
        supplied last year; capacity = stock.

        Args:
            ctx (StageContext): Read-only view of last year's solved chain, with this year's inflows.
        """
        inflow = ctx.secondary_into(ctx.stage_name_of(self))
        self.stock = max(self.stock + inflow - ctx.consumed_by(self), 0.0)
        self.capacity = self.stock


def is_regular(plant):
    """A processing plant built for primary production: neither a waste stream nor recycled supply."""
    return not isinstance(plant, (WasteStream, RecycledSupply))


# ---------------------------------------------------------------------------
# Pool machinery
#
# Pipeline describes the pools and moves plants between them; the stage's step() says which moves
# happen in which order. stage.pools is a plain dict {pool name: list of plants} and holds the
# membership.
# ---------------------------------------------------------------------------

class Pipeline:
    def __init__(self, names, frozen=()):
        """The pools a stage's plants move through.

        Args:
            names (iterable): Pool names, upstream first. The pool called "operating" makes up the
                stage's supply curve.
            frozen (iterable): Pools whose plants never age or move again.
        """
        self.names = list(names)
        self.frozen = set(frozen)
        if "operating" not in self.names:
            raise ValueError("A pipeline needs a pool called 'operating' to feed the supply curve.")
        if not self.frozen <= set(self.names):
            raise ValueError(f"Frozen pools {sorted(self.frozen - set(self.names))} are not in the pipeline.")

    def empty_pools(self):
        """A fresh membership dict with one empty list per pool."""
        return {name: [] for name in self.names}

    def move(self, pools, from_pool, to_pool, rule, ctx, moved):
        """Run one transition: move the plants that the rule selects from one pool to another.

        Plants that already moved in this step are not offered to the rule, so no plant moves twice in
        a year. Movers get years_in_pool = 0 and a (year, to_pool) entry in their pool_history.

        Args:
            pools (dict): Membership dict, mutated in place.
            from_pool (str): Pool to move plants out of.
            to_pool (str): Pool to move them into.
            rule (callable): rule(plants, ctx) -> list of the plants that move.
            ctx (PoolContext): What the rule gets to look at.
            moved (set): uids of plants that moved earlier in this step; updated in place.
        """
        if to_pool not in pools:
            raise ValueError(f"Unknown pool {to_pool!r}; this pipeline has {self.names}.")

        movers = rule([plant for plant in pools[from_pool] if plant.uid not in moved], ctx)
        if not movers:
            return

        uids = {plant.uid for plant in movers}
        pools[from_pool] = [plant for plant in pools[from_pool] if plant.uid not in uids]
        for plant in movers:
            plant.years_in_pool = 0
            plant.pool_history.append((ctx.year, to_pool))
        pools[to_pool].extend(movers)
        moved |= uids

    def age(self, pools, moved):
        """Ageing: add a year to every plant in a non-frozen pool, except plants that moved in this step,
        so years_in_pool always counts full years in the current pool.

        Args:
            pools (dict): Membership dict.
            moved (set): uids of plants that moved earlier in this step.
        """
        for name in self.names:
            if name in self.frozen:
                continue
            for plant in pools[name]:
                if plant.uid not in moved:
                    plant.years_in_pool += 1


class PoolContext:
    def __init__(self, stage, ctx):
        """What a transition rule or price_path_fn is allowed to look at.

        Args:
            stage (MiningStage): The stage being stepped.
            ctx (StageContext): Read-only view of last year's solved chain.
        """
        self.stage = stage
        self.ctx = ctx
        self.params = stage.params
        self.year = ctx.year
        # Last year's values for this stage (one per output for a co-product stage), and the decision prices of the
        # markets it buys from {parent market: price}
        self.decision_price = stage.from_markets({m: ctx.decision_price_of(m) for m in stage.markets})
        self.parent_decision_prices = {m: ctx.decision_price_of(m) for m in getattr(stage.supply, "parent_names", [])}

    def capacity_of(self, pool_name):
        """Total nameplate capacity sitting in one pool."""
        return sum(plant.capacity for plant in self.stage.pools[pool_name])


# ---------------------------------------------------------------------------
# Mine economics: grade path, price path, NPV
# ---------------------------------------------------------------------------

def default_grade_fn(grade, utilisation, params):
    """Default grade path: grade falls by params.grade_decline_rate per year of production at full
    capacity, in proportion to how much of its capacity the mine used.

    Args:
        grade (float): This year's grade.
        utilisation (float): Last year's production as a fraction of nameplate capacity. It can be
            slightly above 1, since the supply curve lets output exceed capacity when price > cost.
        params (ModelParams): Model parameters.

    Returns:
        float: Next year's grade.
    """
    return grade*(1 - params.grade_decline_rate*utilisation)


def flat_decision_price(ctx, stage_name, n_years):
    """Default NPV price path: last year's decision price of the named stage, for every year.

    Args:
        ctx (PoolContext): Context of the stage making the decision.
        stage_name (str): Stage whose price path is wanted (the stage itself, or one of its parents).
        n_years (int): Length of the path.

    Returns:
        array: Price in each production year.
    """
    return np.full(n_years, ctx.ctx.decision_price_of(stage_name))


def present_value(cash, rate):
    """Present value of yearly cash flows indexed from k = 0, each discounted by (1 + rate)**k.

    Args:
        cash (array): Cash flow in each year.
        rate (float): Discount rate.

    Returns:
        float: The present value.
    """
    return float(np.sum(cash/(1 + rate)**np.arange(len(cash))))


def mine_capex(mine, params):
    """The capex a mine pays to open: all of it, or restart_fraction of it for a mine that closed and
    came back."""
    return mine.capex*params.restart_fraction if mine.restarted else mine.capex


def mine_years(mine, years, params):
    """A mine's time in a pipeline pool (feasibility_time or construction_time): the full time, or
    restart_fraction of it, rounded up, for a mine that closed and came back."""
    return int(np.ceil(params.restart_fraction*years)) if mine.restarted else years


def mine_npv(mine, prices, params, grade_fn):
    """Net present value of deciding to open a mine now.

    Years are counted from the decision year, k = 0, matching the simulation calendar: a mine that
    passes the gate in year t produces from year t + build, with build = mine_years(construction_time).
    - Capex: -mine_capex / build in each of k = 0 ... build - 1.
    - Production: k = build ... build + mine_life - 1, at full capacity, with cash flow
      (price - cost) * quantity. Capacity and cost follow the projected grade path (the grade_fn at
      utilisation 1), and cumulative production stops at the mine's reserves.
    - Each year is discounted by (1 + discount_rate)**k.

    Args:
        mine (Mine): The mine. It is not modified.
        prices (array): Expected price in each of the mine_life production years.
        params (ModelParams): Model parameters.
        grade_fn (callable): grade_fn(grade, utilisation, params) -> next year's grade.

    Returns:
        float: The NPV.
    """
    build, life = mine_years(mine, params.construction_time, params), params.mine_life

    grades = np.empty(life)
    grade = mine.grade
    for j in range(life):
        grades[j] = grade
        grade = grade_fn(grade, 1.0, params)

    capacity = mine.ore_throughput*grades
    cost = mine.ore_cost/grades
    produced_before = np.cumsum(capacity) - capacity
    quantity = np.clip(mine.reserves - produced_before, 0.0, capacity)

    cash = np.zeros(build + life)
    cash[:build] -= mine_capex(mine, params)/build
    cash[build:] += (prices - cost)*quantity
    return present_value(cash, params.discount_rate)


def plant_npv(plant, prices, parent_prices, params):
    """Net present value of building a processing plant now, and the present value of its capex.

    Years are counted from the decision year, k = 0: a plant built in year t operates from year
    t + plant_construction_time.
    - Capex: -capex / plant_construction_time in each of k = 0 ... plant_construction_time - 1 (all of
      it at k = 0 if plant_construction_time is 0).
    - Production: k = plant_construction_time ... plant_construction_time + plant_life - 1, at full
      capacity, with cash flow (p_k - c_k - sum over parents of intensity * p_parent_k) * capacity. The
      plant learns from construction on: c_k = conversion_cost * (1 - plant_learning_rate)**k.
    - Each year is discounted by (1 + discount_rate)**k.

    A co-product plant (CoProductPlant) runs each year every output worth extracting (price above its extraction
    cost) at its capacity, with cash flow sum over those outputs of (p_output_k - extraction cost) * output capacity
    - (c_k + input cost per tonne of feed) * feed, the feed paid for once: what the most feed-hungry of them needs.

    Args:
        plant (SupplyPlant): The candidate plant, with capacity, conversion_cost, intensities and capex set.
        prices (array): Expected price of the stage in each of the plant_life production years; for a co-product
            plant, {output: those prices}.
        parent_prices (dict): {parent stage name: expected price in those years} ({} for a stage with
            no parent).
        params (ModelParams): Model parameters.

    Returns:
        tuple: (NPV, present value of the capex).
    """
    build, life = params.plant_construction_time, params.plant_life
    k = np.arange(build + life)

    capex_years = max(build, 1)
    capex = np.zeros(build + life)
    capex[:capex_years] = plant.capex/capex_years

    cost = plant.conversion_cost*(1 - params.plant_learning_rate)**k[build:]

    cash = -capex
    if isinstance(plant, CoProductPlant):
        made = plant.output_capacity()
        margins = {o: prices[o] - plant.extraction_costs.get(o, 0.0) for o in made}
        feed = np.zeros(life)
        for o, q in made.items():
            if plant.yields[o] > 0:
                feed = np.maximum(feed, np.where(margins[o] > 0, q/plant.yields[o], 0.0))
        revenue = sum(np.maximum(margins[o], 0.0)*q for o, q in made.items())
        cash[build:] += revenue - (cost + plant.input_cost(parent_prices))*feed
    else:
        cash[build:] += (prices - cost - plant.input_cost(parent_prices))*plant.capacity
    return present_value(cash, params.discount_rate), present_value(capex, params.discount_rate)


# ---------------------------------------------------------------------------
# Transition rules: rule(plants, ctx) -> list of the plants that move
# ---------------------------------------------------------------------------

def after_years(n):
    """Rule: every plant that has spent at least n full years in its pool."""
    def rule(plants, ctx):
        return [plant for plant in plants if plant.years_in_pool >= n]
    return rule


def after_mine_years(name):
    """Rule for a mining pipeline pool: every mine that has spent its time in the pool, mine_years of
    the named parameter (feasibility_time or construction_time), in full years."""
    def rule(mines, ctx):
        years = getattr(ctx.params, name)
        return [mine for mine in mines if mine.years_in_pool >= mine_years(mine, years, ctx.params)]
    return rule


def restart_after_cooldown(mines, ctx):
    """closed -> closed_destination: every mine that has spent closed_cooldown years closed. Each is
    marked restarted, so from then on it pays restart_fraction of its capex and pipeline times."""
    movers = [mine for mine in mines if mine.years_in_pool >= ctx.params.closed_cooldown]
    for mine in movers:
        mine.restarted = True
    return movers


def close_unprofitable(plants, ctx):
    """operating -> closed: every mine whose cost (after this year's depletion) has exceeded last
    year's decision price in closure_years years in a row. A year at or below the price resets the
    count, and so does closing, so a mine that comes back starts from 0."""
    movers = []
    for mine in plants:
        mine.loss_years = mine.loss_years + 1 if mine.cost > ctx.decision_price else 0
        if mine.loss_years >= ctx.params.closure_years:
            mine.loss_years = 0
            movers.append(mine)
    return movers


def exhausted(plants, ctx):
    """operating -> exhausted: every mine whose reserves are used up."""
    return [mine for mine in plants if mine.reserves <= EXHAUSTION_TOLERANCE*mine.capacity]


def positive_npv(plants, ctx):
    """incentive -> opening: every mine with a positive NPV, with no cap. Stores npv_at_decision on
    each mover."""
    prices = ctx.stage.price_path_fn(ctx, ctx.stage.name, ctx.params.mine_life)
    movers = []
    for mine in plants:
        npv = mine_npv(mine, prices, ctx.params, ctx.stage.grade_fn)
        if npv > 0:
            mine.npv_at_decision = npv
            movers.append(mine)
    return movers


def switch_off_gap(plant, ctx):
    """How far last year's decision price sits above the price below which a processing plant supplies
    nothing: P - MIN_PRICE_FACTOR * (conversion_cost + sum over parents of intensity * P_parent), at
    decision prices. For a co-product plant, per tonne of feed: what a tonne of feed is worth at the decision prices
    (CoProductPlant.feed_value) - MIN_PRICE_FACTOR * the cost of a tonne of feed."""
    if isinstance(plant, CoProductPlant):
        cost = plant.conversion_cost + plant.input_cost(ctx.parent_decision_prices)
        return plant.feed_value(ctx.decision_price) - MIN_PRICE_FACTOR*cost
    cost = plant.conversion_cost + plant.input_cost(ctx.parent_decision_prices)
    return ctx.decision_price - MIN_PRICE_FACTOR*cost


def below_switch_off(plants, ctx):
    """operating -> idle: every regular plant that would supply nothing at last year's decision prices
    (switch_off_gap below 0). A plant priced between that point and its cost still produces part of
    its capacity, so it stays. Waste streams and recycled supply never go idle."""
    return [plant for plant in plants if is_regular(plant) and switch_off_gap(plant, ctx) < 0]


def back_above_switch_off(plants, ctx):
    """idle -> operating: every plant whose switch_off_gap at last year's decision prices is back at 0
    or above."""
    return [plant for plant in plants if switch_off_gap(plant, ctx) >= 0]


def fill_incentive_gap(plants, ctx):
    """resource -> developing: the cheapest resource mines that cover the incentive gap.

    target = incentive_ratio * K_operating
    gap    = target - (K_incentive + K_developing)
    with every K the nameplate capacity of a pool at this point of the step.

    Counting developing capacity stops the same shortfall being refilled every year while earlier
    picks are still in development.

    Mines are ranked on cost + annualised capex per unit of capacity:
        cost + mine_capex / capacity * r / (1 - (1 + r)**-mine_life),   r = discount_rate
    so a mine that is cheap to run but dear to build isn't picked ahead of mines that would pass the
    NPV gate. When every mine's capex is capex_intensity * capacity this ranks the same as cost alone.
    """
    target = ctx.params.incentive_ratio*ctx.capacity_of("operating")
    gap = target - (ctx.capacity_of("incentive") + ctx.capacity_of("developing"))
    r = ctx.params.discount_rate
    annuity = r/(1 - (1 + r)**-ctx.params.mine_life)
    return cheapest_covering(plants, gap,
                             lambda mine: mine.cost + mine_capex(mine, ctx.params)/mine.capacity*annuity)


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------

class SupplyChainStage():
    def __init__(self, supply, demand, name, pipeline, pools=None):
        """Base class for MiningStage and ProcessingStage: one supply chain stage whose plants move
        through a pipeline of pools.

        Stages are mutable: the graph is built once, and every year each stage is advanced in place by
        step(). Past years are kept as deepcopy snapshots by SupplyChain. The pools dict is the source
        of truth: the supply curve mirrors pools["operating"].

        Args:
            supply (callable): Supply for that stage. Its plants become the operating pool.
            demand (CompositeDemand): The child stages and sectors drawing from this stage.
            name (str): Human-readable stage name (e.g. "midstream"). Used so plants and sectors can
                reference the stage by name.
            pipeline (Pipeline): The stage's pools.
            pools (dict, optional): Starting membership, {pool name: list of plants}, for pools other
                than operating. Any pool left out starts empty.
        """

        self.supply = supply
        self.demand = demand
        self.name = name
        # Filled in by each parent stage as it is built around this one
        self.parents = []
        for child in demand.stages:
            child.parents.append(self)
        if demand.sectors and demand.base_price is None:
            raise ValueError(f"Stage {name!r} has sectors drawing from it but its CompositeDemand has no base_price.")
        for sector in demand.sectors:
            for market in self.markets:
                if sector.draws_from(market):
                    sector.set_base_price(market, demand.base_price[market] if isinstance(demand.base_price, dict)
                                          else demand.base_price)
        self.p_eq = None
        # Set by SupplyChain: the smoothed price supply decisions respond to, and the model parameters
        self.decision_price = None
        self.params = None

        self.pipeline = pipeline
        self.pools = pipeline.empty_pools()
        for pool_name, plants in (pools or {}).items():
            if pool_name not in self.pools:
                raise ValueError(f"Unknown pool {pool_name}; this pipeline has {pipeline.names}.")
            self.pools[pool_name] = list(plants)
        self.pools["operating"] = list(self.supply.plants)

    def set_params(self, params):
        """Give the stage its model parameters. Called by SupplyChain when the chain is built.

        Args:
            params (ModelParams): Model parameters.
        """
        self.params = params

    def all_pools(self):
        """Membership view used for recording.

        Returns:
            dict: {pool name: list of plants}, including "operating".
        """
        return dict(self.pools)

    def set_plants(self, plants):
        """Replace this stage's supply-curve plants, rebuilding the curve's cached arrays.

        Args:
            plants (list): The stage's new full list of operating plants.
        """
        self.supply.set_plants(plants)

    @property
    def markets(self):
        """The markets the stage sells on: one per output for a co-product stage, else one named after the stage."""
        return list(self.supply.outputs) if isinstance(self.supply, CoProductCurve) else [self.name]

    def by_market(self, value):
        """{market: value} from a per-stage value (p_eq, decision_price): a number for a one-market stage, a
        {market: value} dict for a co-product stage."""
        return dict(value) if isinstance(self.supply, CoProductCurve) else {self.name: value}

    def from_markets(self, values):
        """The per-stage value (a number, or a dict for a co-product stage) from {market: value}."""
        return {m: values[m] for m in self.markets} if isinstance(self.supply, CoProductCurve) else values[self.name]

    def draws_from(self, market):
        """True if the stage buys from the market."""
        return market in getattr(self.supply, "parent_names", [])

    def parent_prices(self, prices):
        """This stage's parent prices in its supply curve's order (parent_names), as its curve takes them.

        Args:
            prices (dict): {stage name: price}. A parent left out stays at last year's price (the curve's
                upstream price).

        Returns:
            array: One price per parent.
        """
        return np.array([prices.get(name, p_u) for name, p_u in zip(self.supply.parent_names, self.supply.p_u)])

    def demand_on(self, stage_name, prices):
        """Quantity this stage draws from one of its parents at stage prices {stage name: price}.

        Args:
            stage_name (str): The parent stage's name.
            prices (dict): {stage name: price}, including this stage and its parents.

        Returns:
            float: Upstream quantity.
        """
        own = [prices[m] for m in self.markets] if isinstance(self.supply, CoProductCurve) else prices[self.name]
        return self.supply.upstream_demand(stage_name, own, self.parent_prices(prices))

    def demand_at(self, p):
        """Quantity demanded from this stage at price(s) p, with everything else held: each child stage
        at its own equilibrium given p (its other parents at last year's prices), and every other stage
        a sector draws from at the price the sector is anchored at.

        Args:
            p (float or array): Price(s) of this stage.

        Returns:
            float or array: Quantity demanded at each price.
        """
        if isinstance(self.supply, CoProductCurve) or any(isinstance(d.supply, CoProductCurve) for d in self.demand.stages):
            raise NotImplementedError(f"Stage {self.name!r}: demand at a single price isn't defined around a co-product "
                                      "stage, which has a price per output.")
        p_arr = np.atleast_1d(np.asarray(p, dtype=float))
        quantity = np.zeros_like(p_arr)
        for i, pi in enumerate(p_arr):
            for d in self.demand.downstreams:
                if isinstance(d, Sector):
                    prices = {**d.prices, self.name: pi}
                else:
                    prices = {self.name: pi, d.name: d.get_equilibrium_price({self.name: pi})}
                quantity[i] += d.demand_on(self.name, prices)

        return quantity.item() if np.isscalar(p) else quantity

    def get_equilibrium_price(self, parent_prices=None):
        """Find the equilibrium price (intersection of supply and demand) for this stage, at given parent
        prices if need be.

        Args:
            parent_prices (dict, optional): {parent stage name: price}. Parents left out stay at last
                year's price. Defaults to None (all of them).

        Returns:
            float: Equilibrium price.
        """

        if isinstance(self.supply, SupplyCurve2D):
            p_u = self.parent_prices(parent_prices or {})
            costs = self.supply.costs_at(p_u)
            s = lambda p: self.supply(p, p_u=p_u)
        else:
            costs = self.supply.costs
            s = self.supply
        bracket = (max(costs.min() * 0.1, 1e-12), costs.max() * 10.0)
        return find_intersection(s, self.demand_at, bracket=bracket)

    def plot_sd(self, ax, parent_prices=None):
        """Helpful function to plot the supply and demand curves for the stage.

        Args:
            ax (pyplot ax): Axes for the figure
            parent_prices (dict, optional): {parent stage name: price}. Parents left out stay at last
                year's price. Defaults to None (all of them).
        """

        if isinstance(self.supply, SupplyCurve2D):
            p_u = self.parent_prices(parent_prices or {})
            y = np.linspace(1e-20, 1.5*self.supply.costs_at(p_u).max(), 200)
            ax.plot(self.supply(y, p_u=p_u), y, lw=2, zorder=3, label="Supply")
        else:
            y = np.linspace(1e-20, 1.5*self.supply.costs.max(), 200)
            ax.plot(self.supply(y), y, lw=2, zorder=3, label="Supply")

        x_lims = ax.get_xlim()
        ax.plot(self.demand_at(y[::4]), y[::4], lw=2, zorder=3, label="Demand")

        ax.set_xlim(x_lims)
        ax.grid()

        ax.set_xlabel('Quantity')
        ax.set_ylabel('Price')


class MiningStage(SupplyChainStage):
    POOLS = ("resource", "developing", "incentive", "opening", "operating", "closed", "exhausted")

    def __init__(self, supply, demand, name, capex_intensity=None, pools=None, incentive_pool=None,
                 resource_pool=None, grade_fn=default_grade_fn, price_path_fn=flat_decision_price):
        """Subtype of a SupplyChainStage whose mines move through a chain of pools.

        Pools, upstream first: resource -> developing -> incentive -> opening -> operating -> closed,
        plus a frozen exhausted pool. The pools dict is the source of truth: the supply curve is
        rebuilt from pools["operating"] at the end of every step.

        Args:
            supply (callable): Supply for that stage. Its plants become the operating pool.
            demand (callable): Demand for that stage.
            name (str): Human-readable stage name.
            capex_intensity (float, optional): Capex per unit of annual capacity, the same for every mine
                in the stage. Sets the capex of every mine that has none; required unless every mine
                has its own.
            pools (dict, optional): Starting membership, {pool name: list of mines}. Any pool left out
                starts empty.
            incentive_pool (list, optional): Shorthand for pools={"incentive": ...}.
            resource_pool (list, optional): Shorthand for pools={"resource": ...}.
            grade_fn (callable, optional): grade_fn(grade, utilisation, params) -> next year's grade of
                a mine that produced at the given utilisation. Defaults to default_grade_fn.
            price_path_fn (callable, optional): price_path_fn(ctx, stage_name, n_years) -> expected price in
                each production year, used in the NPV. Defaults to flat_decision_price.
        """

        # The two shorthands are just entries in the same starting-membership dict
        starting = dict(pools or {})
        if incentive_pool is not None:
            starting["incentive"] = incentive_pool
        if resource_pool is not None:
            starting["resource"] = resource_pool
        super().__init__(supply, demand, name, Pipeline(self.POOLS, frozen=("exhausted",)), starting)

        self.grade_fn = grade_fn
        self.price_path_fn = price_path_fn
        self.capex_intensity = capex_intensity
        for mines in self.pools.values():
            self._fill_defaults(mines)

    def _fill_defaults(self, mines):
        """Defaults for mines that have none: capex = capex_intensity * capacity, set once and never
        recomputed, and, once the stage has its parameters, reserves = default_reserve_life * capacity.

        Args:
            mines (list): Mines joining the stage (or all of them, when the parameters arrive).
        """
        for mine in mines:
            if mine.capex is None:
                if self.capex_intensity is None:
                    raise ValueError(f"Stage {self.name!r} needs a capex_intensity: mine {mine.uid} has no capex.")
                mine.capex = self.capex_intensity*mine.capacity
            if mine.reserves is None and self.params is not None:
                mine.reserves = self.params.default_reserve_life*mine.capacity

    # Convenience read-only access, so stage.incentive_pool and friends still work
    @property
    def resource_pool(self):
        return self.pools["resource"]

    @property
    def developing_pool(self):
        return self.pools["developing"]

    @property
    def incentive_pool(self):
        return self.pools["incentive"]

    @property
    def opening_pool(self):
        return self.pools["opening"]

    @property
    def operating_pool(self):
        return self.pools["operating"]

    @property
    def closed_pool(self):
        return self.pools["closed"]

    @property
    def exhausted_pool(self):
        return self.pools["exhausted"]

    def set_params(self, params):
        """Give the stage its model parameters, and fill in the reserves of mines that have none
        (params.default_reserve_life years of capacity).

        Args:
            params (ModelParams): Model parameters.
        """
        super().set_params(params)
        if params.closed_destination not in self.pools:
            raise ValueError(f"closed_destination {params.closed_destination!r} is not one of {self.pipeline.names}.")

        for mines in self.pools.values():
            self._fill_defaults(mines)
        self.set_plants(self.pools["operating"])

    def add_plants(self, new_plants):
        """Add mines straight into production, with default capex and reserves for those that have none.

        Args:
            new_plants (list): Mines to add to the operating pool.
        """
        self._fill_defaults(new_plants)
        self.pools["operating"].extend(new_plants)
        self.set_plants(self.pools["operating"])

    def step(self, ctx):
        """Advance the stage by one year, in place. Every decision uses last year's values, and prices
        are the decision price (smoothed equilibrium price).

        1. Depletion of every mine that was operating last year (_deplete).
        2. operating -> exhausted: reserves used up (exhausted).
        3. operating -> closed: cost after depletion above the decision price for closure_years years
           in a row (close_unprofitable).
        4. Ageing of every mine that hasn't moved this step (Pipeline.age).
        5. opening -> operating after construction_time years (after_mine_years).
        6. incentive -> opening: positive NPV (positive_npv).
        7. developing -> incentive after feasibility_time years (after_mine_years).
        8. closed -> closed_destination after closed_cooldown years, marked restarted
           (restart_after_cooldown).
        9. resource -> developing: greedy fill of the incentive gap (fill_incentive_gap).
        10. The supply curve is rebuilt from the operating pool.

        A mine moves at most once per step. The minimum lead time from resource to operating is
        feasibility_time + 1 + construction_time years: a mine that reaches incentive in step 7 can
        first pass the NPV gate in step 6 of the following year. A restarted mine spends
        restart_fraction of feasibility_time and construction_time (rounded up) in those pools.

        Args:
            ctx (StageContext): Read-only view of last year's solved chain.
        """

        if self.p_eq is None:
            raise ValueError("Equilibrium price not set, cannot step stage.")

        params = self.params
        pool_ctx = PoolContext(self, ctx)
        moved = set()
        self._deplete(self.pools["operating"], ctx)
        self.pipeline.move(self.pools, "operating", "exhausted", exhausted, pool_ctx, moved)
        self.pipeline.move(self.pools, "operating", "closed", close_unprofitable, pool_ctx, moved)
        self.pipeline.age(self.pools, moved)
        self.pipeline.move(self.pools, "opening", "operating", after_mine_years("construction_time"),
                           pool_ctx, moved)
        self.pipeline.move(self.pools, "incentive", "opening", positive_npv, pool_ctx, moved)
        self.pipeline.move(self.pools, "developing", "incentive", after_mine_years("feasibility_time"),
                           pool_ctx, moved)
        self.pipeline.move(self.pools, "closed", params.closed_destination, restart_after_cooldown,
                           pool_ctx, moved)
        self.pipeline.move(self.pools, "resource", "developing", fill_incentive_gap, pool_ctx, moved)

        # pools["operating"] is the truth, the supply curve just mirrors it
        self.set_plants(self.pools["operating"])

    def _deplete(self, mines, ctx):
        """Depletion: each mine loses last year's production from its reserves, and its grade moves
        along grade_fn at last year's utilisation (production / nameplate capacity, 0 for a mine a
        scenario has set to zero capacity).

        Args:
            mines (list): The mines that were operating last year.
            ctx (StageContext): Read-only view of last year's solved chain.
        """
        for mine in mines:
            produced = ctx.consumed_by(mine)
            mine.reserves = max(mine.reserves - produced, 0.0)
            utilisation = produced/mine.capacity if mine.capacity > 0 else 0.0
            mine.grade = self.grade_fn(mine.grade, utilisation, self.params)


class ProcessingStage(SupplyChainStage):
    POOLS = ("proposed", "construction", "operating", "idle", "closed")

    def __init__(self, supply, demand, name, capex_intensity, pools=None, price_path_fn=flat_decision_price):
        """Subtype of a SupplyChainStage for processing plants, which are replicable.

        Pools are construction -> operating <-> idle -> closed, and closed is frozen (plants never
        re-enter). New plants are built at the stage's technology frontier when a template plant's NPV
        is positive. Proposed holds known projects without an investment decision: they don't age,
        supply, buy from the parents or learn, and nothing moves them out.

        Waste streams sit in operating for good: they never go idle, close or expand, but they follow
        the learning rule and count in the operating capacity that scales expansion. Recycled supply
        (RecycledSupply, at most one per stage) also stays in operating, but neither learns nor counts in
        that capacity.

        Args:
            supply (callable): Supply for that stage. Its plants become the operating pool.
            demand (callable): Demand for that stage.
            name (str): Human-readable stage name.
            capex_intensity (float): Capex of a new plant per unit of annual capacity.
            pools (dict, optional): Starting membership for "proposed", "construction", "idle" or
                "closed", {pool name: list of plants}.
            price_path_fn (callable, optional): price_path_fn(ctx, stage_name, n_years) -> expected
                price in each production year, used in the template plant NPV. Defaults to
                flat_decision_price.
        """
        super().__init__(supply, demand, name, Pipeline(self.POOLS, frozen=("proposed", "closed")), pools)
        self.capex_intensity = capex_intensity
        self.price_path_fn = price_path_fn
        # Conversion cost of a plant built now; set from the starting plants in set_params
        self.frontier_cost = None
        # The starting regular plants' conversion costs, to spread new plants' costs over (new_plant_spread)
        self.starting_costs = None
        # Production on each market in each year so far, {market: quantity} per year (plant_opening "forecast")
        self.sold = []
        # Inputs whose intensity follows their price, {parent market: (response, base price)}, given to every
        # plant the stage builds (SupplyPlant.intensities_at)
        self.price_responses = {}

    def set_params(self, params):
        """Give the stage its model parameters, and set the starting technology frontier: the
        expansion_cost_percentile conversion cost of the starting regular operating plants.

        Args:
            params (ModelParams): Model parameters.
        """
        super().set_params(params)
        regular = [plant.conversion_cost for plant in self.pools["operating"] if is_regular(plant)]
        self.frontier_cost = float(np.percentile(regular, params.expansion_cost_percentile)) if regular else None
        self.starting_costs = np.array(regular) if regular else None

    def add_plants(self, new_plants):
        """Add plants straight into production, with costs quoted at the stage's current upstream prices.

        Args:
            new_plants (list): Plants to add to the operating pool.
        """
        self.supply.add_plants(new_plants)
        self.pools["operating"] = list(self.supply.plants)

    def add_recycled_supply(self, stock):
        """Add the stage's recycled supply to the operating pool. Its cost is the
        recycling_cost_percentile of the regular operating plants' total costs, set now and kept. It is
        named "<stage> recycled" in the records.

        Args:
            stock (float): Secondary material available in the first year.
        """
        costs = [plant.cost for plant in self.pools["operating"] if is_regular(plant)]
        plant = RecycledSupply(stock, float(np.percentile(costs, self.params.recycling_cost_percentile)),
                               name=f"{self.name} recycled")
        self.pools["operating"].append(plant)
        self.set_plants(self.pools["operating"])

    def step(self, ctx):
        """Advance the stage by one year, in place. Decisions use last year's decision prices.

        1. Ageing of every plant (Pipeline.age), before any move, so years_in_pool counts full years.
        2. idle -> operating: price back at or above the switch-off point (back_above_switch_off); the
           plant produces this year.
        3. idle -> closed after max_idle_years years idle.
        4. operating -> idle: price below the switch-off point (below_switch_off).
        5. Learning on every construction and operating plant except recycled supply (_learn).
        6. construction -> operating after plant_construction_time years.
        7. The technology frontier moves on a year (_advance_frontier).
        8. Expansion with template plants at the frontier and, with build_proposed, known proposed projects
           (_expand), measured on last year's pools.
        9. Waste-stream capacities from their source flows (WasteStream.step) and the recycled-supply
           stock (RecycledSupply.step).
        10. The supply curve is rebuilt from the operating pool, at last year's parent prices.

        A plant that goes idle in year t and never recovers closes in year t + max_idle_years, after
        exactly max_idle_years years without production. A plant that moves in a step can't move
        again in that step, so a plant that restarts can't go idle the same year.

        Args:
            ctx (StageContext): Read-only view of last year's solved chain.
        """
        if self.p_eq is None:
            raise ValueError("Equilibrium price not set, cannot step stage.")

        params = self.params
        pool_ctx = PoolContext(self, ctx)
        moved = set()
        # Last year's pools, before any move, by route: each route's expansion is measured against its own
        routes = list(getattr(self.supply, "routes", {None: None}))
        on = lambda plant, route: route is None or getattr(plant, "route", None) == route
        last_operating = {r: sum(p.capacity for p in self.pools["operating"] if not isinstance(p, RecycledSupply)
                                 and on(p, r)) for r in routes}
        last_regular = {r: [p.capacity for p in self.pools["operating"] if is_regular(p) and on(p, r)] for r in routes}

        self.pipeline.age(self.pools, moved)
        self.pipeline.move(self.pools, "idle", "operating", back_above_switch_off, pool_ctx, moved)
        self.pipeline.move(self.pools, "idle", "closed", after_years(params.max_idle_years), pool_ctx, moved)
        self.pipeline.move(self.pools, "operating", "idle", below_switch_off, pool_ctx, moved)
        self._learn()
        self.pipeline.move(self.pools, "construction", "operating", after_years(params.plant_construction_time),
                           pool_ctx, moved)
        self._advance_frontier()
        self._expand(pool_ctx, last_operating, last_regular, moved)

        for plant in self.pools["operating"]:
            if not is_regular(plant):
                plant.step(ctx)

        self.set_plants(self.pools["operating"])
        if isinstance(self.supply, SupplyCurve2D):
            self.supply.set_upstream_prices(self.parent_prices({m: ctx.price_of(m) for m in self.supply.parent_names}))

    def _learn(self):
        """Learning: conversion cost falls by plant_learning_rate for every plant in construction or
        operating, waste streams included. Idle plants and recycled supply don't learn."""
        for name in ("construction", "operating"):
            for plant in self.pools[name]:
                if not isinstance(plant, RecycledSupply):
                    plant.conversion_cost *= (1 - self.params.plant_learning_rate)

    def _advance_frontier(self):
        """Technology frontier: the conversion cost of a newly built plant falls by technology_rate a year."""
        if self.frontier_cost is not None:
            self.frontier_cost *= (1 - self.params.technology_rate)

    def _expand(self, ctx, last_operating, last_regular, moved):
        """Expansion: start building new capacity when a new plant at the technology frontier, or (with
        build_proposed) a known proposed project, has a positive NPV. A stage with several routes expands each route
        on its own, as below with the route's own plants and proposals; a stage without routes is one route.

        A route's template plant has the frontier conversion cost, the median capacity of the route's regular
        (non-waste) operating plants last year, the route's intensities (and yields) and capex = capex_intensity *
        capacity. A proposed project is valued on its own capacity, conversion cost and capex (capex_intensity *
        capacity if it has none). Of the route's candidates with a positive NPV (plant_npv):
            PI     = NPV / PV(capex)        (profitability index)
            budget = min(max_expansion_share, expansion_speed * highest PI) * the route's operating capacity last year
        (waste streams count in the operating capacity, recycled supply doesn't). Without eligible proposals the
        template takes the whole budget: budget / template capacity plants, rounded to the nearest whole plant. With
        them, the candidates take the budget in order of PI (a proposal first on a tie, then by uid): a proposal
        moves to construction, the same plant, if its capacity fits in what is left, and is skipped otherwise; the
        template takes as many whole plants as fit (rounded down). A route without operating plants last year doesn't
        expand. New template plants are synthetic and get a (year, "construction") entry in their pool_history.

        Args:
            ctx (PoolContext): Context of this stage.
            last_operating (dict): {route: its operating capacity during last year's solve, without recycled supply}.
            last_regular (dict): {route: capacities of its regular operating plants last year}.
            moved (set): uids of plants that moved earlier in this step; updated in place.
        """
        params = self.params
        if params.plant_opening == "forecast":
            self._open_by_forecast(ctx, last_operating, last_regular, moved)
            return
        if self.frontier_cost is None:
            return
        prices = self.from_markets({m: self.price_path_fn(ctx, m, params.plant_life) for m in self.markets})
        parent_prices = {name: self.price_path_fn(ctx, name, params.plant_life)
                         for name in getattr(self.supply, "parent_names", [])}

        def index(plant):
            npv, pv_capex = plant_npv(plant, prices, parent_prices, params)
            return npv, npv/pv_capex if pv_capex > 0 else np.inf

        def build(n, capacity, route):
            for _ in range(n):
                plant = self._new_plant(capacity, route)
                plant.pool_history.append((ctx.year, "construction"))
                self.pools["construction"].append(plant)

        chosen = []
        for route in last_operating:
            if not last_regular[route] or last_operating[route] <= 0:
                continue
            capacity = float(np.median(last_regular[route]))
            template = self._new_plant(capacity, route)
            proposals = []
            if params.build_proposed:
                for plant in self.pools["proposed"]:
                    if route is not None and getattr(plant, "route", None) != route:
                        continue
                    if plant.capex is None:
                        plant.capex = self.capex_intensity*plant.capacity
                    npv, pi = index(plant)
                    if npv > 0:
                        proposals.append((pi, plant))
            npv, pi = index(template)
            candidates = proposals + ([(pi, template)] if npv > 0 else [])
            if not candidates:
                continue
            budget = (min(params.max_expansion_share, params.expansion_speed*max(c[0] for c in candidates))
                      * last_operating[route])
            if not proposals:
                build(int(np.floor(budget/capacity + 0.5)), capacity, route)
                continue
            for _, plant in sorted(candidates, key=lambda c: (-c[0], c[1] is template, c[1].uid)):
                if plant is template:
                    n = int(budget//capacity)
                    build(n, capacity, route)
                    budget -= n*capacity
                elif plant.capacity <= budget:
                    chosen.append(plant)
                    budget -= plant.capacity
        if chosen:
            self.pipeline.move(self.pools, "proposed", "construction",
                               lambda plants, _: [p for p in plants if p in chosen], ctx, moved)

    def _open_by_forecast(self, ctx, last_operating, last_regular, moved):
        """Expansion by forecast (plant_opening "forecast"): each route's candidates, its known proposed projects
        (with build_proposed) and copies of its template plant, are taken cheapest first (by conversion cost), and
        each is built if its NPV is positive at the prices forecast for when it starts producing, with the
        candidates built before it this year and itself in that forecast (so a plant that only breaks even at today's
        price doesn't enter).

        The forecast, for plant_construction_time years ahead: each of the stage's markets needs last year's
        production grown at its average yearly growth over up to the last five years (none before there are two);
        the stage's supply is its operating plants, its plants under construction and the candidates built so far,
        at its parents' decision prices; the forecast prices are where that supply meets those quantities (one
        price per market), held flat over the plant's life. A route builds at most max_expansion_share of its
        operating capacity last year, so it has that many template copies (as many as fit at the median capacity of
        its regular operating plants), with conversion costs spread over the starting plants' and capacities over its
        operating plants', the cheapest the largest (new_plant_spread).

        Args:
            ctx (PoolContext): Context of this stage.
            last_operating (dict): {route: its operating capacity during last year's solve, without recycled supply}.
            last_regular (dict): {route: capacities of its regular operating plants last year}.
            moved (set): uids of plants that moved earlier in this step; updated in place.
        """
        params = self.params
        self.sold.append({m: ctx.ctx.production_of(m) for m in self.markets})
        if self.frontier_cost is None:
            return
        years = params.plant_construction_time
        recent = self.sold[-6:]
        wanted = {}
        for m in self.markets:
            first, last = recent[0][m], recent[-1][m]
            growth = (last/first)**(1/(len(recent) - 1)) - 1 if len(recent) > 1 and first > 0 and last > 0 else 0.0
            wanted[m] = last*(1 + max(growth, 0.0))**years
        parents = getattr(self.supply, "parent_names", [])
        p_u = self.parent_prices(ctx.parent_decision_prices) if parents else None
        parent_paths = {m: np.full(params.plant_life, ctx.parent_decision_prices[m]) for m in parents}
        existing = list(self.pools["operating"]) + list(self.pools["construction"])
        guess = self.by_market(ctx.decision_price)

        def forecast(extra):
            curve = copy.copy(self.supply)
            curve.set_plants(existing + extra)
            names = list(self.markets)
            target = np.array([wanted[m] for m in names])
            scale = np.maximum(target, 1e-9)

            def gap(x):
                p = np.exp(x)
                if isinstance(curve, CoProductCurve):
                    made = curve(p, p_u)
                else:
                    made = np.atleast_1d(curve(p[0], p_u) if parents else curve(p[0]))
                return (made - target)/scale

            x0 = np.log([max(guess[m], 1e-9) for m in names])
            x = least_squares(gap, x0, method="trf", xtol=1e-10, ftol=1e-10).x
            return dict(zip(names, np.exp(x)))

        def npv_at(plant, prices):
            paths = self.from_markets({m: np.full(params.plant_life, prices[m]) for m in self.markets})
            return plant_npv(plant, paths, parent_paths, params)[0]

        built, chosen = [], []
        for route in last_operating:
            if not last_regular[route] or last_operating[route] <= 0:
                continue
            capacity = float(np.median(last_regular[route]))
            ceiling = params.max_expansion_share*last_operating[route]
            n = max(int(ceiling//capacity), 1)
            if params.new_plant_spread > 0 and n > 1 and self.starting_costs is not None:
                base = np.percentile(self.starting_costs, params.expansion_cost_percentile)
                spread = params.new_plant_spread*np.linspace(-1, 1, n)
                costs = [self.frontier_cost*np.percentile(self.starting_costs, 50 + d)/base for d in spread]
                # The cheapest copy is the largest
                sizes = [float(np.percentile(last_regular[route], 50 - d)) for d in spread]
            else:
                costs, sizes = [self.frontier_cost]*n, [capacity]*n
            candidates = [self._new_plant(size, route, c) for size, c in zip(sizes, costs)]
            if params.build_proposed:
                for plant in self.pools["proposed"]:
                    if route is None or getattr(plant, "route", None) == route:
                        if plant.capex is None:
                            plant.capex = self.capex_intensity*plant.capacity
                        candidates.append(plant)
            used = 0.0
            for plant in sorted(candidates, key=lambda p: (p.conversion_cost, p.uid)):
                if used + plant.capacity > ceiling + 1e-9:
                    continue
                if npv_at(plant, forecast(built + chosen + [plant])) > 0:
                    (chosen if plant in self.pools["proposed"] else built).append(plant)
                    used += plant.capacity
        for plant in built:
            plant.pool_history.append((ctx.year, "construction"))
            self.pools["construction"].append(plant)
        if chosen:
            self.pipeline.move(self.pools, "proposed", "construction",
                               lambda plants, _: [p for p in plants if p in chosen], ctx, moved)

    def _new_plant(self, capacity, route, conversion_cost=None):
        """A plant built now on one of the stage's routes (None for a stage without routes): at the technology
        frontier (or the given conversion cost), with the route's intensities (and yields, for a co-product stage,
        the stage's where the route gives none) and capex = capex_intensity * capacity."""
        cost = self.frontier_cost if conversion_cost is None else conversion_cost
        spec = getattr(self.supply, "routes", {}).get(route, {})
        intensities = dict(spec.get("intensities", {}))
        if isinstance(self.supply, CoProductCurve):
            plant = CoProductPlant(capacity, cost, yields={**self.supply.yields, **spec.get("yields", {})},
                                   extraction_costs=dict(self.supply.extraction), intensities=intensities,
                                   capex=self.capex_intensity*capacity, synthetic=True, route=route)
        else:
            plant = SupplyPlant(capacity, cost, intensities=intensities, capex=self.capex_intensity*capacity,
                                synthetic=True, route=route)
        plant.price_responses = dict(self.price_responses)
        return plant
