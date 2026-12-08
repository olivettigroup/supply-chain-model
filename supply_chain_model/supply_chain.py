import copy
import warnings
from dataclasses import dataclass

import numpy as np

from .utils import build_chain, solve_chain, CoProductCurve, SupplyCurve2D, MIN_COST_FACTOR, CLEARING_TOLERANCE
from .supply_chain_stages import MiningStage, ProcessingStage


@dataclass(frozen=True)
class ModelParams:
    """Global model parameters. Values that differ by stage are stage attributes, not parameters.

    Attributes:
        start_year (int): First model year.
        end_year (int): Last model year.
        price_smoothing (str): How the decision price follows the equilibrium price: "exponential"
            (weighted by price_smoothing_weight) or "moving_average" (mean of the last
            moving_average_years equilibrium prices).
        price_smoothing_weight (float): Weight on this year's equilibrium price in the exponential
            decision price. 1 switches smoothing off.
        moving_average_years (int): Years averaged in the moving-average decision price, this year's
            included. At least 1.
        grade_decline_rate (float): Annual ore-grade decline of producing mines, used by the default grade_fn.
        discount_rate (float): Real discount rate in the mine NPV.
        mine_life (int): Years of production counted in the mine NPV.
        feasibility_time (int): Years a mine spends in "developing".
        construction_time (int): Years a mine spends in "opening". At least 1.
        default_reserve_life (float): Reserves of a mine whose data has none, in years of capacity.
        incentive_ratio (float): Target for incentive + developing capacity, as a fraction of the mining
            stage's operating capacity.
        closure_years (int): Years in a row a mine's cost must exceed the decision price before it closes.
        closed_destination (str): Pool a closed mine returns to.
        closed_cooldown (int): Years a mine spends in "closed" before returning.
        restart_fraction (float): Share of its capex, feasibility_time and construction_time a mine pays
            again after closing and coming back (times rounded up). Above 0, at most 1.
        plant_construction_time (int): Years a processing plant spends in "construction". At least 1.
        plant_life (int): Years of production counted in the template plant NPV.
        plant_learning_rate (float): Annual fall in the conversion cost of existing processing plants
            (construction and operating; idle plants don't learn).
        technology_rate (float): Annual fall in the frontier conversion cost of new processing plants.
        expansion_cost_percentile (float): Percentile of the starting regular plants' conversion costs
            that sets the starting frontier.
        expansion_speed (float): Share of last year's operating capacity built per unit of the template
            plant's profitability index.
        max_expansion_share (float): Cap on the capacity built in a year, as a share of last year's
            operating capacity.
        max_idle_years (int): Years a processing plant can stay idle before it closes.
        lifetime_sd_fraction (float): A sector's lifetime standard deviation as a fraction of its mean
            lifetime, when the sector gives none.
        recycling (bool): Offer the sectors' secondary material as recycled supply at the processing
            stages they target. End-of-life flows are worked out either way.
        recycling_cost_percentile (float): Percentile of a target stage's regular operating plants'
            total costs in the first year that sets the cost of its recycled supply.
        build_proposed (bool): Let known proposed processing projects compete with the generic template plant
            for the expansion budget, each on its own NPV. Off: proposed projects are never built.
        plant_opening (str): How processing stages decide what to build. "forecast": candidates, cheapest first,
            each built if it pays at the price forecast for when it starts producing, itself and the ones built
            before it included. "budget": a yearly budget sized by the best profitability index, at last year's prices.
        new_plant_spread (float): For plant_opening "forecast", new template plants' conversion costs spread
            evenly from the (50 - this) to the (50 + this) percentile of the starting plants' conversion costs, and
            their capacities over the same percentiles of the route's operating plants' capacities, the cheapest the
            largest; 0: all at expansion_cost_percentile and the median capacity.
    """
    start_year: int = 2024
    end_year: int = 2050
    price_smoothing: str = "exponential"
    price_smoothing_weight: float = 0.34
    moving_average_years: int = 3
    grade_decline_rate: float = 0.01
    discount_rate: float = 0.15
    mine_life: int = 20
    feasibility_time: int = 4
    construction_time: int = 2
    default_reserve_life: float = 25
    incentive_ratio: float = 0.5
    closure_years: int = 3
    closed_destination: str = "resource"
    closed_cooldown: int = 1
    restart_fraction: float = 0.5
    plant_construction_time: int = 2
    plant_life: int = 25
    plant_learning_rate: float = 0.005
    technology_rate: float = 0.015
    expansion_cost_percentile: float = 50
    expansion_speed: float = 0.5
    max_expansion_share: float = 0.15
    max_idle_years: int = 3
    lifetime_sd_fraction: float = 0.25
    recycling: bool = False
    recycling_cost_percentile: float = 25
    build_proposed: bool = False
    plant_opening: str = "forecast"
    new_plant_spread: float = 10.0

    def __post_init__(self):
        # A mine or plant that passes its NPV gate in year t can produce from year t + 1 at the earliest,
        # so the NPVs' production years only match the pools for construction times of 1 or more
        for name in ("construction_time", "plant_construction_time"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1, got {getattr(self, name)}.")
        if self.closure_years < 1:
            raise ValueError(f"closure_years must be at least 1, got {self.closure_years}.")
        if self.moving_average_years < 1:
            raise ValueError(f"moving_average_years must be at least 1, got {self.moving_average_years}.")
        if self.price_smoothing not in ("exponential", "moving_average"):
            raise ValueError(f"price_smoothing must be 'exponential' or 'moving_average', got {self.price_smoothing!r}.")
        if not 0 < self.restart_fraction <= 1:
            raise ValueError(f"restart_fraction must be above 0 and at most 1, got {self.restart_fraction}.")


class SupplyChain:
    def __init__(self, input_stages, params=None, verbosity=0):
        """Simulates a supply chain with various supply stages througout time.

        The stages are mutable and advanced in place each year. The input stages are deepcopied on the
        way in, so two chains built from the same objects stay independent of each other and of the
        originals.

        Args:
            input_stages (array): List of SupplyChainStages
            params (ModelParams, optional): Model parameters. Defaults to ModelParams().
            verbosity (int, optional): Print the year as it runs if above 0. Defaults to 0.
        """
        # One deepcopy call over the whole list, so the copies share one memo and the graph
        # (parent links, child stages and sectors) stays wired up inside the copy
        own_stages = copy.deepcopy(list(input_stages))

        self.params = params if params is not None else ModelParams()
        self.stages, self.parents, self.markets = build_chain(own_stages[0])
        for stage in self.stages:
            stage.set_params(self.params)
        # The records and every year's context key plants by uid
        uids = [plant.uid for stage in self.stages for plants in stage.all_pools().values() for plant in plants]
        if len(uids) != len(set(uids)):
            raise ValueError("Two plants share a uid; every plant in the chain needs its own.")
        self.mine_idx = [k for k, s in enumerate(self.stages) if isinstance(s, MiningStage)]
        self.plant_idx = [k for k, s in enumerate(self.stages) if not isinstance(s, MiningStage)]

        # Name -> index map. Stage order is stable across years, so this resolves names for every snapshot.
        self.stage_idx = {}
        for k, s in enumerate(self.stages):
            if s.name in self.stage_idx:
                raise ValueError(f"Duplicate stage name {s.name!r}; stage names must be unique.")
            self.stage_idx[s.name] = k
        # Market -> index of the stage selling on it. A co-product stage's own name is not a market, and no market
        # may share a name with another stage.
        self.market_stage = {market: i for i, market in self.markets}
        clashes = [m for m, i in self.market_stage.items() if self.stage_idx.get(m, i) != i]
        if len(self.market_stage) < len(self.markets) or clashes:
            raise ValueError(f"Market names must be unique and differ from the names of other stages: {clashes}.")

        # Every sector once, however many stages it draws from
        self.sectors = []
        for stage in self.stages:
            for sector in stage.demand.sectors:
                if not any(sector is known for known in self.sectors):
                    self.sectors.append(sector)
        for sector in self.sectors:
            for name in sector.I0:
                if name not in self.market_stage or not any(sector is d for d in self.stages[self.market_stage[name]].demand.sectors):
                    raise ValueError(f"Sector {sector.name!r} draws from {name!r}, which is not a market of a stage "
                                     "whose CompositeDemand lists the sector.")
        for sector in self.sectors:
            sector.set_params(self.params)
        if self.params.recycling:
            self._add_recycled_supply()

        # Filled in as the run goes: deepcopy snapshots, prices by name, one record row per plant per year,
        # one demand row per sector per drawn stage per year
        self.stages_history = {}
        self.prices = {}
        self.records = []
        self.demand_records = []

        self._current_year = None
        self.verbosity = verbosity

    def _secondary_inflows(self):
        """This year's secondary material per target stage: the sum over sectors and drawn stages of
        secondary(s, e) whose recycling target is that stage.

        Returns:
            dict: {target stage name: secondary material}.
        """
        inflows = {}
        for sector in self.sectors:
            for stage, amount in sector.secondary.items():
                target = sector.recycling_targets[stage]
                inflows[target] = inflows.get(target, 0.0) + amount
        return inflows

    def _add_recycled_supply(self):
        """Give every stage that a sector's recycling targets name one recycled-supply plant, stocked
        with the first year's secondary material. Only processing stages can take recycled material.
        Sectors without a lifetime have no end of life, so their targets are not used.
        """
        inflows = self._secondary_inflows()
        recycling = [sector for sector in self.sectors if sector.lifetime is not None]
        for sector in recycling:
            for target in sector.recycling_targets.values():
                if target not in self.stage_idx:
                    raise ValueError(f"Sector {sector.name!r} sends recycled material to {target!r}, which is not a stage.")
                stage = self.stages[self.stage_idx[target]]
                if not isinstance(stage, ProcessingStage) or isinstance(stage.supply, CoProductCurve):
                    raise ValueError(f"Sector {sector.name!r} sends recycled material to {target!r}; only "
                                     "processing stages with one output can take recycled material.")
        for target in dict.fromkeys(t for sector in recycling for t in sector.recycling_targets.values()):
            self.stages[self.stage_idx[target]].add_recycled_supply(inflows.get(target, 0.0))

    def snapshot(self, t):
        """Stages for a given year.

        Returns the frozen copy for a finished year, and the live objects for the year currently being
        built, so a scenario can read last year and write this year.

        Args:
            t (int): Year.

        Returns:
            list: SupplyChainStages, in canonical order.
        """
        if t in self.stages_history:
            return self.stages_history[t]
        if t == self._current_year:
            return self.stages
        raise KeyError(f"No stages for year {t}; the run covers {sorted(self.stages_history)}.")

    def stage(self, name, t):
        """Get a stage by name (or by the name of a market it sells on) for a given year."""
        return self.snapshot(t)[self.stage_idx[name] if name in self.stage_idx else self.market_stage[name]]

    def market_prices(self, which="p_eq"):
        """{market: price} of the live stages: their equilibrium prices, or with which="decision_price" their
        decision prices."""
        return {m: p for s in self.stages for m, p in s.by_market(getattr(s, which)).items()}

    @property
    def stage_names(self):
        """Stage names in canonical (snapshot) order."""
        return list(self.stage_idx)

    def plant_stages(self, t):
        """Handy helper to get the plant stages for a given year."""
        return [self.snapshot(t)[k] for k in self.plant_idx]

    def mine_stages(self, t):
        """Handy helper to get the mine stages for a given year."""
        return [self.snapshot(t)[k] for k in self.mine_idx]

    def records_df(self):
        """The per-plant records as a DataFrame.

        One row per plant per pool per year, so pool stats are a groupby and a single plant's history
        is a filter on its uid.

        Returns:
            pandas.DataFrame: The recorded rows.
        """
        import pandas as pd
        return pd.DataFrame(self.records)

    def demand_df(self):
        """Sector demand as a DataFrame: one row per sector per drawn stage per year.

        Columns: year, sector, stage, nominal_volume (V_nom), volume (V at the solved prices),
        input_price (P at the solved prices), p_nom (P_nom), intensity, consumption (intensity *
        volume, what the sector took from the stage), eol and secondary (that year's end-of-life and
        secondary material), and backcast. Backcast rows (backcast = True) cover the years before the
        run of sectors with a lifetime, with only nominal_volume, intensity and consumption filled in.

        Returns:
            pandas.DataFrame: The recorded rows.
        """
        import pandas as pd
        return pd.DataFrame(self.demand_records)

    def demand_elasticities(self, step=1e-4):
        """Price elasticities of sector demand at the latest solved prices, with no re-solve.

        Entry (i, j) is the % change in the sector demand on stage i per 1% change in stage j's price,
        all other prices held: the diagonal holds each stage's own-price elasticity, the rest the
        coupling through shared sectors. Only stages that sectors draw from are included.

        Args:
            step (float, optional): Log price step of the central difference. Defaults to 1e-4.

        Returns:
            pandas.DataFrame: Rows are the demand stages, columns the stages whose price moves.
        """
        import pandas as pd
        names = [m for s in self.stages for m in s.markets if any(sector.draws_from(m) for sector in s.demand.sectors)]
        prices = self.market_prices()

        def log_demand(market, at):
            return np.log(sum(sector.demand_on(market, at) for sector in self.stages[self.market_stage[market]].demand.sectors
                              if sector.draws_from(market)))

        table = {}
        for j in names:
            up = {**prices, j: prices[j]*np.exp(step)}
            down = {**prices, j: prices[j]*np.exp(-step)}
            table[j] = [(log_demand(i, up) - log_demand(i, down))/(2*step) for i in names]
        return pd.DataFrame(table, index=names)

    def prices_df(self):
        """Prices as a DataFrame indexed by year: one column per stage with the equilibrium price,
        then one "<stage> (decision)" column per stage with the decision price."""
        import pandas as pd
        return pd.DataFrame.from_dict(self.prices, orient="index").rename_axis("year")

    def solve_prices(self):
        """Solve for the equilibrium prices of the live stages and write them onto the stages.

        Warns if a stage's market did not clear (supply - demand above CLEARING_TOLERANCE of its
        capacity), and if the MIN_COST_FACTOR cost floor binds at the solved prices, since the floor is
        only meant to keep the solver's trial prices well defined.
        """

        empty = [s.name for s in self.stages if len(s.supply.plants) == 0]
        if empty:
            raise ValueError(
                f"Stage(s) {empty} have no plants left, so there is no supply curve to solve. "
                "For a MiningStage this usually means every operating mine closed or ran out and the "
                "pipeline did not open anything to replace them.")

        # Warm start from last year's prices when we have them. Once the chain has run a while these
        # sit much closer to the answer than the per-stage cost means the solver would otherwise use.
        p0 = None
        if all(s.p_eq is not None for s in self.stages):
            last = self.market_prices()
            p0 = [last[m] for _, m in self.markets]

        res, imbalance = solve_chain(self.stages, self.parents, self.markets, p0=p0)
        for s in self.stages:
            s.p_eq = s.from_markets(res)

        for (_, market), r in zip(self.markets, imbalance):
            if abs(r) > CLEARING_TOLERANCE:
                # Supply above demand only survives the solve at the price's lower bound
                why = (" (supply exceeds demand even at the lowest price allowed, half the cheapest cost)"
                       if r > 0 else "")
                warnings.warn(f"{self._current_year}: the market {market!r} did not clear: supply - "
                              f"demand = {r:.2e} x its capacity{why}.")

        prices = dict(res)
        for s in self.stages:
            if isinstance(s.supply, SupplyCurve2D) and s.parents:
                p_u = np.atleast_1d(np.asarray(s.parent_prices(prices), dtype=float))
                unfloored = s.supply.conversion_costs + (s.supply.intensities_at(p_u)*p_u).sum(axis=1)
                n_floored = int(np.sum(unfloored < MIN_COST_FACTOR*s.supply.costs))
                if n_floored:
                    warnings.warn(f"{self._current_year}: the MIN_COST_FACTOR cost floor binds for "
                                  f"{n_floored} plant(s) of stage {s.name!r} at the solved prices.")

    def _smooth_decision_prices(self):
        """Update every stage's decision price from the price just solved.

        - "exponential": P̄_t = w * p_eq_t + (1 - w) * P̄_{t-1}, with w = params.price_smoothing_weight.
        - "moving_average": P̄_t = mean of p_eq over the last moving_average_years years, t included
          (over the years run so far, early on).
        In the first year the decision price is p_eq either way.
        """
        params = self.params
        n_past = params.moving_average_years - 1
        # self.prices holds the years already recorded, all before this one
        past = sorted(self.prices)[len(self.prices) - n_past:] if n_past > 0 else []
        w = params.price_smoothing_weight
        for s in self.stages:
            now = s.by_market(s.p_eq)
            if params.price_smoothing == "moving_average":
                smoothed = {m: float(np.mean([self.prices[y][m] for y in past] + [p])) for m, p in now.items()}
            elif s.decision_price is None:
                smoothed = now
            else:
                before = s.by_market(s.decision_price)
                smoothed = {m: w*p + (1 - w)*before[m] for m, p in now.items()}
            s.decision_price = s.from_markets(smoothed)

    def run(self, n_iterations=None, scenario=None):
        """Run the supply chain simulation from params.start_year. A chain runs once; build a new one
        (e.g. with chain_from_inputs) for another run.

        Args:
            n_iterations (int, optional): Number of years to simulate after the initial one. Defaults to
                running through params.end_year.
            scenario (callable, optional): Scenario callback ``scenario(chain, t)`` invoked each year after that
                year's stages are built but before prices are solved. It may move plants between pools
                and change them in place; every supply curve is rebuilt from its operating pool after it.
                New mines should join through MiningStage.add_plants, which fills in their defaults.
                Defaults to None (baseline run).
        """
        if self.stages_history:
            raise RuntimeError("This chain has already run; build a new chain for another run.")
        if n_iterations is None:
            n_iterations = self.params.end_year - self.params.start_year

        for i in range(n_iterations + 1):
            t = self.params.start_year + i
            self._current_year = t
            if self.verbosity > 0: print(f"Year {t}")

            # The initial year is whatever was passed in; later years are stepped in place from it
            if i > 0:
                # Built once, eagerly, from last year's solved chain. Stages may only read this, never
                # each other, so it doesn't matter what order they get stepped in.
                ctx = StageContext(self.stages, t)
                for sector in self.sectors:
                    sector.step(ctx, self.params)
                ctx.add_secondary(self._secondary_inflows())
                for stage in self.stages:
                    stage.step(ctx)

            # Scenario hook can mutate this year's stages before they're solved; the curves then follow
            # the pools again
            if scenario is not None:
                scenario(self, t)
                for stage in self.stages:
                    stage.set_plants(stage.pools["operating"])

            self.solve_prices()
            self._smooth_decision_prices()

            # Freeze the year: one deepcopy call so the snapshot's internal graph stays consistent
            self.stages_history[t] = copy.deepcopy(self.stages)
            self._record(t)

    def _record(self, t):
        """Write this year's prices, one row per sector per drawn stage, and one row per plant into the
        flat records lists.

        Args:
            t (int): Year being recorded.
        """
        prices = self.market_prices()
        self.prices[t] = dict(prices)
        self.prices[t].update({f"{m} (decision)": p for m, p in self.market_prices("decision_price").items()})

        if t == self.params.start_year:
            for sector in self.sectors:
                for year in sorted(y for y in sector.history if y < t):
                    volume, intensities = sector.history[year]
                    for name, intensity in intensities.items():
                        self.demand_records.append({
                            "year": year, "sector": sector.name, "stage": name, "nominal_volume": volume,
                            "intensity": intensity, "consumption": intensity*volume, "backcast": True,
                        })
        for sector in self.sectors:
            volume = sector.volume(prices)
            for name, intensity in sector.intensities.items():
                self.demand_records.append({
                    "year": t, "sector": sector.name, "stage": name,
                    "nominal_volume": sector.V, "volume": volume,
                    "input_price": sector.price(prices), "p_nom": sector.P_nom,
                    "intensity": intensity, "consumption": intensity*volume,
                    "eol": sector.eol[name], "secondary": sector.secondary[name], "backcast": False,
                })

        for stage in self.stages:
            coproduct = isinstance(stage.supply, CoProductCurve)
            produced = {m: {p.uid: float(q) for p, q in zip(stage.supply.plants, out)}
                        for m, out in _market_output(stage).items()}

            for pool_name, plants in stage.all_pools().items():
                for plant in plants:
                    for market in stage.markets:
                        row = {
                            "year": t,
                            "stage": stage.name,
                            "pool": pool_name,
                            "uid": plant.uid,
                            "name": plant.name,
                            "capacity": plant.capacity,
                            "cost": plant.cost,
                            # Only the operating pool actually produces anything
                            "production": produced[market].get(plant.uid, 0.0),
                            "grade": getattr(plant, "grade", None),
                            "reserves": getattr(plant, "reserves", None),
                            "years_in_pool": getattr(plant, "years_in_pool", 0),
                        }
                        if coproduct:
                            # One row per output: its market and capacity; cost stays per tonne of feed
                            row.update(market=market, capacity=plant.output_capacity()[market])
                        if getattr(plant, "route", None) is not None:
                            row["route"] = plant.route
                        self.records.append(row)


def _plant_output(stage, prices=None):
    """Per-plant output of a solved stage, at its own price and its parents'.

    Args:
        stage (SupplyChainStage): A stage with p_eq set.
        prices (dict, optional): {market: price}, used to look up the parents' prices. Defaults to
            reading them off the parent stages.

    Returns:
        array: Quantity produced by each of the stage's plants; for a co-product stage, the feed each processed.
    """
    if isinstance(stage.supply, CoProductCurve):
        return _coproduct_output(stage, prices)[1]
    if not isinstance(stage.supply, SupplyCurve2D):
        return stage.supply._plant_quantities(stage.p_eq)
    return stage.supply._plant_quantities(stage.p_eq, stage.parent_prices(_parent_market_prices(stage, prices)))


def _market_output(stage, prices=None):
    """Per-plant output of a solved stage on each market it sells on (arguments as for _plant_output).

    Returns:
        dict: {market: quantity each plant made for it}.
    """
    if isinstance(stage.supply, CoProductCurve):
        outputs = _coproduct_output(stage, prices)[0]
        return {market: outputs[:, j] for j, market in enumerate(stage.markets)}
    return {stage.name: _plant_output(stage, prices).ravel()}


def _coproduct_output(stage, prices):
    """(outputs, shape (plants, outputs); feed processed per plant) of a solved co-product stage."""
    own = [stage.p_eq[market] for market in stage.markets]
    return stage.supply.quantities(own, stage.parent_prices(_parent_market_prices(stage, prices)))


def _parent_market_prices(stage, prices):
    """{market: price} to read a stage's parent prices from: the given prices, or its parent stages' p_eq."""
    if prices is not None:
        return prices
    return {m: p for parent in stage.parents for m, p in parent.by_market(parent.p_eq).items()}


class StageContext:
    def __init__(self, stages, year):
        """Read-only view of the just-solved chain, so a plant's step() can look up global info by name.

        Everything is worked out up front. The stages get mutated one by one afterwards, so anything
        read lazily would see a half-updated chain.

        Args:
            stages (list): Last year's solved SupplyChainStages (each with p_eq set).
            year (int): The year being stepped into.
        """
        self.year = year
        self._secondary = {}
        self._prices = {m: p for s in stages for m, p in s.by_market(s.p_eq).items()}
        self._decision_prices = {m: p for s in stages for m, p in s.by_market(s.decision_price).items()}

        # Per-plant realized output at equilibrium, and which stage each plant belongs to, keyed by uid
        self._production = {}
        self._produced = {}
        self._stage_name = {}
        for s in stages:
            quantities = _plant_output(s, self._prices).ravel()
            self._production[s.name] = float(quantities.sum())
            for market, out in _market_output(s, self._prices).items():
                self._production[market] = float(out.sum())
            for plant, q in zip(s.supply.plants, quantities):
                self._produced[plant.uid] = float(q)
                self._stage_name[plant.uid] = s.name

    def price_of(self, name):
        """This year's equilibrium price of the named market."""
        return self._prices[name]

    def decision_price_of(self, name):
        """This year's decision price (smoothed equilibrium price) of the named market."""
        return self._decision_prices[name]

    def production_of(self, name):
        """This year's total production on the named market, or of the named stage (a co-product stage: feed processed)."""
        return self._production[name]

    def stage_name_of(self, plant):
        """Name of the stage the given plant belongs to."""
        return self._stage_name[plant.uid]

    def add_secondary(self, inflows):
        """Give the context this year's secondary material per target stage. Called by SupplyChain.run
        once the sectors have stepped, before any stage steps.

        Args:
            inflows (dict): {target stage name: secondary material}.
        """
        self._secondary = dict(inflows)

    def secondary_into(self, name):
        """This year's secondary material sent to the named stage (0 if none)."""
        return self._secondary.get(name, 0.0)

    def consumed_by(self, plant):
        """This plant's own realized output at equilibrium (what it actually produced/consumed last year)."""
        return self._produced.get(plant.uid, 0.0)
