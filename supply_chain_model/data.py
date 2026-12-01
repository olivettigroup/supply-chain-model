"""Model inputs: the ModelInput tables, filling pools from stage summaries, validation, building a chain, and
Excel input and output. Synthetic test worlds are made in ``worlds.py``, which is not part of the model.

A chain can be built and run from ModelInput tables (plain dicts of numpy arrays) without any
workbook: pandas and openpyxl are only imported by the Excel functions.
"""
import re
import warnings
from dataclasses import dataclass, field, fields, replace

import numpy as np
from scipy.optimize import brentq

from .supply_chain import ModelParams, SupplyChain
from .supply_chain_stages import (
    Mine, MiningStage, ProcessingStage, SupplyPlant, WasteStream, default_grade_fn, mine_npv, plant_npv,
)
from .utils import (
    CompositeDemand, RecyclingTechnology, Sector, SupplyCurve, SupplyCurve2D, generate_cost_curve, plant_quantities,
)

NAN = np.nan

# Every input table: {column: (value of a missing entry, meaning and units)}. Prices and costs are in
# real 2024 currency per quantity unit of their stage. In a workbook each table is one sheet (TITLES),
# except plants, which get one sheet per stage (PLANT_SHEET_COLUMNS).
SHEETS = {
    "stages": {
        "stage": ("", "Stage name, unique."),
        "type": ("", "'mining' or 'processing'. A mining stage must be the root (it buys from no stage)."),
        "eta": (NAN, "Supply elasticity of each plant once the price is above its cost."),
        "quantity_unit": ("", "Unit of the stage's quantities (e.g. t)."),
        "price_unit": ("", "Unit of the stage's prices (e.g. $/t)."),
        "capex_intensity": (NAN, "Capex of new capacity per unit of annual capacity. Required for processing stages, and for mining stages unless every mine gives its own capex."),
        "base_price": (NAN, "The stage's price at which the V0 of the sectors drawing from it apply. Required when sectors draw from the stage."),
    },
    "stage_inputs": {
        "stage": ("", "Processing stage that buys the input."),
        "parent": ("", "Stage it buys the input from."),
        "intensity": (NAN, "Parent material per unit of the stage's output."),
        "intensity_unit": ("", "Unit of intensity, '<parent quantity_unit>/<stage quantity_unit>'. Optional; checked when given."),
        "ref_parent_price": (NAN, "Parent price at which the stage's plant costs in `plants` are quoted. Blank: 0, so "
                                  "the costs leave this input out."),
    },
    "plants": {
        "stage": ("", "Stage the plant belongs to."),
        "plant_name": ("", "Optional label."),
        "kind": ("", "'mine' (mining stages), 'plant' or 'waste' (processing stages)."),
        "pool": ("", "Mining: resource, developing, incentive, opening, operating, closed or exhausted. Processing: construction, operating, idle or closed."),
        "capacity": (NAN, "Annual capacity, in the stage's quantity unit."),
        "cost": (NAN, "Total cost per unit; for a processing plant, at the stage's ref_parent_price of each parent."),
        "grade": (1.0, "Ore grade (mines)."),
        "capex": (NAN, "Total capex in currency. Blank: capex_intensity x capacity."),
        "reserves": (NAN, "Remaining reserves in quantity units (mines). Blank: default_reserve_life x capacity."),
        "years_in_pool": (0, "Full years already spent in the current pool."),
        "synthetic": (False, "True for plants made by the generator or the stage-summary fill."),
        "capacity_ratio": (NAN, "Waste streams: share of the source stage's production that becomes scrap."),
        "source": ("", "Waste streams: stage whose production feeds the stream (blank: its own stage)."),
        "mode": ("", "Waste streams: 'flow' or 'stock' (blank: flow)."),
    },
    "stage_summaries": {
        "stage": ("", "Stage whose pool is filled."),
        "pool": ("", "Pool to fill (as in `plants`)."),
        "total_capacity": (NAN, "Total capacity the pool should have, known plants included. Blank on an operating "
                                "row: the stage is given at minimum detail and every pool of it is worked out "
                                "(fill_from_summaries)."),
        "n_plants": (NAN, "Number of plants the pool should have, known plants included."),
        "cost_p10": (NAN, "10th percentile of the pool's plant costs (same basis as `plants`)."),
        "cost_p50": (NAN, "Median plant cost."),
        "cost_p90": (NAN, "90th percentile of the pool's plant costs."),
        "conversion_p50": (NAN, "Typical (median) conversion cost of a processing stage given at minimum detail, "
                                "without the material bought."),
    },
    "demand_sectors": {
        "sector": ("", "Sector name (e.g. EVs)."),
        "volume_unit": ("", "Unit of the sector's volume (e.g. vehicles sold)."),
        "V0": (NAN, "Driver in the first year."),
        "cagr": (0.0, "Driver growth rate at the start of the run."),
        "phi": (1.0, "Factor by which volume growth is scaled by end_year (1: constant growth)."),
        "chi": (1.0, "Factor by which every intensity of the sector has changed by end_year (1: constant)."),
        "elasticity": (NAN, "Price elasticity of the volume to the sector's input price."),
        "material_cost_share": (1.0, "Share of the sector's product cost made up by the materials it draws, at the base prices (e.g. 0.02). Above 0, at most 1."),
        "lifetime": (NAN, "Mean product lifetime in years. Blank: no end-of-life flows."),
        "lifetime_sd": (NAN, "Standard deviation of the lifetime. Blank: lifetime_sd_fraction x lifetime."),
        "collection_rate": (1.0, "Share of end-of-life products collected."),
        "disassembly_rate": (1.0, "Share of the collected material that can be physically extracted."),
        "technology": ("", "Recycling technology the scrap goes through (from `recycling_technologies`). Blank: nothing is recovered."),
        "history_growth": (NAN, "Driver growth rate before the run, used by the backcast. Blank: the sector's own equations."),
    },
    "sector_intensities": {
        "sector": ("", "Sector (from `demand_sectors`)."),
        "stage": ("", "Stage the sector draws material from."),
        "I0": (NAN, "Material drawn per volume unit in the first year."),
        "intensity_unit": ("", "Unit of I0, '<stage quantity_unit>/<volume_unit>'. Optional; checked when given."),
        "recycling_target": ("", "Processing stage the recycled material re-enters. Blank: the stage it was drawn from."),
    },
    "recycling_technologies": {
        "technology": ("", "Technology name."),
        "stage": ("", "Stage (element) the rate applies to; elements not listed are not recovered."),
        "recovery_rate": (NAN, "Share of the element in collected, disassembled scrap that the technology recovers."),
    },
    "parameters": {
        "name": ("", "A ModelParams field."),
        "value": ("", "Its value. Parameters left out keep their defaults."),
        "description": ("", "What the parameter does."),
    },
}

# Workbook sheet of each table, and what it holds (the first sheet, "Sheets", lists these)
TITLES = {
    "stages": ("Stages", "One row per stage of the chain: its type and its stage-level inputs."),
    "stage_inputs": ("Stage inputs", "One row per stage and parent it buys from: the parent material per unit of "
                                     "output, and the parent price the stage's plant costs are quoted at."),
    "plants": ("Plants - <stage>", "One sheet per stage, one row per plant (mine, processing plant or waste stream) "
                                   "in any pool. Rename the sheet after the stage; empty plant sheets are ignored."),
    "stage_summaries": ("Stage summaries", "Totals and cost percentiles of a stage's pool (or, for a stage given at "
                                           "minimum detail, a plant count and typical conversion cost), used to fill "
                                           "in the plants the plant sheets lack."),
    "demand_sectors": ("Demand sectors", "One row per demand sector (e.g. EVs): its volume, growth, elasticity and end of life."),
    "sector_intensities": ("Sector intensities", "How much each sector draws from each stage per volume unit, and "
                                                 "where its recycled material goes."),
    "recycling_technologies": ("Recycling technologies", "Recovery rate of each recycling technology for each element."),
    "parameters": ("Parameters", "Model parameters (ModelParams); left-out parameters keep their defaults."),
}
PLANTS_PREFIX = "Plants - "

# Plant columns on a stage's sheet (the stage is the sheet's name; mining stages hold mines only)
PLANT_SHEET_COLUMNS = {
    "mining": ["plant_name", "pool", "capacity", "cost", "grade", "capex", "reserves", "years_in_pool",
               "synthetic"],
    "processing": ["plant_name", "kind", "pool", "capacity", "cost", "capex", "years_in_pool", "synthetic",
                   "capacity_ratio", "source", "mode"],
}

PIPELINES = {"mining": MiningStage.POOLS, "processing": ProcessingStage.POOLS}

# Numerical guard: generated costs never fall below this fraction of their stage's reference price
MIN_GENERATED_COST_FRACTION = 0.01


def _empty(sheet):
    return _table([], sheet)


@dataclass
class ModelInput:
    """Model inputs as one table per workbook sheet.

    Each table is a dict {column: numpy array} with one entry per row, with the columns in SHEETS. In a
    workbook each table is one sheet (TITLES), except plants, which are split into one sheet per stage.
    Costs in `plants` and `stage_summaries` are total costs: for a processing plant, at its stage's
    ref_parent_price of each parent.

    Attributes:
        stages (dict): One row per stage.
        plants (dict): One row per plant, in long format (stage and pool are columns).
        demand_sectors (dict): One row per demand sector.
        sector_intensities (dict): One row per sector and stage it draws from.
        stage_inputs (dict): One row per stage and parent it buys from (none for the root, so a
            one-stage chain can leave it out).
        recycling_technologies (dict): One row per technology and element it recovers.
        stage_summaries (dict): One row per (stage, pool) to fill from totals and cost percentiles, or per stage
            given at minimum detail.
        parameters (dict): ModelParams values that differ from the defaults.
    """
    stages: dict
    plants: dict
    demand_sectors: dict
    sector_intensities: dict
    stage_inputs: dict = field(default_factory=lambda: _empty("stage_inputs"))
    recycling_technologies: dict = field(default_factory=lambda: _empty("recycling_technologies"))
    stage_summaries: dict = field(default_factory=lambda: _empty("stage_summaries"))
    parameters: dict = field(default_factory=lambda: _empty("parameters"))


def _rows(table):
    """The rows of a table as a list of dicts."""
    return [dict(zip(table, values)) for values in zip(*table.values())]


def _table(rows, sheet):
    """A table {column: array} of a sheet from a list of row dicts; missing entries take the column's default."""
    return {name: np.array([row.get(name, default) for row in rows], dtype=object if isinstance(default, str) else None)
            if rows else np.array([], dtype=object if isinstance(default, str) else float)
            for name, (default, _) in SHEETS[sheet].items()}


def _missing(value):
    """True for an empty string or a NaN, the two ways a table marks a missing entry."""
    return value is None or value == "" or (isinstance(value, float) and np.isnan(value))


def _value(x, default=None):
    """x, or default when x is missing."""
    return default if _missing(x) else x


def _parents(names, inputs):
    """{stage: {parent: its stage_inputs row}} for every named stage, {} for a stage that buys from none.

    Args:
        names (iterable): Stage names.
        inputs (list): Rows of the stage_inputs table. The returned dict holds these same row dicts.

    Returns:
        dict: The parents of each stage.
    """
    return {name: {row["parent"]: row for row in inputs if row["stage"] == name} for name in names}


def _top_down(parents):
    """Stage names with every stage after all its parents: from the root, each stage's children in table
    order, a child with several parents once the last of them is placed. Stages in a loop of parents are
    left out.

    Args:
        parents (dict): {stage: its parents} (_parents).

    Returns:
        list: The ordered stage names.
    """
    order = [name for name, ps in parents.items() if not ps]
    for name in order:
        order += [child for child, ps in parents.items()
                  if name in ps and child not in order and all(p in order for p in ps)]
    return order


def _parameter_descriptions():
    """{ModelParams field: description}, read from the ModelParams docstring."""
    doc = ModelParams.__doc__.split("Attributes:")[1]
    descriptions, name = {}, None
    for line in doc.splitlines():
        match = re.match(r"\s{8}(\w+) \(\w+\): (.*)", line)
        if match:
            name = match.group(1)
            descriptions[name] = match.group(2)
        elif name and line.strip():
            descriptions[name] += " " + line.strip()
    return descriptions


def _parameter_rows(params):
    """One parameters row per ModelParams field, with the value from params."""
    descriptions = _parameter_descriptions()
    return [{"name": f.name, "value": getattr(params, f.name), "description": descriptions.get(f.name, "")}
            for f in fields(ModelParams)]


def _years_in_pool(n, residence, rng):
    """Desynchronised years_in_pool for plants in a timed pool: uniform on [0, residence - 1]."""
    return rng.integers(0, max(residence, 1), n)


def _known_capacity(known, pool):
    """Total capacity of the known plants in one pool."""
    return sum(row["capacity"] for row in known if row["pool"] == pool)


def _residual(known, pool, target, stage):
    """Capacity left to generate in a pool once its known plants are placed; warns if they exceed it."""
    residual = target - _known_capacity(known, pool)
    if residual < 0:
        warnings.warn(f"Known plants in {stage!r} {pool} exceed the target capacity ({target:.4g}); "
                      "nothing is generated for that pool.")
    return max(residual, 0.0)


def _plant_rows(stage, kind, pool, capacities, costs, **columns):
    """Rows of generated plants; each extra column is a scalar or an array with one value per plant."""
    rows = []
    for i, (capacity, cost) in enumerate(zip(capacities, costs)):
        row = {"stage": stage, "plant_name": f"{stage} {pool} {i}", "kind": kind, "pool": pool,
               "capacity": float(capacity), "cost": float(cost), "synthetic": True}
        row.update({key: value[i] if np.ndim(value) else value for key, value in columns.items()})
        rows.append(row)
    return rows


def _costs_at_percentiles(raw, targets):
    """Map drawn costs onto target percentiles: linear between the draws' own P10, P50 and P90 and the
    targets, and extended beyond them with the end segments' slopes. Never below
    MIN_GENERATED_COST_FRACTION of the target median. The mapped costs' percentiles hit the targets
    exactly when no bend of the mapping falls between the two plants a percentile interpolates between,
    and closely otherwise.

    Args:
        raw (array): Drawn costs, any scale.
        targets (tuple): (P10, P50, P90) the costs should have.

    Returns:
        array: The costs.
    """
    c10, c50, c90 = (float(c) for c in targets)
    x10, x50, x90 = np.percentile(raw, [10, 50, 90])
    low = (c50 - c10)/(x50 - x10) if x50 > x10 else 0.0
    high = (c90 - c50)/(x90 - x50) if x90 > x50 else 0.0
    costs = np.where(raw <= x50, c50 + (raw - x50)*low, c50 + (raw - x50)*high)
    return np.maximum(costs, MIN_GENERATED_COST_FRACTION*c50)


# Settings of the fill-in's rules for a stage given at minimum detail (fill_from_summaries). They follow the shape
# of worlds.generate_inputs but are kept apart from it: the model's fill-in may change, the test worlds may not.
MINIMUM_FILL = {
    "cost_curve_steepness": 2.0,          # P90 / P25 ratio of operating and incentive mine costs
    "p90_margin": 0.2,                    # the P90 operating mine cost is the price x (1 - p90_margin)
    "max_cost_margin": 0.02,              # plants outside the costliest share cost at most (1 - this) x the price
    "share_above_price": 0.05,            # share of operating capacity that starts above the price
    "max_cost_factor": 1.2,               # dearest starting cost of an operating plant, as a multiple of the price
    "reserve_life_range": (15, 40),       # range of mines' full reserves, in years of capacity
    "incentive_cost_spread": 1.5,         # incentive and developing mine costs capped at this x the break-even cost
    "resource_years": 300,                # resource-pool reserves, in years of base production
    "resource_cost_max_factor": 3,        # resource mine costs spread from the break-even cost up to this x it
    "capex_price_ratio": 1.4,             # mining capex_intensity = this x the mining price
    "processing_cost_steepness": 1.5,     # P90 / P25 ratio of processing conversion costs
    "plant_capex_conversion_ratio": 3.0,  # processing capex_intensity = this x the median conversion cost
}


def _starting_costs(costs, capacities, price):
    """Starting costs of a minimum-detail stage's operating plants: the costliest share_above_price of capacity spread
    evenly, by rank, from just above the price to max_cost_factor x the price; every other plant capped at
    (1 - max_cost_margin) x the price."""
    order = np.argsort(costs)
    before = (np.cumsum(capacities[order]) - capacities[order])/capacities.sum()
    tail = order[before >= 1 - MINIMUM_FILL["share_above_price"]]
    capped = np.minimum(costs, (1 - MINIMUM_FILL["max_cost_margin"])*price)
    capped[tail] = price*np.linspace(1.0, MINIMUM_FILL["max_cost_factor"], len(tail) + 1)[1:]
    return capped


def _plant_count(capacity, reference_count, reference_capacity):
    """Number of plants for a pool: the operating pool's average size, at least one if the pool has any capacity."""
    if capacity <= 0:
        return 0
    return max(1, int(round(reference_count*capacity/reference_capacity)))


def _minimum_mines(name, eta, q0, growth, p0, capex_intensity, n_operating, known, params, rng, capacity_log_sd):
    """New rows of every pool of a mining stage given at minimum detail.

    Operating mines get costs set by the price (P90 at p0 x (1 - p90_margin), P25 cost_curve_steepness times lower)
    and capacities scaled so supply at p0 meets the stage's base quantity, with reserves partly used; the opening,
    developing and incentive pools are sized by the yearly flow of new capacity the stage needs, with costs around
    the break-even cost of a new mine; the resource pool holds resource_years of base production. Pools the known
    plants already fill get nothing more.

    Args:
        name (str): The stage.
        eta (float): The stage's supply elasticity.
        q0 (float): The stage's base quantity.
        growth (float): Its demand growth rate at the start.
        p0 (float): Its price.
        capex_intensity (float): Capex per unit of annual capacity.
        n_operating (int): Number of operating mines, known ones included.
        known (list): Rows of the stage's known plants.
        params (ModelParams): Model parameters (pipeline times, incentive_ratio, grade decline, NPV settings).
        rng (numpy.random.Generator): The fill-in's random generator.
        capacity_log_sd (float): Spread of mine sizes (see generate_cost_curve).

    Returns:
        list: The new plant rows.

    Raises:
        ValueError: If incentive_ratio is too small to hold the development pipeline.
    """
    k = MINIMUM_FILL
    low_life, high_life = k["reserve_life_range"]

    def lives(n):
        return rng.uniform(low_life, high_life, n)

    p90 = p0*(1 - k["p90_margin"])
    n_new = max(n_operating - sum(p["pool"] == "operating" for p in known), 1)
    capacities, costs = generate_cost_curve(n_new, 1.0, rng=rng, capacity_log_sd=capacity_log_sd,
                                            cost_quantiles=((25, p90/k["cost_curve_steepness"]), (90, p90)))
    costs = _starting_costs(np.maximum(costs, MIN_GENERATED_COST_FRACTION*p0), capacities, p0)
    operating_lives = lives(n_new)
    remaining_years = operating_lives*rng.uniform(0.0, 1.0, n_new)
    known_supply = sum(float(plant_quantities(
        p0, np.array([min(p["capacity"], p["reserves"]) if not _missing(p["reserves"]) else p["capacity"]]),
        np.array([p["cost"]]), eta).sum()) for p in known if p["pool"] == "operating")
    unit_supply = float(plant_quantities(p0, capacities*np.minimum(remaining_years, 1.0), costs, eta).sum())
    scale = (q0 - known_supply)/unit_supply
    if scale < 0:
        warnings.warn(f"Known operating mines of {name!r} already supply more than its base quantity; no operating "
                      "mines are added.")
        scale = 0.0
    capacities = capacities*scale
    rows = _plant_rows(name, "mine", "operating", capacities, costs, reserves=remaining_years*capacities) if scale > 0 else []

    K_operating = float(np.sum(capacities)) + _known_capacity(known, "operating")
    exhaustion = float(np.sum(capacities/operating_lives)/np.sum(capacities)) if scale > 0 else 1.0/np.mean(k["reserve_life_range"])
    flow = q0*(params.grade_decline_rate + growth + exhaustion)
    K_developing = flow*params.feasibility_time
    K_incentive = params.incentive_ratio*K_operating - K_developing
    if K_incentive <= 0:
        raise ValueError(
            f"incentive_ratio is too small to hold the development pipeline of {name!r}: it must exceed "
            f"{flow*params.feasibility_time/K_operating:.4g}, but it is {params.incentive_ratio}.")

    def npv_at(cost):
        mine = Mine(capacity=1.0, cost=cost, reserves=float(np.mean(k["reserve_life_range"])), capex=capex_intensity)
        return mine_npv(mine, np.full(params.mine_life, p0), params, default_grade_fn)
    c_star = brentq(npv_at, 1e-6*p0, p0)

    def incentive_curve(capacity):
        n = _plant_count(capacity, n_operating, K_operating)
        if n == 0:
            return [], []
        caps, unit_costs = generate_cost_curve(n, capacity, rng=rng, capacity_log_sd=capacity_log_sd,
                                               cost_quantiles=((25, 1.0), (90, k["cost_curve_steepness"])))
        unit_costs = np.maximum(unit_costs, 1e-3)
        # One year's flow of capacity costs less than c*, so about that much opens each year at the price
        order = np.argsort(unit_costs)
        cum = np.cumsum(caps[order])
        below = int(np.sum(cum <= flow/K_incentive*capacity*(1 + 1e-9)))
        if below == 0:
            reference = unit_costs[order[0]]/1.05
        elif below == len(unit_costs):
            reference = unit_costs[order[-1]]*1.05
        else:
            reference = np.sqrt(unit_costs[order[below - 1]]*unit_costs[order[below]])
        return caps, np.minimum(unit_costs*c_star/reference, k["incentive_cost_spread"]*c_star)

    for pool, target, residence in [("incentive", K_incentive, 0), ("developing", K_developing, params.feasibility_time)]:
        caps, pool_costs = incentive_curve(_residual(known, pool, target, name))
        rows += _plant_rows(name, "mine", pool, caps, pool_costs, reserves=lives(len(caps))*caps,
                            years_in_pool=_years_in_pool(len(caps), residence, rng))
    capacity = _residual(known, "opening", flow*params.construction_time, name)
    n = _plant_count(capacity, n_operating, K_operating)
    if n:
        caps, _ = generate_cost_curve(n, capacity, rng=rng, capacity_log_sd=capacity_log_sd)
        rows += _plant_rows(name, "mine", "opening", caps, c_star*rng.uniform(0.9, 1.0, n),
                            reserves=lives(n)*caps, years_in_pool=_years_in_pool(n, params.construction_time, rng))
    resource_reserves = k["resource_years"]*q0 - sum(p["reserves"] if not _missing(p["reserves"])
                                                     else params.default_reserve_life*p["capacity"]
                                                     for p in known if p["pool"] == "resource")
    if resource_reserves > 0:
        n = max(1, int(round(n_operating*resource_reserves/(q0*np.mean(k["reserve_life_range"])))))
        caps, pool_costs = generate_cost_curve(n, 1.0, rng=rng, capacity_log_sd=capacity_log_sd,
                                               cost_bounds=(c_star, k["resource_cost_max_factor"]*c_star))
        resource_lives = lives(n)
        caps = caps*resource_reserves/np.sum(caps*resource_lives)
        rows += _plant_rows(name, "mine", "resource", caps, pool_costs, reserves=resource_lives*caps)
    return rows


def _minimum_processing(name, eta, intensities, q0, growth, parent_prices, conversion_p50, n_operating, known, params,
                        rng, capacity_log_sd, base_price=None, capex_intensity=None):
    """New rows of every pool of a processing stage given at minimum detail, with its price and capex intensity.

    Operating plants get conversion costs spread around conversion_p50 (P90 processing_cost_steepness times the P25),
    total costs at parent_prices, and capacities scaled so supply at the stage's price meets its base quantity; the
    construction pool holds base growth x operating capacity x plant_construction_time, at the typical cost. The
    price, unless given, is the break-even price of a plant at the median conversion cost over plant_life.

    Args:
        name (str): The stage.
        eta (float): The stage's supply elasticity.
        intensities (dict): {parent: parent material per unit of output} ({} for a root).
        q0 (float): The stage's base quantity.
        growth (float): Its demand growth rate at the start.
        parent_prices (dict): {parent: price}, at which total costs are quoted.
        conversion_p50 (float): Typical conversion cost.
        n_operating (int): Number of operating plants, known ones included.
        known (list): Rows of the stage's known plants.
        params (ModelParams): Model parameters (plant life, construction time, NPV settings).
        rng (numpy.random.Generator): The fill-in's random generator.
        capacity_log_sd (float): Spread of plant sizes (see generate_cost_curve).
        base_price (float, optional): The stage's price, if given.
        capex_intensity (float, optional): Its capex per unit of annual capacity, if given; else
            plant_capex_conversion_ratio x the median conversion cost.

    Returns:
        tuple: (new plant rows, the stage's price, its capex intensity).
    """
    k = MINIMUM_FILL
    n_new = max(n_operating - sum(p["pool"] == "operating" and p.get("kind", "plant") != "waste" for p in known), 1)
    capacities, conversion = generate_cost_curve(n_new, 1.0, rng=rng, capacity_log_sd=capacity_log_sd,
                                                 cost_quantiles=((25, 1.0), (90, k["processing_cost_steepness"])))
    conversion = np.maximum(conversion, 1e-3)
    conversion = conversion*conversion_p50/np.median(conversion)
    frontier = float(np.median(conversion))
    if capex_intensity is None:
        capex_intensity = k["plant_capex_conversion_ratio"]*frontier
    template = SupplyPlant(1.0, frontier, intensities=intensities, capex=capex_intensity)
    input_cost = template.input_cost(parent_prices)
    if base_price is None:
        def npv_at(price):
            paths = {parent: np.full(params.plant_life, p) for parent, p in parent_prices.items()}
            return plant_npv(template, np.full(params.plant_life, price), paths, params)[0]
        base_price = brentq(npv_at, input_cost + frontier, input_cost + 20*frontier + 1e-9)
    conversion = np.maximum(conversion, MIN_GENERATED_COST_FRACTION*base_price)
    totals = _starting_costs(conversion + input_cost, capacities, base_price)
    known_supply = sum(float(plant_quantities(base_price, np.array([p["capacity"]]), np.array([p["cost"]]), eta).sum())
                       for p in known if p["pool"] == "operating" and p.get("kind", "plant") != "waste")
    scale = (q0 - known_supply)/float(plant_quantities(base_price, capacities, totals, eta).sum())
    if scale < 0:
        warnings.warn(f"Known operating plants of {name!r} already supply more than its base quantity; no operating "
                      "plants are added.")
        scale = 0.0
    capacities = capacities*scale
    rows = _plant_rows(name, "plant", "operating", capacities, totals) if scale > 0 else []
    K_operating = float(np.sum(capacities)) + _known_capacity(known, "operating")
    capacity = _residual(known, "construction", growth*K_operating*params.plant_construction_time, name)
    if capacity > 0 and scale > 0:
        n = max(1, int(round(capacity/float(np.median(capacities)))))
        rows += _plant_rows(name, "plant", "construction", np.full(n, capacity/n), np.full(n, frontier + input_cost),
                            years_in_pool=_years_in_pool(n, params.plant_construction_time, rng))
    return rows, float(base_price), float(capex_intensity)


def _fill_minimum(model_input, stages, parents, minimum, plants, params, rng, capacity_log_sd):
    """Plant rows of every stage given at minimum detail (see fill_from_summaries), working down the chain.

    Each stage's base quantity and starting growth are worked out bottom-up: its sectors' first-year draws plus its
    child stages' base quantities times their intensities, and their growth weighted by those flows. The stages'
    worked-out capex_intensity, and base_price where sectors draw from them, are written into ``stages`` in place,
    and their ref_parent_price into their ``parents`` rows.

    Args:
        model_input (ModelInput): The inputs (sectors and their draws).
        stages (dict): {stage name: its row of the stages table}; changed in place.
        parents (dict): {stage name: {parent: its stage_inputs row}} (_parents); rows changed in place.
        minimum (dict): {stage name: its operating stage-summary row without a total capacity}.
        plants (list): Rows of every plant known or already drawn.
        params (ModelParams): Model parameters.
        rng (numpy.random.Generator): The fill-in's random generator.
        capacity_log_sd (float): Spread of plant sizes (see generate_cost_curve).

    Returns:
        list: The new plant rows.

    Raises:
        ValueError: If a minimum-detail mining stage has no base_price, or a parent of a minimum-detail processing
            stage has no price to quote its costs at.
    """
    children = {name: [c for c, ps in parents.items() if name in ps] for name in stages}
    order = _top_down(parents)
    sectors = {r["sector"]: r for r in _rows(model_input.demand_sectors)}
    draws = _rows(model_input.sector_intensities)
    q0, growth = {}, {}
    for name in reversed(order):
        flows = [(float(parents[c][name]["intensity"])*q0[c], growth[c]) for c in children[name]]
        flows += [(float(sectors[d["sector"]]["V0"])*float(d["I0"]), float(sectors[d["sector"]]["cagr"]))
                  for d in draws if d["stage"] == name]
        q0[name] = float(sum(f for f, _ in flows))
        growth[name] = float(sum(f*g for f, g in flows)/q0[name]) if q0[name] > 0 else 0.0

    drawn_from = {d["stage"] for d in draws}
    price = {name: float(r["base_price"]) for name, r in stages.items() if not _missing(r["base_price"])}
    rows = []
    for name in order:
        if name not in minimum:
            continue
        row, n = stages[name], int(minimum[name]["n_plants"])
        known = [p for p in plants if p["stage"] == name]
        if row["type"] == "mining":
            if name not in price:
                raise ValueError(f"Stage summaries: mining stage {name!r} is given at minimum detail, so it needs a "
                                 "base_price (its price in the first year).")
            capex = _value(row["capex_intensity"], MINIMUM_FILL["capex_price_ratio"]*price[name])
            rows += _minimum_mines(name, float(row["eta"]), q0[name], growth[name], price[name], capex, n, known,
                                   params, rng, capacity_log_sd)
            row["capex_intensity"] = capex
            continue
        quoted = {parent: _value(r["ref_parent_price"], price.get(parent)) for parent, r in parents[name].items()}
        unpriced = [parent for parent, p in quoted.items() if p is None]
        if unpriced:
            raise ValueError(f"Stage summaries: processing stage {name!r} is given at minimum detail, so its parents "
                             f"{unpriced} need a base_price or a minimum-detail row of their own.")
        new, price[name], capex = _minimum_processing(
            name, float(row["eta"]), {parent: float(r["intensity"]) for parent, r in parents[name].items()}, q0[name],
            growth[name], quoted, float(minimum[name]["conversion_p50"]), n, known, params, rng, capacity_log_sd,
            base_price=price.get(name), capex_intensity=_value(row["capex_intensity"]))
        rows += new
        row["capex_intensity"] = capex
        for parent, r in parents[name].items():
            r["ref_parent_price"] = quoted[parent]
        if name in drawn_from:
            row["base_price"] = price[name]
    return rows


def fill_from_summaries(model_input, params, seed=None, capacity_log_sd=0.5):
    """Fill pools from their stage_summaries rows, and work out the stages given at minimum detail.

    A row with a total capacity fills its (stage, pool) directly, without steady-state calibration: the plants the
    plants table already has in that pool are kept, and the rest are drawn: total_capacity minus their capacity, in
    n_plants minus their number of plants (at least one), with sizes from generate_cost_curve and costs placed so
    that the drawn plants' P10, P50 and P90 costs (by plant count) come out at the row's values
    (_costs_at_percentiles). Plants in timed pools get spread-out years_in_pool.

    An operating row without a total capacity gives its stage at minimum detail: a plant count, and for a processing
    stage its typical conversion cost (conversion_p50); the mining stage's price is its base_price. Such stages are
    worked out down the chain (_fill_minimum): price, capex intensity, operating plants scaled so supply at the price
    meets the stage's base quantity, and pipeline pools sized by growth (_minimum_mines, _minimum_processing),
    keeping known plants and the pools other rows fill.

    Mines get default reserves (default_reserve_life) when the chain is built.

    Args:
        model_input (ModelInput): The inputs.
        params (ModelParams): Model parameters; the residence times of the timed pools, and the pipeline and NPV
            settings of minimum-detail stages.
        seed (int, optional): Seed of the random generator. Defaults to None.
        capacity_log_sd (float, optional): Spread of plant sizes (see generate_cost_curve). Defaults to 0.5.

    Returns:
        ModelInput: The inputs with the drawn plants added to `plants`, and the stage numbers worked out for
        minimum-detail stages in `stages` and `stage_inputs`.
    """
    rng = np.random.default_rng(seed)
    stages = {row["stage"]: row for row in _rows(model_input.stages)}
    inputs = _rows(model_input.stage_inputs)
    plants = _rows(model_input.plants)
    summaries = _rows(model_input.stage_summaries)
    minimum = {r["stage"]: r for r in summaries if r["pool"] == "operating" and _missing(r["total_capacity"])}
    residence = {"developing": params.feasibility_time, "opening": params.construction_time,
                 "closed": params.closed_cooldown, "construction": params.plant_construction_time,
                 "idle": params.max_idle_years}
    drawn = []
    for row in summaries:
        name, pool = row["stage"], row["pool"]
        if name in minimum and pool == "operating":
            continue
        known = [p for p in plants if p["stage"] == name and p["pool"] == pool]
        capacity = _residual(known, pool, float(row["total_capacity"]), name)
        if capacity <= 0:
            continue
        n = max(int(row["n_plants"]) - len(known), 1)
        caps, raw = generate_cost_curve(n, capacity, rng=rng, capacity_log_sd=capacity_log_sd)
        costs = _costs_at_percentiles(raw, (row["cost_p10"], row["cost_p50"], row["cost_p90"]))
        kind = "mine" if stages[name]["type"] == "mining" else "plant"
        drawn += _plant_rows(name, kind, pool, caps, costs,
                             years_in_pool=_years_in_pool(n, residence.get(pool, 0), rng))
    if minimum:
        drawn += _fill_minimum(model_input, stages, _parents(stages, inputs), minimum, plants + drawn, params, rng,
                               capacity_log_sd)
    return ModelInput(**{**{f.name: getattr(model_input, f.name) for f in fields(ModelInput)},
                         "plants": _table(plants + drawn, "plants"),
                         "stages": _table(list(stages.values()), "stages"),
                         "stage_inputs": _table(inputs, "stage_inputs")})


def _cell(sheet, i, column, rows=None):
    """Location of a table entry as it appears in a workbook (row 1 holds the headers). Plant rows are
    counted within their stage's sheet, so `rows` (the plants table's rows) is needed for them."""
    if sheet == "plants":
        stage = rows[i]["stage"]
        return f"{PLANTS_PREFIX}{stage}, row {sum(r['stage'] == stage for r in rows[:i]) + 2}, column {column!r}"
    return f"{TITLES[sheet][0]}, row {i + 2}, column {column!r}"


def _unit(text):
    return " ".join(str(text).split())


def validate_inputs(model_input):
    """Check that ModelInput tables describe a chain that can be built.

    Checks: the stages and their stage inputs form one chain with a single root and no loop of parents, a
    mining stage, if any, at the root, each parent listed once per stage with an intensity of 0 or more, and
    every stage has a positive eta; plants and stage summaries name real stages, pools and kinds, with positive costs (a stage
    summary given at minimum detail needs only a plant count, and a typical conversion cost for processing),
    non-negative capacities (positive except for waste streams), positive mine grades, and non-negative
    capex and reserves; every sector's material_cost_share is above 0 and at most 1; every leaf has a
    sector drawing from it, every stage with sectors has a base_price, every sector draws from at least
    one stage, and sectors,
    stages, recycling targets and technologies referred to exist; every mining stage has operating mines
    and a capex_intensity (unless every mine gives its own capex); every processing stage has a
    capex_intensity; parameters are ModelParams fields, with whole numbers for the integer ones; and
    intensity units, where given, read '<parent quantity_unit>/<stage quantity_unit>' (stage inputs) and
    '<stage quantity_unit>/<volume_unit>' (sectors), compared after normalising whitespace.

    Args:
        model_input (ModelInput): The inputs.

    Raises:
        ValueError: At the first failed check, naming the sheet, row and column.
    """
    stages = _rows(model_input.stages)
    plants = _rows(model_input.plants)
    sectors = _rows(model_input.demand_sectors)
    draws = _rows(model_input.sector_intensities)
    techs = {row["technology"] for row in _rows(model_input.recycling_technologies)}
    names = {}
    for i, row in enumerate(stages):
        if _missing(row["stage"]) or row["stage"] in names:
            raise ValueError(f"{_cell('stages', i, 'stage')}: stage names must be given and unique.")
        names[row["stage"]] = row
        if row["type"] not in PIPELINES:
            raise ValueError(f"{_cell('stages', i, 'type')}: {row['type']!r} is not 'mining' or 'processing'.")
        if _missing(row["eta"]) or row["eta"] <= 0:
            raise ValueError(f"{_cell('stages', i, 'eta')}: must be given and positive.")
    inputs = _rows(model_input.stage_inputs)
    listed = set()
    for i, row in enumerate(inputs):
        for column in ("stage", "parent"):
            if row[column] not in names:
                raise ValueError(f"{_cell('stage_inputs', i, column)}: {row[column]!r} is not a stage.")
        if (row["stage"], row["parent"]) in listed:
            raise ValueError(f"{_cell('stage_inputs', i, 'parent')}: {row['stage']!r} already lists {row['parent']!r}.")
        listed.add((row["stage"], row["parent"]))
        if names[row["stage"]]["type"] == "mining":
            raise ValueError(f"{_cell('stage_inputs', i, 'stage')}: mining stage {row['stage']!r} must be the root.")
        if _missing(row["intensity"]) or row["intensity"] < 0:
            raise ValueError(f"{_cell('stage_inputs', i, 'intensity')}: must be given and not negative.")
        if not _missing(row["intensity_unit"]):
            expected = f"{names[row['parent']]['quantity_unit']}/{names[row['stage']]['quantity_unit']}"
            if _unit(row["intensity_unit"]) != _unit(expected):
                raise ValueError(f"{_cell('stage_inputs', i, 'intensity_unit')}: {row['intensity_unit']!r} should read {expected!r}.")
    parents = _parents(names, inputs)
    roots = [name for name, ps in parents.items() if not ps]
    if len(roots) != 1:
        raise ValueError(f"Stages: the chain needs exactly one root stage (no row in Stage inputs); found {roots}.")
    looped = [name for name in names if name not in _top_down(parents)]
    if looped:
        raise ValueError(f"Stage inputs: the parents of {looped} form a loop.")

    for sheet, rows in (("plants", plants), ("stage_summaries", _rows(model_input.stage_summaries))):
        for i, row in enumerate(rows):
            if row["stage"] not in names:
                where = f"{PLANTS_PREFIX}{row['stage']}" if sheet == "plants" else _cell(sheet, i, "stage")
                raise ValueError(f"{where}: {row['stage']!r} is not a stage.")
            if row["pool"] not in PIPELINES[names[row["stage"]]["type"]]:
                raise ValueError(f"{_cell(sheet, i, 'pool', rows)}: {row['pool']!r} is not a pool of a "
                                 f"{names[row['stage']]['type']} stage.")
            if sheet == "stage_summaries" and row["pool"] == "operating" and _missing(row["total_capacity"]):
                # A stage given at minimum detail: a plant count, and a typical conversion cost for processing
                if _missing(row["n_plants"]) or row["n_plants"] < 1:
                    raise ValueError(f"{_cell(sheet, i, 'n_plants')}: must be given and at least 1.")
                if names[row["stage"]]["type"] == "processing" and (_missing(row["conversion_p50"]) or row["conversion_p50"] <= 0):
                    raise ValueError(f"{_cell(sheet, i, 'conversion_p50')}: a processing stage given without a total "
                                     "capacity needs a positive typical conversion cost.")
                continue
            # The supply curve divides by costs, so they must be positive
            for column in ("cost", "cost_p10", "cost_p50", "cost_p90"):
                if column in row and (_missing(row[column]) or row[column] <= 0):
                    raise ValueError(f"{_cell(sheet, i, column, rows)}: must be given and positive.")
            for column in ("capacity", "total_capacity"):
                if column in row and (_missing(row[column]) or row[column] < 0):
                    raise ValueError(f"{_cell(sheet, i, column, rows)}: must be given and not negative.")
            if sheet == "plants":
                allowed = ("mine",) if names[row["stage"]]["type"] == "mining" else ("plant", "waste")
                if row["kind"] not in allowed:
                    raise ValueError(f"{_cell(sheet, i, 'kind', rows)}: {row['kind']!r} should be one of {allowed}.")
                if row["kind"] != "waste" and row["capacity"] == 0:
                    raise ValueError(f"{_cell(sheet, i, 'capacity', rows)}: must be positive; only waste streams "
                                     "can start empty.")
                if row["kind"] == "mine":
                    if _missing(row["grade"]) or row["grade"] <= 0:
                        raise ValueError(f"{_cell(sheet, i, 'grade', rows)}: must be positive.")
                for column in ("capex", "reserves"):
                    if column in row and not _missing(row[column]) and row[column] < 0:
                        raise ValueError(f"{_cell(sheet, i, column, rows)}: must not be negative.")

    sector_rows = {}
    for i, row in enumerate(sectors):
        sector_rows[row["sector"]] = row
        if not _missing(row["technology"]) and row["technology"] not in techs:
            raise ValueError(f"{_cell('demand_sectors', i, 'technology')}: {row['technology']!r} is not in Recycling technologies.")
        if _missing(row["material_cost_share"]) or not 0 < row["material_cost_share"] <= 1:
            raise ValueError(f"{_cell('demand_sectors', i, 'material_cost_share')}: must be above 0 and at most 1.")
    for i, row in enumerate(draws):
        if row["sector"] not in sector_rows:
            raise ValueError(f"{_cell('sector_intensities', i, 'sector')}: {row['sector']!r} is not in Demand sectors.")
        if row["stage"] not in names:
            raise ValueError(f"{_cell('sector_intensities', i, 'stage')}: {row['stage']!r} is not a stage.")
        if not _missing(row["recycling_target"]) and row["recycling_target"] not in names:
            raise ValueError(f"{_cell('sector_intensities', i, 'recycling_target')}: {row['recycling_target']!r} is not a stage.")
        if not _missing(row["intensity_unit"]):
            expected = f"{names[row['stage']]['quantity_unit']}/{sector_rows[row['sector']]['volume_unit']}"
            if _unit(row["intensity_unit"]) != _unit(expected):
                raise ValueError(f"{_cell('sector_intensities', i, 'intensity_unit')}: {row['intensity_unit']!r} should read {expected!r}.")
    for i, row in enumerate(sectors):
        if not any(d["sector"] == row["sector"] for d in draws):
            raise ValueError(f"{_cell('demand_sectors', i, 'sector')}: {row['sector']!r} draws from no stage (Sector intensities).")

    drawn = {d["stage"] for d in draws}
    for i, row in enumerate(stages):
        name = row["stage"]
        if name not in drawn and not any(name in ps for ps in parents.values()):
            raise ValueError(f"{_cell('stages', i, 'stage')}: leaf stage {name!r} has no sector drawing from it.")
    for i, row in enumerate(stages):
        name = row["stage"]
        if name in drawn and _missing(row["base_price"]):
            raise ValueError(f"{_cell('stages', i, 'base_price')}: sectors draw from {name!r}, so it needs a base_price.")
        own = [p for p in plants if p["stage"] == name]
        if row["type"] == "mining":
            if not any(p["pool"] == "operating" for p in own):
                raise ValueError(f"{_cell('stages', i, 'stage')}: mining stage {name!r} has no operating mines "
                                 "(plant sheet or Stage summaries).")
            if _missing(row["capex_intensity"]) and any(_missing(p["capex"]) for p in own):
                raise ValueError(f"{_cell('stages', i, 'capex_intensity')}: needed, since not every mine of {name!r} gives a capex.")
        elif _missing(row["capex_intensity"]):
            raise ValueError(f"{_cell('stages', i, 'capex_intensity')}: processing stage {name!r} needs one.")

    kinds = {f.name: f.type for f in fields(ModelParams)}
    for i, row in enumerate(_rows(model_input.parameters)):
        if row["name"] not in kinds:
            raise ValueError(f"{_cell('parameters', i, 'name')}: {row['name']!r} is not a ModelParams field.")
        if kinds[row["name"]] is int and not _missing(row["value"]) and float(row["value"]) != int(float(row["value"])):
            raise ValueError(f"{_cell('parameters', i, 'value')}: {row['name']} must be a whole number, got {row['value']!r}.")


def _cast(value, kind):
    """A parameters-table value as the ModelParams field's type."""
    if kind is bool:
        return value.strip().lower() in ("true", "1", "yes") if isinstance(value, str) else bool(value)
    if kind is int:
        return int(float(value))
    return kind(value)


def params_from_inputs(model_input):
    """ModelParams from the parameters table; parameters it leaves out keep their defaults.

    Args:
        model_input (ModelInput): The inputs.

    Returns:
        ModelParams: The parameters.
    """
    kinds = {f.name: f.type for f in fields(ModelParams)}
    return ModelParams(**{row["name"]: _cast(row["value"], kinds[row["name"]])
                          for row in _rows(model_input.parameters) if not _missing(row["value"])})


def chain_from_inputs(model_input, params=None, **changes):
    """Build a SupplyChain from ModelInput tables or an input workbook, after validate_inputs.

    Mining stages get a SupplyCurve of their operating mines; processing stages a SupplyCurve2D of
    their operating plants quoted at the ref_parent_price of each parent (a SupplyCurve for a root).
    Plants in other pools keep their total cost at those prices, converted to conversion cost. Each
    sector draws from the stages in its sector_intensities rows; each stage's CompositeDemand lists its
    child stages and the sectors drawing from it. A stage with several parents is built once and listed
    by each of them.

    Args:
        model_input (ModelInput, str or Path): The tables, or an input workbook, read with load_inputs.
        params (ModelParams, optional): Model parameters. Defaults to the parameters table.
        **changes: ModelParams fields to change from `params`, e.g. recycling=True.

    Returns:
        SupplyChain: The chain, ready to run.
    """
    if not isinstance(model_input, ModelInput):
        model_input = load_inputs(model_input)
    validate_inputs(model_input)
    params = replace(params if params is not None else params_from_inputs(model_input), **changes)
    stages = {row["stage"]: row for row in _rows(model_input.stages)}
    plants = _rows(model_input.plants)
    draws = _rows(model_input.sector_intensities)
    parents = _parents(stages, _rows(model_input.stage_inputs))
    children = {name: [c for c, ps in parents.items() if name in ps] for name in stages}

    rates = {}
    for row in _rows(model_input.recycling_technologies):
        rates.setdefault(row["technology"], {})[row["stage"]] = float(row["recovery_rate"])
    technologies = {name: RecyclingTechnology(name, r) for name, r in rates.items()}

    sectors = []
    for row in _rows(model_input.demand_sectors):
        own = [d for d in draws if d["sector"] == row["sector"]]
        targets = {d["stage"]: d["recycling_target"] for d in own if not _missing(d["recycling_target"])}
        sectors.append(Sector(
            row["sector"], float(row["elasticity"]), float(row["V0"]), float(row["cagr"]),
            {d["stage"]: float(d["I0"]) for d in own}, phi=float(row["phi"]), chi=float(row["chi"]),
            material_cost_share=float(row["material_cost_share"]), lifetime=_value(row["lifetime"]), lifetime_sd=_value(row["lifetime_sd"]),
            collection_rate=float(row["collection_rate"]), disassembly_rate=float(row["disassembly_rate"]),
            technology=technologies.get(row["technology"]) if not _missing(row["technology"]) else None,
            recycling_targets=targets or None, history_growth=_value(row["history_growth"])))

    built = {}

    def build(name):
        if name in built:
            return built[name]
        row = stages[name]
        drawing = [sector for sector in sectors if name in sector.I0]
        demand = CompositeDemand([build(child) for child in children[name]] + drawing,
                                 base_price=_value(row["base_price"]))

        pools = {}
        mining = row["type"] == "mining"
        intensities = {parent: float(r["intensity"]) for parent, r in parents[name].items()}
        refs = {parent: float(_value(r["ref_parent_price"], 0.0)) for parent, r in parents[name].items()}
        input_cost = sum(intensities[parent]*refs[parent] for parent in intensities)
        for p in (p for p in plants if p["stage"] == name):
            if mining:
                plant = Mine(capacity=p["capacity"], cost=p["cost"], grade=p["grade"],
                             reserves=_value(p["reserves"]), capex=_value(p["capex"]),
                             years_in_pool=int(p["years_in_pool"]), synthetic=bool(p["synthetic"]),
                             name=_value(p["plant_name"]))
            elif p["kind"] == "waste":
                plant = WasteStream(capacity=p["capacity"], cost=p["cost"], capacity_ratio=p["capacity_ratio"],
                                    source=_value(p["source"]), mode=_value(p["mode"], "flow"),
                                    name=_value(p["plant_name"]))
            elif p["pool"] == "operating":
                plant = SupplyPlant(p["capacity"], p["cost"], capex=_value(p["capex"]),
                                    years_in_pool=int(p["years_in_pool"]), synthetic=bool(p["synthetic"]),
                                    name=_value(p["plant_name"]))
            else:
                plant = SupplyPlant(p["capacity"], p["cost"] - input_cost, intensities=dict(intensities),
                                    capex=_value(p["capex"]), years_in_pool=int(p["years_in_pool"]),
                                    synthetic=bool(p["synthetic"]), name=_value(p["plant_name"]))
            pools.setdefault(p["pool"], []).append(plant)

        operating = pools.pop("operating", [])
        eta = float(row["eta"])
        if mining:
            built[name] = MiningStage(SupplyCurve(operating, eta=eta), demand, name=name,
                                      capex_intensity=_value(row["capex_intensity"]), pools=pools)
        else:
            supply = (SupplyCurve2D(operating, intensities, refs, eta=eta) if intensities
                      else SupplyCurve(operating, eta=eta))
            built[name] = ProcessingStage(supply, demand, name=name, capex_intensity=float(row["capex_intensity"]),
                                          pools=pools)
        return built[name]

    root = next(name for name, ps in parents.items() if not ps)
    return SupplyChain([build(root)], params=params)


# ---------------------------------------------------------------------------
# Excel input and output. pandas and openpyxl are imported here only, so the model runs without them.
# ---------------------------------------------------------------------------

def _overview():
    """The first sheet: one row per sheet, saying what it holds."""
    import pandas as pd
    rows = [{"sheet": "Sheets", "contents": "This list."},
            {"sheet": "Definitions", "contents": "Every column of every sheet: its default (used when a cell is blank) "
                                                 "and its meaning and units."}]
    rows += [{"sheet": title, "contents": contents} for title, contents in TITLES.values()]
    return pd.DataFrame(rows)


def _definitions():
    """The second sheet: one row per column of every input sheet, with its default and meaning."""
    import pandas as pd
    rows = []
    for table, columns in SHEETS.items():
        if table == "plants":
            sheets = [(f"{PLANTS_PREFIX}<{kind} stage>", PLANT_SHEET_COLUMNS[kind]) for kind in PLANT_SHEET_COLUMNS]
        else:
            sheets = [(TITLES[table][0], list(columns))]
        for title, names in sheets:
            rows += [{"sheet": title, "column": name, "default": "" if _missing(columns[name][0]) else columns[name][0],
                      "description": columns[name][1]} for name in names]
    return pd.DataFrame(rows)


def _plant_sheet_name(stage):
    """The sheet name of a stage's plants, checked against Excel's rules for sheet names."""
    name = f"{PLANTS_PREFIX}{stage}"
    if len(name) > 31 or any(c in name for c in r":\/?*[]"):
        raise ValueError(f"Stage name {stage!r} can't make a sheet name {name!r}: Excel sheet names have at most "
                         "31 characters and none of : \\ / ? * [ ].")
    return name


def _write_tables(path, tables):
    """Write input tables: the Sheets and Definitions sheets, Stages, Stage inputs, one plant sheet per stage
    (or two placeholders when there are no stages), then the other tables."""
    import pandas as pd

    def frame(table, columns):
        return pd.DataFrame({column: table[column] for column in columns})

    stage_types = dict(zip(tables["stages"]["stage"], tables["stages"]["type"]))
    plants = tables["plants"]
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        _overview().to_excel(writer, sheet_name="Sheets", index=False)
        _definitions().to_excel(writer, sheet_name="Definitions", index=False)
        for table in ("stages", "stage_inputs"):
            frame(tables[table], SHEETS[table]).to_excel(writer, sheet_name=TITLES[table][0], index=False)
        sheets = ([(_plant_sheet_name(stage), kind, stage) for stage, kind in stage_types.items()] if stage_types else
                  [(f"{PLANTS_PREFIX}<{kind} stage>", kind, None) for kind in PLANT_SHEET_COLUMNS])
        for name, kind, stage in sheets:
            rows = plants["stage"] == stage
            frame({column: plants[column][rows] for column in plants}, PLANT_SHEET_COLUMNS[kind]).to_excel(
                writer, sheet_name=name, index=False)
        for table in ("stage_summaries", "demand_sectors", "sector_intensities", "recycling_technologies", "parameters"):
            frame(tables[table], SHEETS[table]).to_excel(writer, sheet_name=TITLES[table][0], index=False)


def write_template(path):
    """Write an empty input workbook: the Sheets and Definitions sheets, every input sheet with its
    column headers (two placeholder plant sheets, for a mining and a processing stage), and the
    Parameters sheet with every ModelParams field at its default.

    Args:
        path (str or Path): The .xlsx file to write.
    """
    tables = {sheet: _empty(sheet) for sheet in SHEETS}
    tables["parameters"] = _table(_parameter_rows(ModelParams()), "parameters")
    _write_tables(path, tables)


def write_inputs(model_input, path):
    """Write ModelInput tables to an input workbook: one sheet per table, with the plants split into one
    sheet per stage, after the Sheets and Definitions sheets.

    Args:
        model_input (ModelInput): The inputs.
        path (str or Path): The .xlsx file to write.
    """
    _write_tables(path, {sheet: getattr(model_input, sheet) for sheet in SHEETS})


def _rows_from_frame(frame, title, sheet, columns):
    """The rows of a sheet read by pandas: blank cells take the column's default, and each column takes
    the type of its default (text, number, whole number or true/false)."""
    unknown = [c for c in frame.columns if c not in columns]
    if unknown:
        raise ValueError(f"{title}: unknown column(s) {unknown}; the sheet's columns are {list(columns)}.")
    rows = []
    for record in frame.to_dict("records"):
        row = {}
        for column in columns:
            default = SHEETS[sheet][column][0]
            value = record.get(column, default)
            if _missing(value):
                value = default
            elif isinstance(default, bool):
                value = value.strip().lower() in ("true", "1", "yes") if isinstance(value, str) else bool(value)
            elif isinstance(default, str):
                value = str(value).strip()
            elif isinstance(default, int):
                value = int(value)
            else:
                value = float(value)
            row[column] = value
        rows.append(row)
    return rows


def load_inputs(path, params=None, seed=None):
    """Read an input workbook into ModelInput tables, fill the pools that Stage summaries describes
    (fill_from_summaries), and validate the result (validate_inputs).

    Missing sheets are empty, and empty plant sheets are ignored; a sheet with an unknown name or an
    unknown column raises. Each "Plants - <stage>" sheet becomes that stage's rows of the plants table
    (kind "mine" on a mining stage, "plant" where a processing stage's kind is blank).

    Args:
        path (str or Path): The .xlsx file.
        params (ModelParams, optional): Parameters for the stage-summary fill. Defaults to the workbook's
            Parameters sheet.
        seed (int, optional): Seed of the stage-summary fill. Defaults to None.

    Returns:
        ModelInput: The inputs.
    """
    import pandas as pd
    frames = pd.read_excel(path, sheet_name=None)
    by_title = {title: table for table, (title, _) in TITLES.items() if table != "plants"}
    unknown = [name for name in frames if name not in by_title and name not in ("Sheets", "Definitions")
               and not name.startswith(PLANTS_PREFIX)]
    if unknown:
        raise ValueError(f"Unknown sheet(s) {unknown}; the input sheets are {list(by_title)} and "
                         f"'{PLANTS_PREFIX}<stage>' sheets.")

    tables = {table: _table(_rows_from_frame(frames[title], title, table, SHEETS[table]) if title in frames else [], table)
              for title, table in by_title.items()}
    stage_types = dict(zip(tables["stages"]["stage"], tables["stages"]["type"]))
    plants = []
    for name, frame in frames.items():
        if not name.startswith(PLANTS_PREFIX) or frame.dropna(how="all").empty:
            continue
        stage = name[len(PLANTS_PREFIX):]
        if stage not in stage_types:
            raise ValueError(f"{name}: {stage!r} is not a stage in Stages.")
        kind = stage_types[stage] if stage_types[stage] in PLANT_SHEET_COLUMNS else "processing"
        for row in _rows_from_frame(frame.dropna(how="all"), name, "plants", PLANT_SHEET_COLUMNS[kind]):
            row["stage"] = stage
            row["kind"] = "mine" if kind == "mining" else (row["kind"] or "plant")
            plants.append(row)
    model_input = ModelInput(plants=_table(plants, "plants"), **tables)
    params = params if params is not None else params_from_inputs(model_input)
    model_input = fill_from_summaries(model_input, params, seed=seed)
    validate_inputs(model_input)
    return model_input


def write_results(chain, path):
    """Write a run's results to a workbook: sheets Prices (prices_df), Plants (records_df), Demand
    (demand_df, with end of life and the backcast years) and Parameters (the run's parameters).

    Args:
        chain (SupplyChain): A chain that has been run.
        path (str or Path): The .xlsx file to write.
    """
    import pandas as pd
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        chain.prices_df().to_excel(writer, sheet_name="Prices")
        chain.records_df().to_excel(writer, sheet_name="Plants", index=False)
        chain.demand_df().to_excel(writer, sheet_name="Demand", index=False)
        pd.DataFrame(_parameter_rows(chain.params)).to_excel(writer, sheet_name="Parameters", index=False)
