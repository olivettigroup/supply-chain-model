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
    CoProductPlant, Mine, MiningStage, ProcessingStage, SupplyPlant, WasteStream, default_grade_fn, mine_npv, plant_npv,
)
from .utils import (
    MIN_PRICE_FACTOR, CoProductCurve, CompositeDemand, RecyclingTechnology, Sector, SupplyCurve, SupplyCurve2D,
    coproduct_quantities, generate_cost_curve, plant_quantities,
)

NAN = np.nan

# Every input table: {column: (value of a missing entry, meaning and units)}. Prices and costs are in
# real 2024 currency per quantity unit of their stage. In a workbook each table is one sheet (TITLES),
# except plants, which get one sheet per stage (PLANT_SHEET_COLUMNS).
SHEETS = {
    "stages": {
        "stage": ("", "Stage name, unique."),
        "type": ("", "'mining' or 'processing'. A mining stage must be a root (it buys from no stage)."),
        "eta": (NAN, "Supply elasticity of each plant once the price is above its cost."),
        "quantity_unit": ("", "Unit of the stage's quantities (e.g. t)."),
        "price_unit": ("", "Unit of the stage's prices (e.g. $/t)."),
        "capex_intensity": (NAN, "Capex of new capacity per unit of annual capacity. Required for processing stages, and for mining stages unless every mine gives its own capex."),
        "base_price": (NAN, "The stage's price at which the V0 of the sectors drawing from it apply. Required when sectors draw from the stage."),
    },
    "stage_inputs": {
        "stage": ("", "Processing stage that buys the input."),
        "parent": ("", "Market it buys the input from: a stage, or an output of a co-product stage (Stage outputs)."),
        "intensity": (NAN, "Parent material per unit of the stage's output (per unit of feed for a co-product stage)."),
        "intensity_unit": ("", "Unit of intensity, '<parent quantity_unit>/<stage quantity_unit>'. Optional; checked when given."),
        "ref_parent_price": (NAN, "Parent price at which the stage's plant costs in `plants` are quoted. Blank: the "
                                  "parent's base_price (or the price the fill-in works out for it); 0 when it has none, "
                                  "so the costs leave this input out."),
        "price_response": (0.0, "How the input's intensity follows its price, within each year's solve: "
                                "intensity = the given intensity x (price / ref_parent_price)**this, for every "
                                "plant of the stage. Negative: less of a dearer input. 0: a fixed recipe."),
        "route": ("", "For a stage whose plants buy different inputs (e.g. light or heavy feed): the route this input "
                      "belongs to. Each plant follows one route and buys only that route's inputs. Blank on every row "
                      "of a stage without routes."),
    },
    "stage_outputs": {
        "stage": ("", "Co-product processing stage: one feed, several outputs, each sold on its own market."),
        "output": ("", "Output, and the name of its market, unique among stages and outputs."),
        "yield": (NAN, "Output per unit of feed, for plants that don't give their own (Plant outputs)."),
        "extraction_cost": (NAN, "Extra cost per unit of the output, for plants that don't give their own. Positive, so an "
                                 "over-supplied output can stop being extracted. Blank: extraction_cost_fraction x "
                                 "base_price (a placeholder)."),
        "quantity_unit": ("", "Unit of the output's quantities (e.g. t)."),
        "price_unit": ("", "Unit of the output's prices (e.g. $/t)."),
        "base_price": (NAN, "The output's price at which the V0 of the sectors drawing from it apply, and the price a "
                            "co-product stage at minimum detail is calibrated at."),
    },
    "plants": {
        "stage": ("", "Stage the plant belongs to."),
        "plant_name": ("", "Optional label."),
        "kind": ("", "'mine' (mining stages), 'plant' or 'waste' (processing stages)."),
        "pool": ("", "Mining: resource, developing, incentive, opening, operating, closed or exhausted. Processing: proposed (known project, no investment decision yet), construction, operating, idle or closed. Waste streams only operating."),
        "capacity": (NAN, "Annual capacity, in the stage's quantity unit."),
        "cost": (NAN, "Total cost per unit; for a processing plant, at the stage's ref_parent_price of each parent."),
        "grade": (1.0, "Ore grade (mines)."),
        "capex": (NAN, "Total capex in currency. Blank: capex_intensity x capacity."),
        "reserves": (NAN, "Remaining reserves in quantity units (mines). Blank: default_reserve_life x capacity."),
        "years_in_pool": (0, "Full years already spent in the current pool."),
        "synthetic": (False, "True for plants made by the generator or the stage-summary fill."),
        "route": ("", "Processing plants of a stage with routes (Stage inputs): the route the plant follows. Blank: "
                      "the stage's first route."),
        "capacity_ratio": (NAN, "Waste streams: share of the source stage's production that becomes scrap."),
        "source": ("", "Waste streams: stage whose production feeds the stream (blank: its own stage)."),
        "mode": ("", "Waste streams: 'flow' or 'stock' (blank: flow)."),
    },
    "plant_outputs": {
        "stage": ("", "Co-product stage of the plant."),
        "plant_name": ("", "The plant (its plant_name in its plant sheet)."),
        "output": ("", "One of the stage's outputs."),
        "capacity": (NAN, "The plant's own capacity for that output. Blank: yield x feed capacity."),
        "extraction_cost": (NAN, "Extra cost per unit of that output. Blank: the stage's."),
        "yield": (NAN, "The plant's output per unit of feed. Blank: its route's (Route outputs), else the stage's; 0: "
                       "the plant can't make it."),
    },
    "route_outputs": {
        "stage": ("", "Co-product stage with routes (Stage inputs)."),
        "route": ("", "One of its routes."),
        "output": ("", "One of the stage's outputs."),
        "yield": (NAN, "Output per unit of feed on that route, for its plants that don't give their own. Blank (on one "
                       "route of a stage at most): worked out by the fill-in from demand and the feed the route's parent "
                       "supplies."),
        "yield_low": (NAN, "Lowest yield the data supports, to check a worked-out yield against. Optional."),
        "yield_high": (NAN, "Highest yield the data supports, to check a worked-out yield against. Optional."),
        "recovery": (NAN, "Instead of a yield, for one output of a route whose other yields are worked out: the share of "
                          "the feed the route recovers in all. The output's yield is this minus the route's other "
                          "yields (e.g. a by-product that is the rest of the feed)."),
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
        "V0": (NAN, "Driver in the first year. Blank, for a sector buying one output of a stage with several outputs: "
                    "what that output's market makes at base prices, less its other demand (fill-in)."),
        "cagr": (0.0, "Driver growth rate at the start of the run."),
        "phi": (1.0, "Factor by which volume growth is scaled by end_year (1: constant growth)."),
        "chi": (1.0, "Factor by which every intensity of the sector has changed by end_year (1: constant)."),
        "elasticity": (NAN, "Price elasticity of the volume to the sector's input price."),
        "eta": (0.1, "Supply elasticity of the sector's factory above its cost: the sector's products come from one "
                     "factory with capacity at its trend volume, supplied like a plant."),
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
        "stage": ("", "Market the sector draws material from: a stage, or an output of a co-product stage."),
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
    "fill_log": {
        "sheet": ("", "Input table of the cell the fill-in wrote (plants, stages, stage_inputs, ...)."),
        "stage": ("", "Stage of the row, where it has one."),
        "item": ("", "The row within its stage: plant name, parent, pool, sector or route."),
        "column": ("", "The column written."),
        "value": (NAN, "The value written."),
        "status": ("", "default (a fixed default for a blank cell), drawn (a seeded draw from the stage's plants), "
                       "derived (worked out from other inputs) or excluded (a listed plant left out of the run)."),
        "rule": ("", "The rule that wrote it."),
    },
}

# Workbook sheet of each table, and what it holds (the first sheet, "Sheets", lists these)
TITLES = {
    "stages": ("Stages", "One row per stage of the chain: its type and its stage-level inputs."),
    "stage_inputs": ("Stage inputs", "One row per stage and parent it buys from: the parent material per unit of "
                                     "output, and the parent price the stage's plant costs are quoted at."),
    "stage_outputs": ("Stage outputs", "One row per output of a co-product stage: its yield per unit of feed, units and "
                                       "base price. Stages without rows here have one output, named after them."),
    "plants": ("Plants - <stage>", "One sheet per stage, one row per plant (mine, processing plant or waste stream) "
                                   "in any pool. Rename the sheet after the stage; empty plant sheets are ignored."),
    "plant_outputs": ("Plant outputs", "Per-output facts of co-product plants: own output capacity, extraction cost "
                                       "and yield. Optional."),
    "route_outputs": ("Route outputs", "Yields of each route of a co-product stage with routes, where they differ from "
                                       "the stage's. Optional."),
    "stage_summaries": ("Stage summaries", "Totals and cost percentiles of a stage's pool (or, for a stage given at "
                                           "minimum detail, a plant count and typical conversion cost), used to fill "
                                           "in the plants the plant sheets lack."),
    "demand_sectors": ("Demand sectors", "One row per demand sector (e.g. EVs): its volume, growth, elasticity and end of life."),
    "sector_intensities": ("Sector intensities", "How much each sector draws from each stage per volume unit, and "
                                                 "where its recycled material goes."),
    "recycling_technologies": ("Recycling technologies", "Recovery rate of each recycling technology for each element."),
    "parameters": ("Parameters", "Model parameters (ModelParams); left-out parameters keep their defaults."),
    "fill_log": ("Fill log", "Every input cell the fill-in wrote because the inputs left it blank: the value, how "
                             "(default, drawn or derived) and by which rule. Written by load_inputs, not an input."),
}
PLANTS_PREFIX = "Plants - "

# Plant columns on a stage's sheet (the stage is the sheet's name; mining stages hold mines only)
PLANT_SHEET_COLUMNS = {
    "mining": ["plant_name", "pool", "capacity", "cost", "grade", "capex", "reserves", "years_in_pool",
               "synthetic"],
    "processing": ["plant_name", "kind", "pool", "capacity", "cost", "capex", "years_in_pool", "synthetic",
                   "capacity_ratio", "source", "mode", "route"],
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
        stage_inputs (dict): One row per stage and parent it buys from (none for a root, so a
            one-stage chain can leave it out).
        stage_outputs (dict): One row per output of a co-product stage.
        plant_outputs (dict): One row per co-product plant and output it gives per-output facts for.
        route_outputs (dict): One row per route and output of a co-product stage with routes, where its yield
            differs from the stage's.
        recycling_technologies (dict): One row per technology and element it recovers.
        fill_log (dict): One row per input cell the fill-in wrote (load_inputs, fill_from_summaries).
        stage_summaries (dict): One row per (stage, pool) to fill from totals and cost percentiles, or per stage
            given at minimum detail.
        parameters (dict): ModelParams values that differ from the defaults.
    """
    stages: dict
    plants: dict
    demand_sectors: dict
    sector_intensities: dict
    stage_inputs: dict = field(default_factory=lambda: _empty("stage_inputs"))
    stage_outputs: dict = field(default_factory=lambda: _empty("stage_outputs"))
    plant_outputs: dict = field(default_factory=lambda: _empty("plant_outputs"))
    route_outputs: dict = field(default_factory=lambda: _empty("route_outputs"))
    recycling_technologies: dict = field(default_factory=lambda: _empty("recycling_technologies"))
    stage_summaries: dict = field(default_factory=lambda: _empty("stage_summaries"))
    parameters: dict = field(default_factory=lambda: _empty("parameters"))
    fill_log: dict = field(default_factory=lambda: _empty("fill_log"))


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


def _routes(stage, inputs, route_outputs, yields=None):
    """The routes of one stage: {route: {"intensities": {parent: intensity}, "yields": {output: yield}}}, in the
    order its Stage inputs rows first name them, or {None: ...} with every parent for a stage without routes. A
    route's yields are the stage's, replaced by its Route outputs rows.

    Args:
        stage (str): The stage.
        inputs (list): Rows of the stage_inputs table.
        route_outputs (list): Rows of the route_outputs table.
        yields (dict, optional): {output: the stage's yield}, for a co-product stage. Defaults to None.

    Returns:
        dict: The routes.
    """
    rows = [r for r in inputs if r["stage"] == stage]
    names = [None] if all(_missing(r["route"]) for r in rows) else list(dict.fromkeys(r["route"] for r in rows))
    return {name: {"intensities": {r["parent"]: float(r["intensity"]) for r in rows
                                   if name is None or r["route"] == name},
                   "yields": {**(yields or {}), **{r["output"]: float(r["yield"]) for r in route_outputs
                                                   if r["stage"] == stage and r["route"] == name}}}
            for name in names}


def _route_of(plant, routes):
    """The route a plant row follows: its own, else its stage's first (None for a stage without routes)."""
    return plant.get("route") if not _missing(plant.get("route")) else next(iter(routes))


def _route_shares(stage, routes, plants):
    """{route: share of the stage's known operating capacity on it}; everything on the first route when no
    operating capacity is known."""
    capacity = dict.fromkeys(routes, 0.0)
    for p in plants:
        if p["stage"] == stage and p["pool"] == "operating" and not _missing(p["capacity"]):
            route = _route_of(p, routes)
            if route in capacity:
                capacity[route] += float(p["capacity"])
    total = sum(capacity.values())
    if total <= 0:
        return {route: float(i == 0) for i, route in enumerate(routes)}
    return {route: c/total for route, c in capacity.items()}


def _route_feeds(routes, outputs, quantities):
    """{route: feed} of a co-product stage's routes that makes their outputs come as close as possible to the given
    quantities: non-negative least squares on the routes' yields, each output's error relative to its quantity.

    Args:
        routes (dict): The stage's routes (_routes), with their yields.
        outputs (list): The stage's outputs.
        quantities (dict): {output: quantity wanted}.

    Returns:
        dict: The feed of each route (0 for a route the fit doesn't use).
    """
    from scipy.optimize import nnls
    scale = np.array([1/quantities[o] if quantities[o] > 0 else 0.0 for o in outputs])
    yields = np.array([[routes[r]["yields"][o] for r in routes] for o in outputs])*scale[:, None]
    feeds, _ = nnls(yields, np.array([quantities[o] for o in outputs])*scale)
    return dict(zip(routes, feeds.tolist()))


def _markets(stages, outputs):
    """{market: stage selling on it}: every stage sells on a market named after it, except a co-product stage, which
    sells on one market per output (its stage_outputs rows).

    Args:
        stages (iterable): Stage names.
        outputs (list): Rows of the stage_outputs table.

    Returns:
        dict: The stage of each market.
    """
    coproduct = {row["stage"] for row in outputs}
    markets = {name: name for name in stages if name not in coproduct}
    markets.update({row["output"]: row["stage"] for row in outputs})
    return markets


def _extraction_costs(rows):
    """{output: extraction cost} of one co-product stage: given ones as they are, blank ones extraction_cost_fraction x
    the output's base price.

    Args:
        rows (list): The stage's stage_outputs rows.

    Returns:
        dict: The extraction costs.

    Raises:
        ValueError: If an output has neither an extraction cost nor a base_price.
    """
    for row in rows:
        if _missing(row["extraction_cost"]) and _missing(row["base_price"]):
            raise ValueError(f"Stage outputs: output {row['output']!r} of {row['stage']!r} needs an extraction_cost or a "
                             "base_price to set one from.")
    return {r["output"]: float(_value(r["extraction_cost"], MINIMUM_FILL["extraction_cost_fraction"]*_value(r["base_price"], 0.0)))
            for r in rows}


def _top_down(parents, markets):
    """Stage names with every stage after all its parents: from the root, each stage's children in table
    order, a child with several parents once the last of them is placed. Stages in a loop of parents are
    left out.

    Args:
        parents (dict): {stage: its parents, by market} (_parents).
        markets (dict): {market: stage selling on it} (_markets).

    Returns:
        list: The ordered stage names.
    """
    order = [name for name, ps in parents.items() if not ps]
    for name in order:
        order += [child for child, ps in parents.items() if child not in order
                  and any(markets.get(p) == name for p in ps) and all(markets.get(p) in order for p in ps)]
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
    """Total capacity of the known plants in one pool that give a capacity."""
    return sum(row["capacity"] for row in known if row["pool"] == pool and not _missing(row["capacity"]))


def _fill(log, sheet, row, column, value, status, rule):
    """Write a value into a cell the inputs left blank, and log it (SHEETS["fill_log"]).

    Args:
        log (list): The fill log's rows; appended to.
        sheet (str): The row's input table.
        row (dict): The row; changed in place.
        column (str): The column to write.
        value: The value.
        status (str): "default", "drawn" or "derived".
        rule (str): The rule that wrote it.
    """
    row[column] = value
    _log(log, sheet, row, column, value, status, rule)


def _log(log, sheet, row, column, value, status, rule):
    """Append a fill-log entry about a row (arguments as for _fill)."""
    item = next((row[key] for key in ("plant_name", "parent", "pool", "sector", "route") if not _missing(row.get(key))), "")
    log.append({"sheet": sheet, "stage": row.get("stage", ""), "item": item, "column": column, "value": value,
                "status": status, "rule": rule})


def _leave_out(log, plants, stages):
    """The listed plants the run can use. Left out, and logged as excluded: a plant that gives neither a capacity
    nor a cost unless it is operating (a named project or mine that isn't producing tells the model nothing), and a
    closed processing plant missing either (it never comes back). Closed mines can come back, so they follow the
    first rule.

    Args:
        log (list): The fill log; appended to.
        plants (list): The listed plants' rows.
        stages (dict): {stage name: its row of the stages table}.

    Returns:
        list: The rows kept.
    """
    kept = []
    for plant in plants:
        bare = _missing(plant["capacity"]) and _missing(plant["cost"])
        partial = _missing(plant["capacity"]) or _missing(plant["cost"])
        processing = stages.get(plant["stage"], {}).get("type") == "processing"
        if bare and plant["pool"] != "operating":
            _log(log, "plants", plant, "", NAN, "excluded", f"no capacity or cost, and not operating ({plant['pool']})")
        elif partial and processing and plant["pool"] == "closed":
            _log(log, "plants", plant, "", NAN, "excluded", "closed processing plant missing a capacity or cost")
        else:
            kept.append(plant)
    return kept


def _split(rows):
    """Listed plants split into those that give a capacity and those that don't."""
    return [p for p in rows if not _missing(p["capacity"])], [p for p in rows if _missing(p["capacity"])]


def _slot_costs(slotted, costs):
    """Put the own costs of listed plants without a capacity into the drawn plants whose places they take
    (_take_slots), before the drawn plants are scaled. Changes costs in place."""
    for i, plant in enumerate(slotted):
        if not _missing(plant["cost"]):
            costs[i] = plant["cost"]


def _take_slots(log, slotted, capacities, costs, rule, **columns):
    """Listed plants without a capacity take the places of the first drawn plants of their pool: the capacity, and
    the cost and any other given column the row leaves blank, of their place.

    Args:
        log (list): The fill log; appended to.
        slotted (list): The pool's listed plants without a capacity; changed in place.
        capacities (array): Capacities of the plants drawn for the pool.
        costs (array): Their costs.
        rule (str): The rule logged for the filled cells.
        **columns: Other columns of the drawn plants (an array with one value per plant, or a scalar).

    Returns:
        tuple: (capacities, costs, {column: values}) of the drawn plants whose places were not taken.
    """
    for i, plant in enumerate(slotted):
        _fill(log, "plants", plant, "capacity", float(capacities[i]), "drawn", rule)
        if _missing(plant["cost"]):
            _fill(log, "plants", plant, "cost", float(costs[i]), "drawn", rule)
        for column, values in columns.items():
            if _missing(plant.get(column)):
                _fill(log, "plants", plant, column, values[i] if np.ndim(values) else values, "drawn", rule)
    k = len(slotted)
    return capacities[k:], costs[k:], {column: values[k:] if np.ndim(values) else values for column, values in columns.items()}


def _with_observed(log, stage, pool, costs, observed, ceiling=None):
    """Move a pool's drawn costs towards the costs its known plants give, in log space, keeping the drawn shape.

    The drawn costs count as prior_weight plants of evidence and each observed cost as one:
        level = (k * mean log drawn + n * mean log observed) / (k + n)
        width = sqrt((k * var log drawn + n * var log observed) / (k + n))   (n >= 2; else the drawn width)
    and each drawn cost becomes exp(level + (log cost - mean log drawn) * width / sd log drawn). With no
    observed costs the drawn ones are returned unchanged.

    Args:
        log (list): The fill log; one entry is added when observed costs move the spread.
        stage (str): The stage.
        pool (str): The pool.
        costs (array): The pool's drawn costs.
        observed (list): The costs the pool's known plants give, on the same basis (conversion costs for
            processing). Values at or below 0 are left out with a warning.
        ceiling (float, optional): The cost at which a plant only just covers its costs at the stage's price; a
            warning is given if the observed costs' typical value is above it.

    Returns:
        array: The costs.
    """
    costs = np.asarray(costs, dtype=float)
    kept = np.array([c for c in observed if c > 0], dtype=float)
    if len(kept) < len(observed):
        warnings.warn(f"{len(observed) - len(kept)} known cost(s) in {stage!r} {pool} are at or below 0 on this basis "
                      "(below the input cost, for processing) and are left out of the cost spread; check their scope.")
    n, k = len(kept), MINIMUM_FILL["prior_weight"]
    if n == 0 or len(costs) == 0:
        return costs
    drawn, seen = np.log(costs), np.log(kept)
    if ceiling is not None and np.exp(np.median(seen)) > ceiling:
        warnings.warn(f"The known costs in {stage!r} {pool} have a typical value of {np.exp(np.median(seen)):.6g}, above "
                      f"{ceiling:.6g}, where a plant only just covers its costs at the stage's price; check their basis.")
    level = (k*drawn.mean() + n*seen.mean())/(k + n)
    width = np.sqrt((k*drawn.var() + n*seen.var())/(k + n)) if n >= 2 else drawn.std()
    stretch = width/drawn.std() if drawn.std() > 0 else 1.0
    moved = np.exp(level + (drawn - drawn.mean())*stretch)
    _log(log, "stage_summaries", {"stage": stage, "pool": pool}, "cost spread", float(np.median(moved)), "derived",
         f"drawn costs moved towards {n} known cost(s), the assumed spread weighing {k} plants (median shown)")
    return moved


def _draw_costs(log, plants, costs, rng, rule):
    """Listed plants that give a capacity but no cost get a cost drawn from the costs drawn for their pool."""
    for plant in plants:
        if _missing(plant["cost"]) and len(costs):
            _fill(log, "plants", plant, "cost", float(rng.choice(costs)), "drawn", rule)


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
    "resource_cost_min_factor": 0.7,      # resource mine costs spread from this x the break-even cost ...
    "resource_cost_max_factor": 3,        # ... up to this x it
    "capex_price_ratio": 1.4,             # mining capex_intensity = this x the mining price
    "processing_cost_steepness": 3.0,     # P90 / P25 ratio of processing conversion costs
    "plant_capex_conversion_ratio": 3.0,  # processing capex_intensity = this x the median conversion cost
    "idle_cost_margin": 0.05,             # an idle plant without a cost costs this much above its restart point
    "extraction_cost_fraction": 0.05,     # a co-product output's extraction cost, if not given, is this x its base price
    "prior_weight": 5,                    # the assumed cost spread counts as this many plants against observed costs
}


def _starting_costs(costs, capacities, price, floor=0.0):
    """Starting costs of a minimum-detail stage's operating plants, measured on the value the stage adds above a floor
    every plant pays (a processing stage's input cost; 0 for mines): the costliest share_above_price of capacity spread
    evenly, by rank, from just above the price to floor + max_cost_factor x (price - floor); every other plant capped at
    floor + (1 - max_cost_margin) x (price - floor). Measuring on the value added keeps a stage whose input is most of
    its price from having every plant's conversion cost squeezed to one value."""
    room = max(price - floor, 1e-12*price)
    order = np.argsort(costs)
    before = (np.cumsum(capacities[order]) - capacities[order])/capacities.sum()
    tail = order[before >= 1 - MINIMUM_FILL["share_above_price"]]
    capped = np.minimum(costs, floor + (1 - MINIMUM_FILL["max_cost_margin"])*room)
    capped[tail] = floor + room*np.linspace(1.0, MINIMUM_FILL["max_cost_factor"], len(tail) + 1)[1:]
    return capped


def _plant_count(capacity, reference_count, reference_capacity):
    """Number of plants for a pool: the operating pool's average size, at least one if the pool has any capacity."""
    if capacity <= 0:
        return 0
    return max(1, int(round(reference_count*capacity/reference_capacity)))


def _minimum_mines(log, name, eta, q0, growth, p0, capex_intensity, n_operating, known, params, rng, capacity_log_sd):
    """New rows of every pool of a mining stage given at minimum detail.

    Operating mines get costs set by the price (P90 at p0 x (1 - p90_margin), P25 cost_curve_steepness times lower)
    and capacities scaled so supply at p0 meets the stage's base quantity, with reserves partly used; the opening,
    developing and incentive pools are sized by the yearly flow of new capacity the stage needs, with costs around
    the break-even cost of a new mine; the resource pool holds resource_years of base production. Pools the known
    plants already fill get nothing more.

    In each pool, the drawn costs move towards the costs the pool's known mines give (_with_observed); a known mine
    without a capacity takes the place of a drawn mine (_take_slots), and a known mine with a capacity but no cost
    gets a cost drawn from the pool's drawn mines (_draw_costs).

    Args:
        log (list): The fill log; appended to.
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
    given, slotted = _split([p for p in known if p["pool"] == "operating"])
    n_new = max(n_operating - len(given), len(slotted), 1)
    capacities, costs = generate_cost_curve(n_new, 1.0, rng=rng, capacity_log_sd=capacity_log_sd,
                                            cost_quantiles=((25, p90/k["cost_curve_steepness"]), (90, p90)))
    costs = _with_observed(log, name, "operating", np.maximum(costs, MIN_GENERATED_COST_FRACTION*p0),
                           [p["cost"] for p in given + slotted if not _missing(p["cost"])], p0)
    costs = _starting_costs(costs, capacities, p0)
    operating_lives = lives(n_new)
    # Reserves partly used, spread so that about the same capacity runs out each year: mines in random order, each
    # one's remaining share of its life its place in the cumulative capacity (a uniform draw would let a few large
    # mines run out in the same year)
    order = rng.permutation(n_new)
    place = np.empty(n_new)
    place[order] = (np.cumsum(capacities[order]) - capacities[order]/2)/capacities.sum()
    remaining_years = operating_lives*place
    _slot_costs(slotted, costs)
    _draw_costs(log, given, costs, rng, "minimum detail: drawn from the operating mines' costs")
    known_supply = sum(float(plant_quantities(
        p0, np.array([min(p["capacity"], p["reserves"]) if not _missing(p["reserves"]) else p["capacity"]]),
        np.array([p["cost"]]), eta).sum()) for p in given)
    unit_supply = float(plant_quantities(p0, capacities*np.minimum(remaining_years, 1.0), costs, eta).sum())
    scale = (q0 - known_supply)/unit_supply
    if scale < 0:
        warnings.warn(f"Known operating mines of {name!r} already supply more than its base quantity; no operating "
                      "mines are added.")
        scale = 0.0
    capacities = capacities*scale
    K_operating = float(np.sum(capacities)) + _known_capacity(known, "operating")
    exhaustion = float(np.sum(capacities/operating_lives)/np.sum(capacities)) if scale > 0 else 1.0/np.mean(k["reserve_life_range"])
    rows = []
    if scale > 0:
        capacities, costs, extra = _take_slots(log, slotted, capacities, costs, "minimum detail: a drawn operating mine's place",
                                               reserves=remaining_years*capacities)
        rows = _plant_rows(name, "mine", "operating", capacities, costs, **extra)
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

    def incentive_curve(capacity, n_least):
        n = max(_plant_count(capacity, n_operating, K_operating), n_least if capacity > 0 else 0)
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

    def add_pool(pool, given, slotted, caps, pool_costs, **columns):
        pool_costs = _with_observed(log, name, pool, pool_costs,
                                    [p["cost"] for p in given + slotted if not _missing(p["cost"])], p0)
        _slot_costs(slotted, pool_costs)
        _draw_costs(log, given, pool_costs, rng, f"minimum detail: drawn from the {pool} mines' costs")
        caps, pool_costs, extra = _take_slots(log, slotted, caps, pool_costs, f"minimum detail: a drawn {pool} mine's place",
                                              **columns)
        return _plant_rows(name, "mine", pool, caps, pool_costs, **extra)

    for pool, target, residence in [("incentive", K_incentive, 0), ("developing", K_developing, params.feasibility_time)]:
        given, slotted = _split([p for p in known if p["pool"] == pool])
        caps, pool_costs = incentive_curve(_residual(known, pool, target, name), len(slotted))
        caps, pool_costs = np.asarray(caps, dtype=float), np.asarray(pool_costs, dtype=float)
        rows += add_pool(pool, given, slotted, caps, pool_costs, reserves=lives(len(caps))*caps,
                         years_in_pool=_years_in_pool(len(caps), residence, rng))
    given, slotted = _split([p for p in known if p["pool"] == "opening"])
    capacity = _residual(known, "opening", flow*params.construction_time, name)
    n = max(_plant_count(capacity, n_operating, K_operating), len(slotted) if capacity > 0 else 0)
    if n:
        caps, _ = generate_cost_curve(n, capacity, rng=rng, capacity_log_sd=capacity_log_sd)
        rows += add_pool("opening", given, slotted, caps, c_star*rng.uniform(0.9, 1.0, n), reserves=lives(n)*caps,
                         years_in_pool=_years_in_pool(n, params.construction_time, rng))
    given, slotted = _split([p for p in known if p["pool"] == "resource"])
    resource_reserves = k["resource_years"]*q0 - sum(p["reserves"] if not _missing(p["reserves"])
                                                     else params.default_reserve_life*p["capacity"] for p in given)
    if resource_reserves > 0:
        n = max(1, int(round(n_operating*resource_reserves/(q0*np.mean(k["reserve_life_range"])))), len(slotted))
        caps, pool_costs = generate_cost_curve(n, 1.0, rng=rng, capacity_log_sd=capacity_log_sd,
                                               cost_bounds=(k["resource_cost_min_factor"]*c_star,
                                                            k["resource_cost_max_factor"]*c_star))
        resource_lives = lives(n)
        caps = caps*resource_reserves/np.sum(caps*resource_lives)
        rows += add_pool("resource", given, slotted, caps, pool_costs, reserves=resource_lives*caps)
    return rows


def _steady_index(growth, params):
    """The profitability index (NPV / PV of capex) of a new plant at which the expansion rule builds a stage's demand
    growth each year: growth / expansion_speed (0 for a stage that doesn't grow). Values the fill-in derives for a
    processing stage (typical conversion cost, capex intensity, price) aim at it rather than at break-even, so a growing
    stage starts out building as fast as its demand grows instead of waiting for a shortage to raise its price."""
    return max(growth, 0.0)/params.expansion_speed


def _steady_capex(name, plant, prices, parent_prices, target, params, fallback):
    """Capex per unit of capacity at which a new plant (given without capex) has the steady-growth profitability index
    at the given price paths; the fallback, with a warning, when its operating margin doesn't pay for any capex.

    Args:
        name (str): The stage.
        plant (SupplyPlant): The template plant, capacity 1, without capex.
        prices: Its price paths (as for plant_npv).
        parent_prices (dict): Its parents' price paths.
        target (float): The steady-growth profitability index (_steady_index).
        params (ModelParams): Model parameters.
        fallback (float): Capex intensity used when no capex works.

    Returns:
        float: The capex intensity.
    """
    plant.capex = 0.0
    margin = plant_npv(plant, prices, parent_prices, params)[0]
    plant.capex = 1.0
    pv_unit = plant_npv(plant, prices, parent_prices, params)[1]
    if margin <= 0:
        warnings.warn(f"Stage {name!r}: at the base prices a new plant's operating margin pays for no capex; its capex "
                      f"intensity falls back to {fallback:.6g}, and its price must rise before it expands.")
        return fallback
    return float(margin/((1 + target)*pv_unit))


def _check_steady(name, plant, prices, parent_prices, target, params):
    """Warn when a stage given both its conversion cost and its capex has a new plant whose profitability index at the
    base prices is far from the steady-growth one: below 0 (the price must rise before the stage expands) or above
    twice it plus 0.5 (the stage expands much faster than its demand grows)."""
    npv, pv_capex = plant_npv(plant, prices, parent_prices, params)
    index = npv/pv_capex
    if index < 0 or index > 2*target + 0.5:
        warnings.warn(f"Stage {name!r}: its given conversion cost and capex put a new plant's profitability index at "
                      f"{index:.3g} at the base prices, against {target:.3g} for building as fast as its demand grows.")


def _minimum_processing(log, name, eta, intensities, q0, growth, parent_prices, conversion_p50, n_operating, known,
                        params, rng, capacity_log_sd, base_price=None, capex_intensity=None):
    """New rows of every pool of a processing stage given at minimum detail, with its price, capex intensity and
    typical conversion cost.

    Operating plants get conversion costs spread around conversion_p50 (P90 processing_cost_steepness times the P25),
    total costs at parent_prices, and capacities scaled so supply at the stage's price meets its base quantity; the
    construction pool holds base growth x operating capacity x plant_construction_time, at the typical cost. The
    price, unless given, is the break-even price of a plant at the median conversion cost over plant_life; the
    typical conversion cost, unless given, is the one at which a new plant breaks even at the given price (the gap
    between the price and the input cost pays for conversion and capital). In each pool, the drawn conversion costs
    move towards the conversion costs the pool's known plants give (_with_observed); a known plant without a
    capacity takes the place of a drawn plant (_take_slots), and a known plant with a capacity but no cost gets a
    cost drawn from the pool's drawn plants (_draw_costs).

    Args:
        log (list): The fill log; appended to.
        name (str): The stage.
        eta (float): The stage's supply elasticity.
        intensities (dict): {parent: parent material per unit of output} ({} for a root).
        q0 (float): The stage's base quantity.
        growth (float): Its demand growth rate at the start.
        parent_prices (dict): {parent: price}, at which total costs are quoted.
        conversion_p50 (float): Typical conversion cost, or None to derive it from base_price.
        n_operating (int): Number of operating plants, known ones included.
        known (list): Rows of the stage's known plants.
        params (ModelParams): Model parameters (plant life, construction time, NPV settings).
        rng (numpy.random.Generator): The fill-in's random generator.
        capacity_log_sd (float): Spread of plant sizes (see generate_cost_curve).
        base_price (float, optional): The stage's price, if given.
        capex_intensity (float, optional): Its capex per unit of annual capacity, if given; else
            plant_capex_conversion_ratio x the median conversion cost.

    Returns:
        tuple: (new plant rows, the stage's price, its capex intensity, its typical conversion cost).

    Raises:
        ValueError: If neither conversion_p50 nor base_price is given, or the price doesn't cover the input cost.
    """
    k = MINIMUM_FILL
    paths = {parent: np.full(params.plant_life, p) for parent, p in parent_prices.items()}
    target = _steady_index(growth, params)
    given_conversion, given_capex = conversion_p50 is not None, capex_intensity is not None

    def template(conversion_cost, capex):
        return SupplyPlant(1.0, conversion_cost, intensities=intensities, capex=capex)

    def gap(conversion_cost, price):
        capex = capex_intensity if capex_intensity is not None else k["plant_capex_conversion_ratio"]*conversion_cost
        npv, pv_capex = plant_npv(template(conversion_cost, capex), np.full(params.plant_life, price), paths, params)
        return npv - target*pv_capex

    input_cost = SupplyPlant(1.0, 0.0, intensities=intensities).input_cost(parent_prices)
    if conversion_p50 is None:
        if base_price is None:
            raise ValueError(f"Processing stage {name!r} is given at minimum detail with neither a conversion_p50 nor a "
                             "base_price to work it out from.")
        if gap(1e-9*base_price, base_price) <= 0:
            raise ValueError(f"Processing stage {name!r}: its base_price {base_price:.6g} doesn't cover its input cost "
                             f"{input_cost:.6g} and capital, so no conversion cost lets a new plant break even.")
        conversion_p50 = brentq(lambda c: gap(c, base_price), 1e-9*base_price, base_price)

    given, slotted = _split([p for p in known if p["pool"] == "operating" and p.get("kind", "plant") != "waste"])
    n_new = max(n_operating - len(given), len(slotted), 1)
    capacities, conversion = generate_cost_curve(n_new, 1.0, rng=rng, capacity_log_sd=capacity_log_sd,
                                                 cost_quantiles=((25, 1.0), (90, k["processing_cost_steepness"])))
    conversion = np.maximum(conversion, 1e-3)
    conversion = conversion*conversion_p50/np.median(conversion)
    ceiling = base_price - input_cost if base_price is not None else None
    conversion = _with_observed(log, name, "operating", conversion,
                                [p["cost"] - input_cost for p in given + slotted if not _missing(p["cost"])], ceiling)
    frontier = float(np.median(conversion))
    if capex_intensity is None:
        capex_intensity = k["plant_capex_conversion_ratio"]*frontier
        if given_conversion and base_price is not None:
            capex_intensity = _steady_capex(name, template(frontier, 0.0), np.full(params.plant_life, base_price), paths,
                                            target, params, capex_intensity)
    if base_price is None:
        base_price = brentq(lambda price: gap(frontier, price), input_cost + frontier, input_cost + 20*frontier + 1e-9)
    elif given_conversion and given_capex:
        _check_steady(name, template(frontier, capex_intensity), np.full(params.plant_life, base_price), paths, target,
                      params)
    conversion = np.maximum(conversion, MIN_GENERATED_COST_FRACTION*base_price)
    totals = _starting_costs(conversion + input_cost, capacities, base_price, input_cost)
    _slot_costs(slotted, totals)
    _draw_costs(log, given, totals, rng, "minimum detail: drawn from the operating plants' costs")
    known_supply = sum(float(plant_quantities(base_price, np.array([p["capacity"]]), np.array([p["cost"]]), eta).sum())
                       for p in given)
    scale = (q0 - known_supply)/float(plant_quantities(base_price, capacities, totals, eta).sum())
    if scale < 0:
        warnings.warn(f"Known operating plants of {name!r} already supply more than its base quantity; no operating "
                      "plants are added.")
        scale = 0.0
    capacities = capacities*scale
    typical = float(np.median(capacities))
    K_operating = float(np.sum(capacities)) + _known_capacity(known, "operating")
    rows = []
    if scale > 0:
        capacities, totals, _ = _take_slots(log, slotted, capacities, totals, "minimum detail: a drawn operating plant's place")
        rows = _plant_rows(name, "plant", "operating", capacities, totals)
    given, slotted = _split([p for p in known if p["pool"] == "construction"])
    capacity = _residual(known, "construction", growth*K_operating*params.plant_construction_time, name)
    if capacity > 0 and scale > 0:
        n = max(1, int(round(capacity/typical)), len(slotted))
        conversion = _with_observed(log, name, "construction", np.full(n, frontier),
                                    [p["cost"] - input_cost for p in given + slotted if not _missing(p["cost"])],
                                    base_price - input_cost)
        caps, costs = np.full(n, capacity/n), conversion + input_cost
        years = _years_in_pool(n, params.plant_construction_time, rng)
        _slot_costs(slotted, costs)
        _draw_costs(log, given, costs, rng, "minimum detail: a new plant's cost")
        caps, costs, extra = _take_slots(log, slotted, caps, costs, "minimum detail: a drawn construction plant's place",
                                         years_in_pool=years)
        rows += _plant_rows(name, "plant", "construction", caps, costs, **extra)
    return rows, float(base_price), float(capex_intensity), float(conversion_p50)


def _output_facts(plants, outputs, yields, extraction, facts):
    """Per-output arrays of co-product plant rows, from Plant outputs (its route's yield and the stage's extraction
    cost where a plant gives none).

    Args:
        plants (list): The plants' rows.
        outputs (list): The stage's outputs.
        yields (list): {output: yield} of each plant's route, one per plant.
        extraction (dict): {output: the stage's extraction cost}.
        facts (list): Rows of the plant_outputs table.

    Returns:
        tuple: (yields, extraction costs, own output capacities), each shape (len(plants), len(outputs)).
    """
    by_key = {(r["stage"], r["plant_name"], r["output"]): r for r in facts}
    rows = [[by_key.get((p["stage"], p["plant_name"], o), {}) for o in outputs] for p in plants]
    shape = (len(plants), len(outputs))
    return (np.array([[_value(r.get("yield"), own[o]) for r, o in zip(row, outputs)] for row, own in zip(rows, yields)],
                     dtype=float).reshape(shape),
            np.array([[_value(r.get("extraction_cost"), extraction[o]) for r, o in zip(row, outputs)] for row in rows],
                     dtype=float).reshape(shape),
            np.array([[_value(r.get("capacity"), np.inf) for r in row] for row in rows], dtype=float).reshape(shape))


def _minimum_coproduct(log, name, eta, routes, shares, extraction, q0, growth, parent_prices, prices, conversion_p50,
                       n_operating, known, facts, params, rng, capacity_log_sd, capex_intensity=None, derive=None):
    """New rows of every pool of a co-product stage given at minimum detail, with its capex intensity and typical
    conversion cost, all per unit of feed.

    As _minimum_processing, per unit of feed: operating plants get conversion costs spread around conversion_p50
    (moved towards the known plants' costs, _with_observed) and total costs at parent_prices; their feed capacities
    are scaled so that, at the outputs' prices, every output's supply meets at least its base quantity (the output
    needing the most feed sets the scale, the others then exceed theirs). The construction pool holds base growth x
    operating capacity x plant_construction_time, at the typical cost. The typical conversion cost, unless given, is
    the one at which a new plant breaks even at the outputs' prices (plant_npv). Known plants take places and costs
    as in _minimum_processing; their per-output facts come from Plant outputs. On a stage with routes, the drawn
    operating plants are split between the routes (in drawn order) in proportion to the routes' feeds that make what
    the known plants don't, each with its route's inputs and yields, and known plants without a cost draw one at
    their own route's input cost; the template plant follows the first route, and each route gets its own construction
    pool: base growth x its operating capacity x plant_construction_time, less its known plants under construction.

    A route whose yields are blank (derive) gets them here: the known operating plants on the other routes make what they
    make at the base prices, the route processes all the feed its parent supplies, and each blank yield is (base quantity
    - what the others make) / that feed. Every drawn operating plant then follows that route, sized to process that feed
    (less its known plants' capacity). A yield outside its route's yield_low to yield_high is warned about.

    Args:
        log (list): The fill log; appended to.
        name (str): The stage.
        eta (float): The stage's supply elasticity.
        routes (dict): The stage's routes (_routes), the first one first, with their yields.
        shares (dict): {route: share of the drawn operating plants}, used when the known plants already make every
            output's base quantity; otherwise the drawn plants' routes split what they don't make (_route_feeds).
        extraction (dict): {output: the stage's extraction cost per unit of it} (_extraction_costs).
        q0 (dict): {output: its base quantity}.
        growth (float): The stage's demand growth rate at the start.
        parent_prices (dict): {parent market: price}, at which total costs are quoted.
        prices (dict): {output: its base price}.
        conversion_p50 (float): Typical conversion cost per unit of feed, or None to derive it.
        n_operating (int): Number of operating plants, known ones included.
        known (list): Rows of the stage's known plants.
        facts (list): Rows of the plant_outputs table.
        params (ModelParams): Model parameters (plant life, construction time, NPV settings).
        rng (numpy.random.Generator): The fill-in's random generator.
        capacity_log_sd (float): Spread of plant sizes (see generate_cost_curve).
        capex_intensity (float, optional): Capex per unit of annual feed capacity, if given; else
            plant_capex_conversion_ratio x the median conversion cost.
        derive (tuple, optional): (route, feed its parent supplies at base prices, {output: (yield_low, yield_high)},
            {output: recovery} for outputs whose yield is the rest of the route's recovery)
            for a route whose yields are blank. Defaults to None.

    Returns:
        tuple: (new plant rows, capex intensity, typical conversion cost, {output: what the operating plants make at
            the base prices}). The derived yields are written into routes.

    Raises:
        ValueError: If the outputs' prices don't cover the input cost and capital of a new plant, or derived yields
            come out negative or add up to more than 1.
    """
    k = MINIMUM_FILL
    first = next(iter(routes))
    intensities, yields = routes[first]["intensities"], routes[first]["yields"]
    outputs = list(yields)
    paths = {parent: np.full(params.plant_life, p) for parent, p in parent_prices.items()}
    output_paths = {o: np.full(params.plant_life, prices[o]) for o in outputs}
    route_cost = {route: SupplyPlant(1.0, 0.0, intensities=r["intensities"]).input_cost(parent_prices)
                  for route, r in routes.items()}
    input_cost = route_cost[first]

    target = _steady_index(growth, params)
    given_conversion, given_capex = conversion_p50 is not None, capex_intensity is not None

    def template(conversion_cost, capex):
        return CoProductPlant(1.0, conversion_cost, yields=yields, extraction_costs=extraction, intensities=intensities,
                              capex=capex)

    def gap(conversion_cost):
        capex = capex_intensity if capex_intensity is not None else k["plant_capex_conversion_ratio"]*conversion_cost
        npv, pv_capex = plant_npv(template(conversion_cost, capex), output_paths, paths, params)
        return npv - target*pv_capex

    if conversion_p50 is None:
        value = sum(yields[o]*max(prices[o] - extraction[o], 0.0) for o in outputs)
        if gap(1e-9*value) <= 0:
            raise ValueError(f"Co-product stage {name!r}: its outputs' base prices don't cover its input cost "
                             f"{input_cost:.6g} per unit of feed and capital, so no conversion cost lets a new plant "
                             "break even.")
        conversion_p50 = brentq(gap, 1e-9*value, value)

    given, slotted = _split([p for p in known if p["pool"] == "operating"])
    n_new = max(n_operating - len(given), len(slotted), 1)
    capacities, conversion = generate_cost_curve(n_new, 1.0, rng=rng, capacity_log_sd=capacity_log_sd,
                                                 cost_quantiles=((25, 1.0), (90, k["processing_cost_steepness"])))
    conversion = np.maximum(conversion, 1e-3)*conversion_p50/np.median(np.maximum(conversion, 1e-3))
    conversion = _with_observed(log, name, "operating", conversion,
                                [p["cost"] - route_cost[_route_of(p, routes)] for p in given + slotted
                                 if not _missing(p["cost"])])
    frontier = float(np.median(conversion))
    if capex_intensity is None:
        capex_intensity = k["plant_capex_conversion_ratio"]*frontier
        if given_conversion:
            capex_intensity = _steady_capex(name, template(frontier, 0.0), output_paths, paths, target, params,
                                            capex_intensity)
    elif given_conversion:
        _check_steady(name, template(frontier, capex_intensity), output_paths, paths, target, params)
    floor = np.maximum(conversion, MIN_GENERATED_COST_FRACTION*conversion_p50)

    def split(shares):
        # Drawn plant j follows the route whose cumulative share first exceeds (j + 0.5) / n_new
        bounds = np.cumsum([shares[route] for route in routes])*n_new
        drawn_routes = [list(routes)[min(int(np.searchsorted(bounds, j + 0.5, side="right")), len(routes) - 1)]
                        for j in range(n_new)]
        totals = floor + np.array([route_cost[route] for route in drawn_routes])
        _slot_costs(slotted, totals)
        return drawn_routes, totals

    if len(routes) == 1:
        drawn_routes, totals = split(shares)
        _draw_costs(log, given, totals, rng, "minimum detail: drawn from the operating plants' costs")
    else:
        for route in routes:
            _draw_costs(log, [p for p in given if _route_of(p, routes) == route], floor + route_cost[route], rng,
                        "minimum detail: drawn from the operating plants' costs")
    at = [prices[o] for o in outputs]
    known_supply = np.zeros(len(outputs))
    if given:
        known_yields, known_extraction, known_capacity = _output_facts(
            given, outputs, [routes[_route_of(p, routes)]["yields"] for p in given], extraction, facts)
        known_supply = coproduct_quantities(at, [p["capacity"] for p in given], [p["cost"] for p in given], known_yields,
                                            known_extraction, known_capacity, eta)[0].sum(axis=0)
    if derive is not None:
        route, feed, ranges, rest = derive
        spec = routes[route]["yields"]
        others = [p for p in given if _route_of(p, routes) != route]
        made = np.zeros(len(outputs))
        if others:
            own, own_extraction, own_capacity = _output_facts(
                others, outputs, [routes[_route_of(p, routes)]["yields"] for p in others], extraction, facts)
            made = coproduct_quantities(at, [p["capacity"] for p in others], [p["cost"] for p in others], own,
                                        own_extraction, own_capacity, eta)[0].sum(axis=0)
        for j, o in enumerate(outputs):
            if np.isnan(spec[o]) and o not in rest:
                if q0[o] <= 0:
                    raise ValueError(f"Route outputs: {o!r} on route {route!r} of {name!r} has a blank yield but no "
                                     "demand to work it out from; give its yield.")
                spec[o] = float((q0[o] - made[j])/feed)
                _log(log, "route_outputs", {"stage": name, "route": route}, "yield", spec[o], "derived",
                     f"{o}: (base quantity - what the other routes' known plants make) / the feed its parent supplies")
                low, high = ranges.get(o, (np.nan, np.nan))
                if (not _missing(low) and spec[o] < low) or (not _missing(high) and spec[o] > high):
                    warnings.warn(f"Stage {name!r}: the worked-out yield of {o!r} on route {route!r}, {spec[o]:.4g}, is "
                                  f"outside the range the data supports ({low:.4g} to {high:.4g}).")
        for o, recovery in rest.items():
            spec[o] = float(recovery - sum(y for x, y in spec.items() if x not in rest))
            _log(log, "route_outputs", {"stage": name, "route": route}, "yield", spec[o], "derived",
                 f"{o}: the route's recovery {recovery:g} - its other yields")
        if min(spec.values()) < 0 or sum(spec.values()) > 1:
            raise ValueError(f"Stage {name!r}: the worked-out yields on route {route!r} ({spec}) are negative or add up "
                             "to more than 1: the other routes' known plants and the route's feed don't fit the demand.")
        if given:
            known_yields, known_extraction, known_capacity = _output_facts(
                given, outputs, [routes[_route_of(p, routes)]["yields"] for p in given], extraction, facts)
            known_supply = coproduct_quantities(at, [p["capacity"] for p in given], [p["cost"] for p in given],
                                                known_yields, known_extraction, known_capacity, eta)[0].sum(axis=0)
        feeds = dict.fromkeys(routes, 0.0)
        feeds[route] = max(feed - sum(p["capacity"] for p in given if _route_of(p, routes) == route), 0.0)
        shares = {r: float(r == route) for r in routes}
        drawn_routes, totals = split(shares)
    elif len(routes) > 1:
        # The drawn plants make what the known ones don't, so their routes split the rest of each output's demand
        feeds = _route_feeds(routes, outputs, {o: max(q0[o] - known_supply[j], 0.0) for j, o in enumerate(outputs)})
        if sum(feeds.values()) > 0:
            shares = {route: f/sum(feeds.values()) for route, f in feeds.items()}
        drawn_routes, totals = split(shares)
    drawn, drawn_feed = coproduct_quantities(
        at, capacities, totals, np.array([[routes[route]["yields"][o] for o in outputs] for route in drawn_routes]),
        np.tile([extraction[o] for o in outputs], (n_new, 1)), np.full((n_new, len(outputs)), np.inf), eta)
    drawn = drawn.sum(axis=0)
    scales = [(q0[o] - known_supply[j])/drawn[j] for j, o in enumerate(outputs) if drawn[j] > 0]
    scale = max(scales, default=0.0)
    if len(routes) > 1 and sum(feeds.values()) > 0:
        # Each route's drawn plants process the feed that route needs at the base prices
        route_feed = {route: sum(f for f, r in zip(drawn_feed, drawn_routes) if r == route) for route in routes}
        scale = np.array([feeds[r]/route_feed[r] if route_feed[r] > 0 else 0.0 for r in drawn_routes])
    elif scale < 0:
        warnings.warn(f"Known operating plants of {name!r} already supply more than every output's base quantity; no "
                      "operating plants are added.")
        scale = 0.0
    capacities = capacities*scale
    scale = float(np.max(scale))
    typical = float(np.median(capacities))
    K_operating = float(np.sum(capacities)) + _known_capacity(known, "operating")
    # Operating capacity by route, known and drawn, to split the construction pool by
    operating = dict.fromkeys(routes, 0.0)
    for p in known:
        if p["pool"] == "operating" and not _missing(p["capacity"]):
            operating[_route_of(p, routes)] += float(p["capacity"])
    for c, r in zip(capacities, drawn_routes):
        operating[r] += float(c)
    made = (known_supply + coproduct_quantities(
        at, capacities, totals, np.array([[routes[r]["yields"][o] for o in outputs] for r in drawn_routes]),
        np.tile([extraction[o] for o in outputs], (n_new, 1)), np.full((n_new, len(outputs)), np.inf), eta)[0].sum(axis=0))
    rows = []
    if scale > 0:
        capacities, totals, _ = _take_slots(log, slotted, capacities, totals, "minimum detail: a drawn operating plant's place")
        extra = {} if first is None else {"route": np.array(drawn_routes[len(slotted):], dtype=object)}
        rows = _plant_rows(name, "plant", "operating", capacities, totals, **extra)
    # Each route's construction pool: base growth x its operating capacity x plant_construction_time, less its own known
    # plants under construction
    for route in routes:
        own = [p for p in known if _route_of(p, routes) == route]
        given, slotted = _split([p for p in own if p["pool"] == "construction"])
        capacity = _residual(own, "construction", growth*operating[route]*params.plant_construction_time, name)
        if capacity <= 0 or scale <= 0:
            continue
        n = max(1, int(round(capacity/typical)), len(slotted))
        caps = np.full(n, capacity/n)
        costs = _with_observed(log, name, "construction", np.full(n, frontier),
                               [p["cost"] - route_cost[route] for p in given + slotted if not _missing(p["cost"])])
        costs = costs + route_cost[route]
        years = _years_in_pool(n, params.plant_construction_time, rng)
        _slot_costs(slotted, costs)
        _draw_costs(log, given, costs, rng, "minimum detail: a new plant's cost")
        caps, costs, extra = _take_slots(log, slotted, caps, costs, "minimum detail: a drawn construction plant's place",
                                         years_in_pool=years)
        if route is not None:
            extra["route"] = route
        rows += _plant_rows(name, "plant", "construction", caps, costs, **extra)
    return rows, float(capex_intensity), float(conversion_p50), dict(zip(outputs, made.tolist()))


def _price_from_child(name, children, stages, minimum, routes, outputs, price, growth, params):
    """The price of a processing stage given at minimum detail with neither a base_price nor a typical conversion cost:
    what a new plant of its child can pay for this input and still reach the steady-growth index (_steady_index). The
    child is the first one given at minimum detail with a conversion_p50 and a capex_intensity; its plant follows its
    first route that buys this input, with its other inputs and its outputs at their prices.

    Args:
        name (str): The stage.
        children (list): Its child stages.
        stages (dict): {stage name: its row of the stages table}.
        minimum (dict): {stage name: its operating stage-summary row without a total capacity}.
        routes (dict): {stage name: its routes (_routes)}.
        outputs (list): Rows of the stage_outputs table.
        price (dict): {market: price} of the markets priced so far.
        growth (dict): {stage name: its starting demand growth}.
        params (ModelParams): Model parameters.

    Returns:
        float: The price.

    Raises:
        ValueError: If no child can set it, or the child's outputs don't pay for its other costs and capital even with
            this input free.
    """
    for child in children:
        row = minimum.get(child)
        if row is None or _missing(row["conversion_p50"]) or _missing(stages[child]["capex_intensity"]):
            continue
        spec = next(r for r in routes[child].values() if name in r["intensities"])
        own = [r for r in outputs if r["stage"] == child]
        args = dict(intensities=spec["intensities"], capex=float(stages[child]["capex_intensity"]))
        if own:
            plant = CoProductPlant(1.0, float(row["conversion_p50"]), yields=spec["yields"],
                                   extraction_costs=_extraction_costs(own), **args)
            paths = {o: np.full(params.plant_life, price[o]) for o in spec["yields"]}
            value = sum(y*price[o] for o, y in spec["yields"].items())
        else:
            plant = SupplyPlant(1.0, float(row["conversion_p50"]), **args)
            paths, value = np.full(params.plant_life, price[child]), price[child]
        target = _steady_index(growth[child], params)

        def gap(p):
            inputs = {m: np.full(params.plant_life, p if m == name else price[m]) for m in spec["intensities"]}
            npv, pv_capex = plant_npv(plant, paths, inputs, params)
            return npv - target*pv_capex

        if gap(0.0) <= 0:
            raise ValueError(f"Stage {name!r}: a new plant of {child!r} can't pay its other costs and capital even with "
                             f"{name!r} free, so no price for {name!r} can be worked out from it.")
        return float(brentq(gap, 0.0, value/spec["intensities"][name]))
    raise ValueError(f"Processing stage {name!r} is given at minimum detail with neither a base_price nor a "
                     "conversion_p50, and no child given at minimum detail has a conversion_p50 and a capex_intensity "
                     "to work its price out from.")


def _feed_from_outputs(log, plants, outputs, facts, routes):
    """Known co-product plants without a feed capacity but with output capacities (Plant outputs) get the feed those
    need: the largest output capacity / yield (the plant's own yield, else its route's), logged as derived rather
    than observed.

    Args:
        log (list): The fill log; appended to.
        plants (list): The known plants' rows; changed in place.
        outputs (list): Rows of the stage_outputs table.
        facts (list): Rows of the plant_outputs table.
        routes (dict): {stage: its routes (_routes)}.
    """
    for plant in plants:
        if not _missing(plant["capacity"]) or plant["stage"] not in {r["stage"] for r in outputs}:
            continue
        stage = routes[plant["stage"]]
        own = stage[_route_of(plant, stage)]["yields"]
        needs = [r["capacity"]/_value(r["yield"], own.get(r["output"]))
                 for r in facts if (r["stage"], r["plant_name"]) == (plant["stage"], plant["plant_name"])
                 and not _missing(r["capacity"]) and _value(r["yield"], own.get(r["output"])) > 0]
        if needs:
            _fill(log, "plants", plant, "capacity", float(max(needs)), "derived",
                  "the feed its output capacities need (output capacity / yield)")


def _fill_minimum(log, model_input, stages, parents, minimum, plants, params, rng, capacity_log_sd, route_rows,
                  sector_rows):
    """Plant rows of every stage given at minimum detail (see fill_from_summaries), working down the chain.

    Each stage's base quantity and starting growth are worked out bottom-up: its sectors' first-year draws plus its
    child stages' base quantities times their intensities, and their growth weighted by those flows. A child with
    routes buys an input of one route in proportion to that route's share of its base quantity: for a co-product
    stage, its known operating plants' feed at capacity on their routes plus the routes' feeds that make what those
    plants don't (_route_feeds), whose sum is its base quantity; otherwise the route's share of the stage's known
    operating capacity (_route_shares). A route whose yields
    are blank buys what its parent's known operating plants can supply, and gets its yields when its stage is filled
    (_minimum_coproduct); a sector without a V0 then gets what its market makes, less its other demand. The stages'
    worked-out capex_intensity, and base_price where sectors draw from them, are written into ``stages`` in place,
    their ref_parent_price into their ``parents`` rows, and a processing stage's derived conversion_p50 into its
    ``minimum`` row; each is logged where the inputs left it blank.

    Args:
        log (list): The fill log; appended to.
        model_input (ModelInput): The inputs (sectors and their draws).
        stages (dict): {stage name: its row of the stages table}; changed in place.
        parents (dict): {stage name: {parent: its stage_inputs row}} (_parents); rows changed in place.
        minimum (dict): {stage name: its operating stage-summary row without a total capacity}.
        plants (list): Rows of every plant known or already drawn.
        params (ModelParams): Model parameters.
        rng (numpy.random.Generator): The fill-in's random generator.
        capacity_log_sd (float): Spread of plant sizes (see generate_cost_curve).
        route_rows (list): Rows of the route_outputs table; blank yields are written in place.
        sector_rows (list): Rows of the demand_sectors table; blank V0s are written in place.

    Returns:
        tuple: (the new plant rows, {stage name: price} of the stages given a base_price or worked out).

    Raises:
        ValueError: If a minimum-detail stage has no plant count, a minimum-detail mining stage has no base_price, or a
            parent of a minimum-detail processing stage has no price to quote its costs at.
    """
    def record(sheet, row, column, value, rule):
        if _missing(row[column]):
            _fill(log, sheet, row, column, value, "derived", rule)
        row[column] = value

    outputs = _rows(model_input.stage_outputs)
    facts = _rows(model_input.plant_outputs)
    markets = _markets(stages, outputs)
    yields = {}
    for r in outputs:
        yields.setdefault(r["stage"], {})[r["output"]] = float(r["yield"])
    inputs = [r for ps in parents.values() for r in ps.values()]
    routes = {name: _routes(name, inputs, route_rows, yields.get(name)) for name in stages}
    shares = {name: _route_shares(name, routes[name], plants) for name in stages}
    # Routes whose yields are left blank: {stage: route}, and the operating capacity of the parent each one buys from
    derive = {name: route for name in yields for route, r in routes[name].items()
              if route is not None and any(np.isnan(v) for v in r["yields"].values())}
    known_capacity = {}
    for name, route in derive.items():
        (parent, intensity), = routes[name][route]["intensities"].items()
        known_capacity[name] = sum(float(p["capacity"]) for p in plants if p["stage"] == markets[parent]
                                   and p["pool"] == "operating" and not _missing(p["capacity"]))/intensity
    order = _top_down(parents, markets)
    sectors = {r["sector"]: r for r in sector_rows}
    draws = _rows(model_input.sector_intensities)
    q0, growth, q0_market, growth_market = {}, {}, {}, {}
    for name in reversed(order):
        for market in [m for m, stage in markets.items() if stage == name]:
            flows = [(float(parents[c][market]["intensity"])*q0[c]*shares[c][_value(parents[c][market]["route"])],
                      growth[c]) for c in parents if market in parents[c]]
            flows += [(float(_value(sectors[d["sector"]]["V0"], 0.0))*float(d["I0"]), float(sectors[d["sector"]]["cagr"]))
                      for d in draws if d["stage"] == market]
            q0_market[market] = float(sum(f for f, _ in flows))
            growth_market[market] = float(sum(f*g for f, g in flows)/q0_market[market]) if q0_market[market] > 0 else 0.0
        # A co-product stage with routes needs its known operating plants' feed, at capacity, plus the routes' feeds
        # that make what those don't (_route_feeds)
        if name in derive:
            # The derived route buys its parent's operating capacity; the known plants on the other routes buy the feed
            # they process at base prices, a plant without a cost at the stage's typical conversion cost plus its
            # inputs, at their base prices or, for a parent without one, the price this stage can pay
            # (_price_from_child)
            wanted = sum(q0_market[o] for o in yields[name])
            growth[name] = sum(q0_market[o]*growth_market[o] for o in yields[name])/wanted if wanted > 0 else 0.0
            base = {**{s: r["base_price"] for s, r in stages.items()}, **{r["output"]: r["base_price"] for r in outputs}}
            base = {m: float(v) for m, v in base.items() if not _missing(v)}
            for m in parents[name]:
                if m not in base:
                    base[m] = _price_from_child(markets[m], [name], stages, minimum, routes, outputs, base, growth, params)
            feeds = dict.fromkeys(routes[name], 0.0)
            known = [p for p in plants if p["stage"] == name and p["pool"] == "operating" and not _missing(p["capacity"])
                     and _route_of(p, routes[name]) != derive[name]]
            if known:
                outputs_of = list(yields[name])
                own_yields, own_extraction, own_capacity = _output_facts(
                    known, outputs_of, [routes[name][_route_of(p, routes[name])]["yields"] for p in known],
                    _extraction_costs([r for r in outputs if r["stage"] == name]), facts)
                conversion = float(_value(minimum[name]["conversion_p50"], 0.0)) if name in minimum else 0.0
                costs = [float(p["cost"]) if not _missing(p["cost"]) else
                         conversion + SupplyPlant(1.0, 0.0, intensities=routes[name][_route_of(p, routes[name])][
                             "intensities"]).input_cost(base) for p in known]
                processed = coproduct_quantities([base[o] for o in outputs_of], [p["capacity"] for p in known], costs,
                                                 own_yields, own_extraction, own_capacity, float(stages[name]["eta"]))[1]
                for p, f in zip(known, processed):
                    feeds[_route_of(p, routes[name])] += float(f)
            feeds[derive[name]] = known_capacity[name]
            q0[name] = sum(feeds.values())
            shares[name] = {route: f/q0[name] for route, f in feeds.items()} if q0[name] > 0 else shares[name]
            continue
        if name in yields and len(routes[name]) > 1:
            outputs_of = list(yields[name])
            known = [p for p in plants if p["stage"] == name and p["pool"] == "operating" and not _missing(p["capacity"])]
            feeds = dict.fromkeys(routes[name], 0.0)
            made = np.zeros(len(outputs_of))
            if known:
                own_yields, _, own_capacity = _output_facts(
                    known, outputs_of, [routes[name][_route_of(p, routes[name])]["yields"] for p in known],
                    dict.fromkeys(outputs_of, 0.0), facts)
                capacity = np.array([float(p["capacity"]) for p in known])
                made = np.minimum(own_yields*capacity[:, None], own_capacity).sum(axis=0)
                for p in known:
                    feeds[_route_of(p, routes[name])] += float(p["capacity"])
            rest = _route_feeds(routes[name], outputs_of,
                                {o: max(q0_market[o] - made[j], 0.0) for j, o in enumerate(outputs_of)})
            feeds = {route: feeds[route] + rest[route] for route in feeds}
            q0[name] = sum(feeds.values())
            if q0[name] > 0:
                shares[name] = {route: f/q0[name] for route, f in feeds.items()}
            wanted = sum(q0_market[o] for o in yields[name])
            growth[name] = sum(q0_market[o]*growth_market[o] for o in yields[name])/wanted if wanted > 0 else 0.0
            continue
        # A co-product stage needs the feed of its most feed-hungry output
        binding = max(yields[name], key=lambda o: q0_market[o]/yields[name][o]) if name in yields else name
        q0[name] = q0_market[binding]/(yields[name][binding] if name in yields else 1.0)
        growth[name] = growth_market[binding]

    drawn_from = {d["stage"] for d in draws}
    made = {}
    price = {name: float(r["base_price"]) for name, r in stages.items()
             if not _missing(r["base_price"]) and name not in yields}
    price.update({r["output"]: float(r["base_price"]) for r in outputs if not _missing(r["base_price"])})
    rows = []
    for name in order:
        if name not in minimum:
            continue
        row = stages[name]
        if _missing(minimum[name]["n_plants"]):
            raise ValueError(f"Stage summaries: stage {name!r} is given at minimum detail, so it needs n_plants (its "
                             "number of operating plants, known ones included).")
        n = int(minimum[name]["n_plants"])
        known = [p for p in plants if p["stage"] == name]
        if row["type"] == "mining":
            if name not in price:
                raise ValueError(f"Stage summaries: mining stage {name!r} is given at minimum detail, so it needs a "
                                 "base_price (its price in the first year).")
            capex = _value(row["capex_intensity"], MINIMUM_FILL["capex_price_ratio"]*price[name])
            rows += _minimum_mines(log, name, float(row["eta"]), q0[name], growth[name], price[name], capex, n, known,
                                   params, rng, capacity_log_sd)
            record("stages", row, "capex_intensity", capex, "capex_price_ratio x the price")
            continue
        if name not in yields and name not in price and _missing(minimum[name]["conversion_p50"]):
            children = [c for c, ps in parents.items() if name in ps]
            price[name] = _price_from_child(name, children, stages, minimum, routes, outputs, price, growth, params)
            record("stages", row, "base_price", price[name],
                   "what a new plant of its child can pay for it at the steady-growth index")
        quoted = {parent: _value(r["ref_parent_price"], price.get(parent)) for parent, r in parents[name].items()}
        unpriced = [parent for parent, p in quoted.items() if p is None]
        if unpriced:
            raise ValueError(f"Stage summaries: processing stage {name!r} is given at minimum detail, so its parents "
                             f"{unpriced} need a base_price or a minimum-detail row of their own.")
        if name in yields:
            unpriced = [o for o in yields[name] if o not in price]
            if unpriced:
                raise ValueError(f"Stage outputs: co-product stage {name!r} is given at minimum detail, so its outputs "
                                 f"{unpriced} need a base_price.")
            spec = None
            if name in derive:
                route = derive[name]
                (parent, intensity), = routes[name][route]["intensities"].items()
                supplier = markets[parent]
                feeders = [p for p in plants + rows if p["stage"] == supplier and p["pool"] == "operating"
                           and not _missing(p["capacity"])]
                caps = np.array([float(p["capacity"]) for p in feeders])
                costs = np.array([float(_value(p["cost"], 0.0)) for p in feeders])
                # Feeders without a cost yet run at their capacity
                supply = (plant_quantities(price[parent], caps[costs > 0], costs[costs > 0], float(stages[supplier]["eta"])).sum()
                          + caps[costs <= 0].sum())
                own = [r for r in route_rows if r["stage"] == name and r["route"] == route]
                spec = (route, float(supply)/intensity,
                        {r["output"]: (r.get("yield_low", np.nan), r.get("yield_high", np.nan)) for r in own},
                        {r["output"]: float(r["recovery"]) for r in own if not _missing(r.get("recovery"))})
            new, capex, conversion, made[name] = _minimum_coproduct(
                log, name, float(row["eta"]), routes[name], shares[name],
                _extraction_costs([r for r in outputs if r["stage"] == name]),
                {o: q0_market[o] for o in yields[name]}, growth[name], quoted,
                {o: price[o] for o in yields[name]}, _value(minimum[name]["conversion_p50"]), n, known, facts, params,
                rng, capacity_log_sd, capex_intensity=_value(row["capex_intensity"]), derive=spec)
            if spec is not None:
                for r in route_rows:
                    if r["stage"] == name and r["route"] == spec[0] and _missing(r["yield"]):
                        r["yield"] = routes[name][spec[0]]["yields"][r["output"]]
            rows += new
            record("stage_summaries", minimum[name], "conversion_p50", conversion,
                   "break-even of a new plant at its outputs' prices (the price gap)")
            record("stages", row, "capex_intensity", capex, "plant_capex_conversion_ratio x the typical conversion cost")
            for parent, r in parents[name].items():
                record("stage_inputs", r, "ref_parent_price", quoted[parent], "the parent's price")
            continue
        new, price[name], capex, conversion = _minimum_processing(
            log, name, float(row["eta"]), {parent: float(r["intensity"]) for parent, r in parents[name].items()},
            q0[name], growth[name], quoted, _value(minimum[name]["conversion_p50"]), n, known, params, rng,
            capacity_log_sd, base_price=price.get(name), capex_intensity=_value(row["capex_intensity"]))
        rows += new
        record("stage_summaries", minimum[name], "conversion_p50", conversion,
               "break-even of a new plant at the stage's price (the price gap)")
        record("stages", row, "capex_intensity", capex, "plant_capex_conversion_ratio x the typical conversion cost")
        for parent, r in parents[name].items():
            record("stage_inputs", r, "ref_parent_price", quoted[parent], "the parent's price")
        if name in drawn_from:
            record("stages", row, "base_price", price[name], "break-even of a new plant at the typical conversion cost")
    # Sectors without a V0: what their market makes at base prices, less its other demand
    for sector in sector_rows:
        if not _missing(sector["V0"]):
            continue
        own = [d for d in draws if d["sector"] == sector["sector"]]
        market = own[0]["stage"] if len(own) == 1 else None
        stage = markets.get(market)
        if market is None or stage not in made:
            raise ValueError(f"Demand sectors: {sector['sector']!r} has no V0, and only a sector buying one output of a "
                             "stage with several outputs given at minimum detail can have it worked out.")
        record("demand_sectors", sector, "V0", max(made[stage][market] - q0_market[market], 0.0)/float(own[0]["I0"]),
               "what its market makes at base prices, less its other demand")
    return rows, price


def fill_from_summaries(model_input, params, seed=None, capacity_log_sd=0.5):
    """Fill pools from their stage_summaries rows, and work out the stages given at minimum detail.

    A row with a total capacity fills its (stage, pool) directly, without steady-state calibration: the plants the
    plants table already has in that pool are kept, and the rest are drawn: total_capacity minus their capacity, in
    n_plants minus their number of plants (at least one), with sizes from generate_cost_curve and costs placed so
    that the drawn plants' P10, P50 and P90 costs (by plant count) come out at the row's values
    (_costs_at_percentiles). Plants in timed pools get spread-out years_in_pool.

    An operating row without a total capacity gives its stage at minimum detail: a plant count, and for a processing
    stage its typical conversion cost (conversion_p50), or its base_price to work that out from, or neither, when its
    child sets its price (_price_from_child); the mining stage's price is its base_price. Such stages are
    worked out down the chain (_fill_minimum): price, capex intensity, operating plants scaled so supply at the price
    meets the stage's base quantity, and pipeline pools sized by growth (_minimum_mines, _minimum_processing),
    keeping known plants and the pools other rows fill.

    Known plants may leave their capacity or cost blank. Those giving neither are left out unless operating, and so
    are closed processing plants missing either (_leave_out). In a pool that is filled (from its row or at minimum
    detail), a known plant without a capacity takes the place of one of the drawn plants, with its capacity and, if
    blank, its cost (_take_slots); a known plant with a capacity but no cost gets a cost drawn from the pool's drawn
    plants (_draw_costs). Known plants still incomplete after that take their numbers from their stage's operating
    plants (_complete_from_operating). A known plant in a timed pool whose years_in_pool was left blank gets a
    spread-out one (_spread_years). Every cell written this way is logged in `fill_log`.

    Mines get default reserves (default_reserve_life) when the chain is built.

    Args:
        model_input (ModelInput): The inputs.
        params (ModelParams): Model parameters; the residence times of the timed pools, and the pipeline and NPV
            settings of minimum-detail stages.
        seed (int, optional): Seed of the random generator. Defaults to None.
        capacity_log_sd (float, optional): Spread of plant sizes (see generate_cost_curve). Defaults to 0.5.

    Returns:
        ModelInput: The inputs with the drawn plants added to `plants`, the known plants completed, the stage numbers
        worked out for minimum-detail stages in `stages`, `stage_inputs` and `stage_summaries`, and the fill log.
    """
    rng = np.random.default_rng(seed)
    log = _rows(model_input.fill_log)
    route_rows = _rows(model_input.route_outputs)
    sector_rows = _rows(model_input.demand_sectors)
    stages = {row["stage"]: row for row in _rows(model_input.stages)}
    inputs = _rows(model_input.stage_inputs)
    outputs = _rows(model_input.stage_outputs)
    plants = _rows(model_input.plants)
    routes = {name: _routes(name, inputs, route_rows,
                            {r["output"]: float(r["yield"]) for r in outputs if r["stage"] == name}) for name in stages}
    _feed_from_outputs(log, plants, outputs, _rows(model_input.plant_outputs), routes)
    for name in dict.fromkeys(r["stage"] for r in outputs):
        rows = [r for r in outputs if r["stage"] == name]
        for row in rows:
            if _missing(row["extraction_cost"]):
                _fill(log, "stage_outputs", row, "extraction_cost", _extraction_costs(rows)[row["output"]], "default",
                      "extraction_cost_fraction x base_price")
    plants = _leave_out(log, plants, stages)
    # A plant left out takes its per-output facts with it
    kept = {(p["stage"], p["plant_name"]) for p in plants}
    facts = [r for r in _rows(model_input.plant_outputs) if (r["stage"], r["plant_name"]) in kept]
    summaries = _rows(model_input.stage_summaries)
    minimum = {r["stage"]: r for r in summaries if r["pool"] == "operating" and _missing(r["total_capacity"])}
    residence = {"developing": params.feasibility_time, "opening": params.construction_time,
                 "closed": params.closed_cooldown, "construction": params.plant_construction_time,
                 "idle": params.max_idle_years}
    market_price = {name: r["base_price"] for name, r in stages.items()}
    market_price.update({r["output"]: r["base_price"] for r in outputs})
    for row in inputs:
        parent_price = market_price.get(row["parent"])
        if _missing(row["ref_parent_price"]) and not _missing(parent_price):
            _fill(log, "stage_inputs", row, "ref_parent_price", float(parent_price), "derived", "the parent's base_price")
    drawn = []
    for row in summaries:
        name, pool = row["stage"], row["pool"]
        if name in minimum and pool == "operating":
            continue
        known = [p for p in plants if p["stage"] == name and p["pool"] == pool]
        given, slotted = _split(known)
        capacity = _residual(known, pool, float(row["total_capacity"]), name)
        if capacity <= 0:
            continue
        n = max(int(row["n_plants"]) - len(given), len(slotted), 1)
        caps, raw = generate_cost_curve(n, capacity, rng=rng, capacity_log_sd=capacity_log_sd)
        costs = _costs_at_percentiles(raw, (row["cost_p10"], row["cost_p50"], row["cost_p90"]))
        years = _years_in_pool(n, residence.get(pool, 0), rng)
        _slot_costs(slotted, costs)
        _draw_costs(log, given, costs, rng, f"stage summary: drawn from the {pool} pool's costs")
        caps, costs, extra = _take_slots(log, slotted, caps, costs, f"stage summary: a drawn {pool} plant's place",
                                         years_in_pool=years)
        kind = "mine" if stages[name]["type"] == "mining" else "plant"
        drawn += _plant_rows(name, kind, pool, caps, costs, **extra)
    prices = {name: float(r["base_price"]) for name, r in stages.items() if not _missing(r["base_price"])}
    if minimum:
        new, prices = _fill_minimum(log, model_input, stages, _parents(stages, inputs), minimum, plants + drawn, params,
                                    rng, capacity_log_sd, route_rows, sector_rows)
        drawn += new
    _complete_from_operating(log, plants, plants + drawn, stages, prices, rng, routes)
    _spread_years(log, plants, residence, rng)
    return ModelInput(**{**{f.name: getattr(model_input, f.name) for f in fields(ModelInput)},
                         "plants": _table(plants + drawn, "plants"),
                         "stages": _table(list(stages.values()), "stages"),
                         "stage_inputs": _table(inputs, "stage_inputs"),
                         "stage_summaries": _table(summaries, "stage_summaries"),
                         "stage_outputs": _table(outputs, "stage_outputs"),
                         "route_outputs": _table(route_rows, "route_outputs"),
                         "plant_outputs": _table(facts, "plant_outputs"),
                         "demand_sectors": _table(sector_rows, "demand_sectors"),
                         "fill_log": _table(log, "fill_log")})


def _complete_from_operating(log, known, plants, stages, prices, rng, routes):
    """Known plants still without a capacity or cost once the pools are filled (in pools that are never filled, such
    as proposed, idle or closed, or in pools their known plants already fill) take them from their stage's
    operating plants on the same route (any route when that one has none), known and drawn: a capacity drawn from
    theirs, and a cost drawn from theirs, except
    - a processing project not yet producing (proposed or construction): their median cost, a typical new plant's;
    - an idle plant: idle_cost_margin above its restart point at the stage's price, price / MIN_PRICE_FACTOR (the
      operating plants' median cost stands in for a stage without a price), so it stays idle until the price rises.

    Args:
        log (list): The fill log; appended to.
        known (list): The known plants' rows; changed in place.
        plants (list): Every plant row, known and drawn.
        stages (dict): {stage name: its row of the stages table}.
        prices (dict): {stage name: price} of the stages that have one.
        rng (numpy.random.Generator): The fill-in's random generator.
        routes (dict): {stage: its routes (_routes)}.

    Raises:
        ValueError: If an incomplete plant's stage has no complete operating plants.
    """
    for plant in known:
        if not (_missing(plant["capacity"]) or _missing(plant["cost"])):
            continue
        operating = [p for p in plants if p["stage"] == plant["stage"] and p["pool"] == "operating"
                     and p.get("kind", "plant") != "waste" and not _missing(p["capacity"]) and not _missing(p["cost"])]
        stage = routes[plant["stage"]]
        same = [p for p in operating if _route_of(p, stage) == _route_of(plant, stage)]
        operating = same or operating
        if not operating:
            raise ValueError(f"Plant {plant['plant_name']!r} of {plant['stage']!r} lacks a capacity or cost, and its stage "
                             "has no operating plants to take them from.")
        costs = [p["cost"] for p in operating]
        if _missing(plant["cost"]):
            if stages[plant["stage"]]["type"] == "processing" and plant["pool"] in ("proposed", "construction"):
                _fill(log, "plants", plant, "cost", float(np.median(costs)), "derived",
                      "median cost of the stage's operating plants (a typical new plant)")
            elif plant["pool"] == "idle":
                price = prices.get(plant["stage"], float(np.median(costs)))
                _fill(log, "plants", plant, "cost", price/MIN_PRICE_FACTOR*(1 + MINIMUM_FILL["idle_cost_margin"]),
                      "derived", "idle_cost_margin above the restart point at the stage's price")
            else:
                _fill(log, "plants", plant, "cost", float(rng.choice(costs)), "drawn",
                      "drawn from the stage's operating plants' costs")
        if _missing(plant["capacity"]):
            _fill(log, "plants", plant, "capacity", float(rng.choice([p["capacity"] for p in operating])), "drawn",
                  "drawn from the stage's operating plants' capacities")


def _spread_years(log, known, residence, rng):
    """Known plants in a timed pool whose years_in_pool the inputs left blank (logged as a default when read) get
    years spread uniformly over the pool's residence time, like drawn plants, instead of 0.

    Args:
        log (list): The fill log; its default entries for these cells are rewritten.
        known (list): The known plants' rows; changed in place.
        residence (dict): {pool: residence time in years}.
        rng (numpy.random.Generator): The fill-in's random generator.
    """
    defaults = {(e["stage"], e["item"]): e for e in log
                if e["sheet"] == "plants" and e["column"] == "years_in_pool" and e["status"] == "default"}
    for plant in known:
        entry = defaults.get((plant["stage"], plant["plant_name"]))
        if entry is not None and residence.get(plant["pool"], 0) > 1:
            plant["years_in_pool"] = int(_years_in_pool(1, residence[plant["pool"]], rng)[0])
            entry.update(value=plant["years_in_pool"], status="drawn",
                         rule="spread uniformly over the pool's residence time")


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

    Checks: the stages and their stage inputs form one connected chain with at least one root and no loop of
    parents, mining stages only at roots, each parent listed once per stage with an intensity of 0 or more, routes
    given on every input row of a stage or on none, with route outputs and plant routes naming real routes, and
    every stage has a positive eta; plants and stage summaries name real stages, pools and kinds, with positive costs (a stage
    summary given at minimum detail needs only a plant count, and a typical conversion cost for processing),
    non-negative capacities (positive except for waste streams), positive mine grades, and non-negative
    capex and reserves; every sector's material_cost_share is above 0 and at most 1; every leaf has a
    sector drawing from it, every stage with sectors has a base_price, every sector draws from at least
    one stage, and sectors,
    stages, recycling targets and technologies referred to exist; every mining stage has operating mines
    and a capex_intensity (unless every mine gives its own capex); every processing stage has a
    capex_intensity; co-product stages' outputs have unique names and positive yields, and their plant outputs
    name real plants and outputs; every market (a stage, or an output of a co-product stage) has a sector or
    stage buying from it; parameters are ModelParams fields, with whole numbers for the integer ones; and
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
    outputs = _rows(model_input.stage_outputs)
    for i, row in enumerate(outputs):
        if row["stage"] not in names or names[row["stage"]]["type"] != "processing":
            raise ValueError(f"{_cell('stage_outputs', i, 'stage')}: {row['stage']!r} is not a processing stage.")
        if _missing(row["output"]) or row["output"] in names or sum(r["output"] == row["output"] for r in outputs) > 1:
            raise ValueError(f"{_cell('stage_outputs', i, 'output')}: output names must be given, unique, and differ "
                             "from stage names.")
        if _missing(row["yield"]) or row["yield"] <= 0:
            raise ValueError(f"{_cell('stage_outputs', i, 'yield')}: must be given and positive.")
    markets = _markets(names, outputs)
    units = {m: names[m]["quantity_unit"] for m in markets if m in names}
    units.update({row["output"]: row["quantity_unit"] for row in outputs})
    inputs = _rows(model_input.stage_inputs)
    listed = set()
    for i, row in enumerate(inputs):
        if row["stage"] not in names:
            raise ValueError(f"{_cell('stage_inputs', i, 'stage')}: {row['stage']!r} is not a stage.")
        if row["parent"] not in markets:
            raise ValueError(f"{_cell('stage_inputs', i, 'parent')}: {row['parent']!r} is not a stage or an output.")
        if (row["stage"], row["parent"]) in listed:
            raise ValueError(f"{_cell('stage_inputs', i, 'parent')}: {row['stage']!r} already lists {row['parent']!r}.")
        listed.add((row["stage"], row["parent"]))
        if names[row["stage"]]["type"] == "mining":
            raise ValueError(f"{_cell('stage_inputs', i, 'stage')}: mining stage {row['stage']!r} must be a root.")
        if _missing(row["intensity"]) or row["intensity"] < 0:
            raise ValueError(f"{_cell('stage_inputs', i, 'intensity')}: must be given and not negative.")
        if not _missing(row["intensity_unit"]):
            expected = f"{units[row['parent']]}/{names[row['stage']]['quantity_unit']}"
            if _unit(row["intensity_unit"]) != _unit(expected):
                raise ValueError(f"{_cell('stage_inputs', i, 'intensity_unit')}: {row['intensity_unit']!r} should read {expected!r}.")
    parents = _parents(names, inputs)
    if not any(not ps for ps in parents.values()):
        raise ValueError("Stages: the chain needs a root stage (one with no row in Stage inputs).")
    looped = [name for name in names if name not in _top_down(parents, markets)]
    if looped:
        raise ValueError(f"Stage inputs: the parents of {looped} form a loop.")
    reached, stack = set(), [next(iter(names))]
    while stack:
        name = stack.pop()
        if name not in reached:
            reached.add(name)
            stack += [markets[p] for p in parents[name]] + [c for c, ps in parents.items()
                                                            if any(markets[p] == name for p in ps)]
    if len(reached) < len(names):
        raise ValueError(f"Stage inputs: stages {[n for n in names if n not in reached]} are not linked to "
                         f"{next(iter(names))!r}; the stages must form one chain.")
    routes = {}
    for name in names:
        own = [r["route"] for r in inputs if r["stage"] == name]
        if any(_missing(r) for r in own) and not all(_missing(r) for r in own):
            raise ValueError(f"Stage inputs: give a route on every row of {name!r} or on none.")
        routes[name] = set() if all(_missing(r) for r in own) else set(own)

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
                if row["kind"] == "waste" and row["pool"] != "operating":
                    raise ValueError(f"{_cell(sheet, i, 'pool', rows)}: a waste stream can only be operating.")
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
        if row["stage"] not in markets:
            raise ValueError(f"{_cell('sector_intensities', i, 'stage')}: {row['stage']!r} is not a stage or an output.")
        if not _missing(row["recycling_target"]) and row["recycling_target"] not in names:
            raise ValueError(f"{_cell('sector_intensities', i, 'recycling_target')}: {row['recycling_target']!r} is not a stage.")
        if not _missing(row["intensity_unit"]):
            expected = f"{units[row['stage']]}/{sector_rows[row['sector']]['volume_unit']}"
            if _unit(row["intensity_unit"]) != _unit(expected):
                raise ValueError(f"{_cell('sector_intensities', i, 'intensity_unit')}: {row['intensity_unit']!r} should read {expected!r}.")
    for i, row in enumerate(sectors):
        if not any(d["sector"] == row["sector"] for d in draws):
            raise ValueError(f"{_cell('demand_sectors', i, 'sector')}: {row['sector']!r} draws from no stage (Sector intensities).")

    drawn = {d["stage"] for d in draws}
    for market, stage in markets.items():
        if market not in drawn and not any(market in ps for ps in parents.values()):
            where = (_cell('stages', list(names).index(stage), 'stage') if market == stage
                     else _cell('stage_outputs', [r["output"] for r in outputs].index(market), 'output'))
            what = f"leaf stage {market!r}" if market == stage else f"output {market!r} of {stage!r}"
            raise ValueError(f"{where}: {what} has no sector drawing from it.")
    for i, row in enumerate(outputs):
        if row["output"] in drawn and _missing(row["base_price"]):
            raise ValueError(f"{_cell('stage_outputs', i, 'base_price')}: sectors draw from {row['output']!r}, so it "
                             "needs a base_price.")
    for i, row in enumerate(plants):
        if not _missing(row.get("route")) and row["route"] not in routes[row["stage"]]:
            raise ValueError(f"{_cell('plants', i, 'route', plants)}: {row['route']!r} is not a route of "
                             f"{row['stage']!r} (Stage inputs).")
    by_plant = {(p["stage"], p["plant_name"]): p for p in plants}
    stage_outputs = {}
    for row in outputs:
        stage_outputs.setdefault(row["stage"], []).append(row["output"])
    for i, row in enumerate(_rows(model_input.plant_outputs)):
        if (row["stage"], row["plant_name"]) not in by_plant or row["stage"] not in stage_outputs:
            raise ValueError(f"{_cell('plant_outputs', i, 'plant_name')}: {row['plant_name']!r} is not a plant of a "
                             f"co-product stage {row['stage']!r}.")
        if row["output"] not in stage_outputs[row["stage"]]:
            raise ValueError(f"{_cell('plant_outputs', i, 'output')}: {row['output']!r} is not an output of {row['stage']!r}.")
        for column in ("capacity", "extraction_cost", "yield"):
            if not _missing(row[column]) and row[column] < 0:
                raise ValueError(f"{_cell('plant_outputs', i, column)}: must not be negative.")
    for i, row in enumerate(_rows(model_input.route_outputs)):
        if row["route"] not in routes.get(row["stage"], set()):
            raise ValueError(f"{_cell('route_outputs', i, 'route')}: {row['route']!r} is not a route of "
                             f"{row['stage']!r} (Stage inputs).")
        if row["output"] not in stage_outputs.get(row["stage"], []):
            raise ValueError(f"{_cell('route_outputs', i, 'output')}: {row['output']!r} is not an output of {row['stage']!r}.")
        if _missing(row["yield"]) or row["yield"] < 0:
            raise ValueError(f"{_cell('route_outputs', i, 'yield')}: must be given (or worked out by the fill-in) and "
                             "not negative.")
    for i, row in enumerate(stages):
        name = row["stage"]
        if name in drawn and _missing(row["base_price"]):
            raise ValueError(f"{_cell('stages', i, 'base_price')}: sectors draw from {name!r}, so it needs a base_price.")
        if name in stage_outputs and any(p["stage"] == name and p["kind"] == "waste" for p in plants):
            raise ValueError(f"{_cell('stages', i, 'stage')}: co-product stage {name!r} can't have waste streams.")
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
        if kinds[row["name"]] is int and not _missing(row["value"]) and _cast(row["value"], float) != int(_cast(row["value"], float)):
            raise ValueError(f"{_cell('parameters', i, 'value')}: {row['name']} must be a whole number, got {row['value']!r}.")


def _cast(value, kind):
    """A parameters-table value as the ModelParams field's type. A workbook can turn a numeric 0 or 1 into the text
    False or True (the column mixes types), so those are read as 0 and 1."""
    if isinstance(value, str) and value.strip().lower() in ("true", "false"):
        value = value.strip().lower() == "true"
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
    their operating plants quoted at the ref_parent_price of each parent (a SupplyCurve for a root), and
    co-product stages (with Stage outputs rows) a CoProductCurve of CoProductPlants, with their Plant outputs.
    On a stage with routes each plant buys its route's inputs, with its route's yields (Route outputs). Plants in
    other pools keep their total cost at those prices, converted to conversion cost. Each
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
    outputs = _rows(model_input.stage_outputs)
    markets = _markets(stages, outputs)
    children = {name: [c for c, ps in parents.items() if any(markets[p] == name for p in ps)] for name in stages}
    yields, extraction = {}, {}
    for row in outputs:
        yields.setdefault(row["stage"], {})[row["output"]] = float(row["yield"])
    for name in yields:
        extraction[name] = _extraction_costs([r for r in outputs if r["stage"] == name])
    facts = {}
    for row in _rows(model_input.plant_outputs):
        facts.setdefault((row["stage"], row["plant_name"]), []).append(row)
    inputs = _rows(model_input.stage_inputs)
    route_rows = _rows(model_input.route_outputs)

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
            recycling_targets=targets or None, history_growth=_value(row["history_growth"]),
            eta=float(row["eta"])))

    built = {}

    def build(name):
        if name in built:
            return built[name]
        row = stages[name]
        own = [m for m, stage in markets.items() if stage == name]
        drawing = [sector for sector in sectors if any(m in sector.I0 for m in own)]
        base = ({r["output"]: _value(r["base_price"]) for r in outputs if r["stage"] == name} if name in yields
                else _value(row["base_price"]))
        demand = CompositeDemand([build(child) for child in children[name]] + drawing, base_price=base)

        pools = {}
        mining = row["type"] == "mining"
        routes = _routes(name, inputs, route_rows, yields.get(name))
        several = None not in routes
        intensities = routes[next(iter(routes))]["intensities"]
        refs = {parent: float(_value(r["ref_parent_price"], 0.0)) for parent, r in parents[name].items()}
        for p in (p for p in plants if p["stage"] == name):
            route = _route_of(p, routes)
            own_intensities = routes[route]["intensities"]
            input_cost = sum(I*refs[parent] for parent, I in own_intensities.items())
            # Operating plants without routes take the curve's intensities, the others their route's
            given = dict(own_intensities) if several or p["pool"] != "operating" else None
            if mining:
                plant = Mine(capacity=p["capacity"], cost=p["cost"], grade=p["grade"],
                             reserves=_value(p["reserves"]), capex=_value(p["capex"]),
                             years_in_pool=int(p["years_in_pool"]), synthetic=bool(p["synthetic"]),
                             name=_value(p["plant_name"]))
            elif p["kind"] == "waste":
                plant = WasteStream(capacity=p["capacity"], cost=p["cost"], capacity_ratio=p["capacity_ratio"],
                                    source=_value(p["source"]), mode=_value(p["mode"], "flow"),
                                    name=_value(p["plant_name"]))
            elif name in yields:
                rows = facts.get((name, p["plant_name"]), [])
                own_yields = {r["output"]: float(r["yield"]) for r in rows if not _missing(r["yield"])}
                plant = CoProductPlant(
                    p["capacity"], p["cost"] - (input_cost if p["pool"] != "operating" else 0.0),
                    yields={**routes[route]["yields"], **own_yields},
                    extraction_costs={**extraction[name], **{r["output"]: float(r["extraction_cost"]) for r in rows
                                                             if not _missing(r["extraction_cost"])}},
                    output_capacities={r["output"]: float(r["capacity"]) for r in rows if not _missing(r["capacity"])},
                    intensities=given, capex=_value(p["capex"]), years_in_pool=int(p["years_in_pool"]),
                    synthetic=bool(p["synthetic"]), name=_value(p["plant_name"]), route=route)
            elif p["pool"] == "operating":
                plant = SupplyPlant(p["capacity"], p["cost"], intensities=given, capex=_value(p["capex"]),
                                    years_in_pool=int(p["years_in_pool"]), synthetic=bool(p["synthetic"]),
                                    name=_value(p["plant_name"]), route=route)
            else:
                plant = SupplyPlant(p["capacity"], p["cost"] - input_cost, intensities=given,
                                    capex=_value(p["capex"]), years_in_pool=int(p["years_in_pool"]),
                                    synthetic=bool(p["synthetic"]), name=_value(p["plant_name"]), route=route)
            pools.setdefault(p["pool"], []).append(plant)

        operating = pools.pop("operating", [])
        eta = float(row["eta"])
        if mining:
            built[name] = MiningStage(SupplyCurve(operating, eta=eta), demand, name=name,
                                      capex_intensity=_value(row["capex_intensity"]), pools=pools)
        else:
            if name in yields:
                supply = CoProductCurve(operating, yields[name], extraction[name], intensities, refs, eta=eta,
                                        routes=routes if several else None)
            elif intensities:
                supply = SupplyCurve2D(operating, intensities, refs, eta=eta, routes=routes if several else None)
            else:
                supply = SupplyCurve(operating, eta=eta)
            built[name] = ProcessingStage(supply, demand, name=name, capex_intensity=float(row["capex_intensity"]),
                                          pools=pools)
            responses = {parent: (float(r["price_response"]), refs[parent]) for parent, r in parents[name].items()
                         if float(_value(r["price_response"], 0.0)) and refs[parent] > 0}
            if responses:
                built[name].price_responses = responses
                for plant in list(supply.plants) + [p for pool in pools.values() for p in pool]:
                    plant.price_responses = dict(responses)
                supply.refresh()
        return built[name]

    return SupplyChain([build(name) for name, ps in parents.items() if not ps], params=params)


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
        for table in ("stages", "stage_inputs", "stage_outputs"):
            frame(tables[table], SHEETS[table]).to_excel(writer, sheet_name=TITLES[table][0], index=False)
        sheets = ([(_plant_sheet_name(stage), kind, stage) for stage, kind in stage_types.items()] if stage_types else
                  [(f"{PLANTS_PREFIX}<{kind} stage>", kind, None) for kind in PLANT_SHEET_COLUMNS])
        for name, kind, stage in sheets:
            rows = plants["stage"] == stage
            frame({column: plants[column][rows] for column in plants}, PLANT_SHEET_COLUMNS[kind]).to_excel(
                writer, sheet_name=name, index=False)
        for table in ("plant_outputs", "route_outputs", "stage_summaries", "demand_sectors", "sector_intensities",
                      "recycling_technologies", "parameters", "fill_log"):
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


def _rows_from_frame(frame, title, sheet, columns, defaulted):
    """The rows of a sheet read by pandas: blank cells take the column's default, and each column takes
    the type of its default (text, number, whole number or true/false). Each blank cell given a default that
    is not itself blank is listed in `defaulted` as (sheet, row, column), so the fill-in can log it."""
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
                if not _missing(default):
                    defaulted.append((sheet, row, column))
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


def load_inputs(path, params=None, seed=None, fill=True):
    """Read an input workbook into ModelInput tables, fill the pools that Stage summaries describes
    (fill_from_summaries), and validate the result (validate_inputs).

    Missing sheets are empty, and empty plant sheets are ignored; a sheet with an unknown name or an
    unknown column raises. Blank cells take their column's default, and each one that gets a value is logged
    in the fill log. Each "Plants - <stage>" sheet becomes that stage's rows of the plants table
    (kind "mine" on a mining stage, "plant" where a processing stage's kind is blank).

    Args:
        path (str or Path): The .xlsx file.
        params (ModelParams, optional): Parameters for the stage-summary fill. Defaults to the workbook's
            Parameters sheet.
        seed (int, optional): Seed of the stage-summary fill. Defaults to None.
        fill (bool, optional): Fill and validate the tables. False returns them as read (blank cells at their
            column defaults, logged), e.g. to change some before filling them with fill_from_summaries. Defaults
            to True.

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

    defaulted = []
    tables = {table: _table(_rows_from_frame(frames[title], title, table, SHEETS[table], defaulted)
                            if title in frames else [], table)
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
        for row in _rows_from_frame(frame.dropna(how="all"), name, "plants", PLANT_SHEET_COLUMNS[kind], defaulted):
            row["stage"] = stage
            row["kind"] = "mine" if kind == "mining" else (row["kind"] or "plant")
            plants.append(row)
    log = _rows(tables["fill_log"])
    for sheet, row, column in defaulted:
        _fill(log, sheet, row, column, row[column], "default", "the column's default (Definitions)")
    tables["fill_log"] = _table(log, "fill_log")
    model_input = ModelInput(plants=_table(plants, "plants"), **tables)
    if not fill:
        return model_input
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
