"""Synthetic test worlds: complete inputs made up for testing the model, and what a data-poor mineral would give of
them.

Nothing here is part of the model. ``generate_inputs`` stands in for a world whose every number is known, and
``hide`` cuts such a world down to the aggregates real data usually offers; the model's fill-in
(``data.fill_from_summaries`` and the defaults applied when a chain is built) then rebuilds the rest. Tests of
the model, including the review loop's, use these functions, so they must not change with the model.
"""
import warnings

import numpy as np
from scipy.optimize import brentq

from .data import (
    MIN_GENERATED_COST_FRACTION, ModelInput, _known_capacity, _missing, _parameter_rows, _plant_rows, _residual,
    _rows, _table, _years_in_pool, SHEETS, NAN,
)
from .supply_chain_stages import Mine, SupplyPlant, default_grade_fn, mine_npv, plant_npv
from .utils import generate_cost_curve, plant_quantities

# Highest starting cost of a generated plant, as a multiple of its stage's base price. Below
# 1 / MIN_PRICE_FACTOR, so even the dearest plant still supplies part of its capacity at the base price.
MAX_GENERATED_COST_FACTOR = 1.2


def hide(model_input, keep_share=0.0, minimum=(), cost_error=0.0, count_error=1.0, production_error=0.0, seed=None):
    """What a data-poor mineral would give of a complete world: known large plants, a stage-summary row per pool
    for the rest, and some stages at minimum detail only, with the errors such aggregates carry.

    For each (stage, pool) of mines and processing plants, the largest plants holding up to the stage's keep share
    of the pool's capacity stay in the plants table as known plants, without their reserves and years in the pool
    (rarely published), so the fill-in's defaults apply to them. The others are replaced by one
    ``stage_summaries`` row: the pool's total capacity, its number of plants (known plants included, as
    ``fill_from_summaries`` expects) and the P10, P50 and P90 cost of the hidden plants, by plant count.

    A stage in ``minimum`` keeps no plants and no pool rows. Its one operating row gives only the number of
    operating plants and, for a processing stage, their median conversion cost (``conversion_p50``: total cost less
    intensity x ``ref_parent_price``); the stage's ``capex_intensity`` is blanked, and so are a processing stage's
    ``base_price`` and ``ref_parent_price``, while the mining stage keeps (or is given) its price as ``base_price``.

    The costs of a row are scaled together by a factor drawn uniformly within ``cost_error`` of 1, and the number
    of plants by a factor drawn log-uniformly between ``1/count_error`` and ``count_error`` (at least one plant
    besides the known ones); total capacities are given exactly. Each stage's observed ``production`` stays, scaled
    by a factor drawn uniformly within ``production_error`` of 1 (drawn after the other errors, so it leaves them
    unchanged). Waste streams and every other table stay as given.

    Args:
        model_input (ModelInput): A complete world, e.g. from ``generate_inputs``.
        keep_share (float or dict, optional): Share of each pool's capacity, from the largest plant down, kept as
            known plants (a plant is kept if the capacity before it is below the share). A dict gives it by stage
            name or by stage type ("mining", "processing"), the name first; stages it doesn't name keep none.
            Defaults to 0: all hidden.
        minimum (iterable or str, optional): Stages given at minimum detail, by name, by type, or "middle" for every
            processing stage that feeds another stage; a single string is one item. Defaults to none.
        cost_error (float, optional): Largest relative error of a row's costs. Defaults to 0.
        count_error (float, optional): Largest factor by which a row's number of plants is off. Defaults to 1.
        production_error (float, optional): Largest relative error of a stage's observed production. Defaults to 0.
        seed (int, optional): Seed of the errors' random draws. Defaults to None.

    Returns:
        ModelInput: The world cut down, ready for ``fill_from_summaries``.
    """
    rng = np.random.default_rng(seed)
    if isinstance(minimum, str):
        minimum = (minimum,)
    stages = {row["stage"]: dict(row) for row in _rows(model_input.stages)}
    feeds = {row["parent"] for row in stages.values() if not _missing(row["parent"])}
    at_minimum = {name for name, row in stages.items()
                  if name in minimum or row["type"] in minimum or ("middle" in minimum and row["type"] == "processing"
                                                                    and name in feeds)}

    def share(stage):
        if not isinstance(keep_share, dict):
            return keep_share
        return keep_share.get(stage, keep_share.get(stages[stage]["type"], 0.0))

    def cost_factor():
        return rng.uniform(1 - cost_error, 1 + cost_error)

    def count(n):
        return max(1, int(round(n*np.exp(rng.uniform(-np.log(count_error), np.log(count_error))))))

    plants = _rows(model_input.plants)
    kept, summaries = [], []
    pools = dict.fromkeys((p["stage"], p["pool"]) for p in plants if p["kind"] != "waste")
    for stage, pool in pools:
        members = sorted((p for p in plants if p["stage"] == stage and p["pool"] == pool and p["kind"] != "waste"),
                         key=lambda p: -p["capacity"])
        if stage in at_minimum:
            if pool == "operating":
                row = stages[stage]
                conversion = NAN
                if row["type"] == "processing":
                    input_cost = float(row["intensity"])*float(row["ref_parent_price"]) if not _missing(row["parent"]) else 0.0
                    conversion = float(np.median([p["cost"] - input_cost for p in members]))*cost_factor()
                summaries.append({"stage": stage, "pool": "operating", "total_capacity": NAN, "n_plants": count(len(members)),
                                  "cost_p10": NAN, "cost_p50": NAN, "cost_p90": NAN, "conversion_p50": conversion})
            continue
        total = sum(p["capacity"] for p in members)
        before = np.cumsum([0.0] + [p["capacity"] for p in members])[:-1]
        known = [{**p, "reserves": NAN, "years_in_pool": 0} for p, b in zip(members, before) if b < share(stage)*total]
        hidden = members[len(known):]
        kept += known
        if hidden:
            costs = np.percentile([p["cost"] for p in hidden], [10, 50, 90])*cost_factor()
            summaries.append({"stage": stage, "pool": pool, "total_capacity": total, "n_plants": len(known) + count(len(hidden)),
                              "cost_p10": costs[0], "cost_p50": costs[1], "cost_p90": costs[2], "conversion_p50": NAN})
    kept += [p for p in plants if p["kind"] == "waste"]
    # The price a minimum-detail stage's costs are quoted at is given as its parent's base_price (and the mining
    # stage's own price as its base_price), before the stage's own numbers are blanked
    for name in at_minimum:
        row = stages[name]
        quoted = [r for r in stages.values() if r["parent"] == name and not _missing(r["ref_parent_price"])]
        if row["type"] == "mining" and _missing(row["base_price"]) and quoted:
            row["base_price"] = quoted[0]["ref_parent_price"]
        if not _missing(row["parent"]) and _missing(stages[row["parent"]]["base_price"]):
            stages[row["parent"]]["base_price"] = row["ref_parent_price"]
    for name in at_minimum:
        row = stages[name]
        if row["type"] == "mining":
            row["capex_intensity"] = NAN
        else:
            row.update(base_price=NAN, ref_parent_price=NAN, capex_intensity=NAN)
    if production_error:
        for row in stages.values():
            if not _missing(row.get("production")):
                row["production"] = float(row["production"])*rng.uniform(1 - production_error, 1 + production_error)
    tables = {name: getattr(model_input, name) for name in model_input.__dataclass_fields__}
    tables.update(stages=_table(list(stages.values()), "stages"), plants=_table(kept, "plants"),
                  stage_summaries=_table(summaries, "stage_summaries"))
    return ModelInput(**tables)


def generate_inputs(topology, targets, params, known_plants=None, seed=None, *, cost_curve_steepness=2.0,
                    p90_margin=0.2, max_cost_margin=0.02, share_above_price=0.05, reserve_life_range=(15, 40),
                    incentive_cost_spread=1.5,
                    resource_years=300, resource_cost_max_factor=3, capex_price_ratio=1.4,
                    processing_cost_steepness=1.5, plant_capex_conversion_ratio=3.0, capacity_log_sd=0.5):
    """Synthetic model inputs that start close to a steady state.

    Steps: base quantities bottom-up from the sectors' first-year draws; base prices top-down (the
    mining price p0, then each processing stage at its template plant's break-even); operating plants
    drawn to the cost calibration targets and scaled so that supply at the base prices equals the base
    quantities; then the mine pipeline pools sized by the yearly flow of new capacity the stage needs,
    and the processing construction pools by demand growth. Known plants are placed first, and only
    the residual capacity of each (stage, pool) is generated.

    Args:
        topology (list): One dict per stage, with the `stages` columns: "stage", "type" ("mining" or
            "processing"), "parent" (None or "" for the root), "intensity" (processing), "eta",
            "quantity_unit" and "price_unit". A mining stage must be the root.
        targets (dict): "p0": the mining stage's base price; "conversion_cost": {processing stage:
            typical (median) conversion cost}; "n_plants": {stage: number of operating plants};
            "sectors": a list of sector dicts with the `demand_sectors` columns (at least "sector", "V0",
            "cagr" and "elasticity"), plus "intensities": {stage: I0} and optionally
            "recycling_targets": {stage: target stage}. Every leaf stage needs a sector drawing from it.
        params (ModelParams): Model parameters; the pipeline sizes, NPVs and growth rates use them, and
            they fill the parameters table.
        known_plants (dict, optional): A plants table of plants that exist in the data. They are kept
            as given, and generation fills only what they leave missing. Defaults to None.
        seed (int, optional): Seed of the one random generator used throughout. Defaults to None.
        cost_curve_steepness (float, optional): P90 / P25 ratio of operating and incentive mine costs.
        p90_margin (float, optional): The P90 operating mine cost is p0 * (1 - p90_margin).
        max_cost_margin (float, optional): Every existing plant outside the costliest share_above_price
            has a total cost of at most (1 - max_cost_margin) times its stage's base price.
        share_above_price (float, optional): Share of each stage's generated operating capacity that
            starts above the base price, with costs spread evenly from the base price up to
            MAX_GENERATED_COST_FACTOR times it (the costliest plants of the drawn curve).
        reserve_life_range (tuple, optional): Range of the uniform draw of full reserves, in years of
            capacity.
        incentive_cost_spread (float, optional): Incentive (and developing) mine costs are capped at
            incentive_cost_spread * c*, where c* is the break-even mine cost.
        resource_years (float, optional): Total resource-pool reserves, in years of base production.
        resource_cost_max_factor (float, optional): Resource mine costs spread from c* up to
            resource_cost_max_factor * c*.
        capex_price_ratio (float, optional): Mining capex_intensity = capex_price_ratio * p0.
        processing_cost_steepness (float, optional): P90 / P25 ratio of processing conversion costs.
        plant_capex_conversion_ratio (float, optional): Processing capex_intensity =
            plant_capex_conversion_ratio * median conversion cost.
        capacity_log_sd (float, optional): Standard deviation of log plant capacity, for every pool
            (see generate_cost_curve). The copper fit's own is about 2.15; the default 0.5 keeps the
            largest of ~100 plants at a few percent of the stage. Pass None for the copper fit.

    Returns:
        ModelInput: The generated tables.

    Raises:
        ValueError: If the topology isn't a single tree with a mining root (when it has a mining
            stage), if a leaf has no sector drawing from it, or if incentive_ratio is too small to hold
            the development pipeline.
    """
    rng = np.random.default_rng(seed)
    specs = {spec["stage"]: dict(spec) for spec in topology}
    known = _rows(known_plants) if known_plants is not None else []
    sectors = list(targets["sectors"])

    # Tree structure, top-down order
    children = {name: [] for name in specs}
    roots = []
    for name, spec in specs.items():
        parent = spec.get("parent") or ""
        spec["parent"] = parent
        if parent:
            children[parent].append(name)
        else:
            roots.append(name)
    if len(roots) != 1:
        raise ValueError(f"The topology needs exactly one root stage; found {roots}.")
    for name, spec in specs.items():
        if spec["type"] == "mining" and spec["parent"]:
            raise ValueError(f"Mining stage {name!r} has a parent; a mining stage must be the root.")
    order = [roots[0]]
    for name in order:
        order.extend(children[name])

    # 1. Base quantities and demand growth, bottom-up: child stages' draws plus sectors' first-year draws
    q0, growth = {}, {}
    for name in reversed(order):
        flows = [(specs[c]["intensity"]*q0[c], growth[c]) for c in children[name]]
        flows += [(s["V0"]*s["intensities"][name], s.get("cagr", 0.0)) for s in sectors if name in s["intensities"]]
        if not flows:
            raise ValueError(f"Leaf stage {name!r} has no sector drawing from it.")
        q0[name] = float(sum(f for f, _ in flows))
        growth[name] = float(sum(f*g for f, g in flows)/q0[name])

    # 2-8. Prices top-down, then each stage's plants
    price, capex_intensity, plant_rows = {}, {}, []
    knobs = dict(cost_curve_steepness=cost_curve_steepness, p90_margin=p90_margin, max_cost_margin=max_cost_margin,
                 share_above_price=share_above_price,
                 reserve_life_range=reserve_life_range, incentive_cost_spread=incentive_cost_spread,
                 resource_years=resource_years, resource_cost_max_factor=resource_cost_max_factor,
                 processing_cost_steepness=processing_cost_steepness,
                 plant_capex_conversion_ratio=plant_capex_conversion_ratio, capacity_log_sd=capacity_log_sd)
    for name in order:
        spec = specs[name]
        parent_price = price[spec["parent"]] if spec["parent"] else 0.0
        known_here = [row for row in known if row["stage"] == name]
        if spec["type"] == "mining":
            price[name] = targets["p0"]
            capex_intensity[name] = capex_price_ratio*targets["p0"]
            plant_rows += _generate_mines(name, spec, q0[name], growth[name], targets["p0"], capex_intensity[name],
                                          targets["n_plants"][name], known_here, params, rng, **knobs)
        else:
            rows, price[name], capex_intensity[name] = _generate_processing(
                name, spec, q0[name], growth[name], parent_price, targets["conversion_cost"][name],
                targets["n_plants"][name], known_here, params, rng, **knobs)
            plant_rows += rows

    drawn = {stage for s in sectors for stage in s["intensities"]}
    stage_rows = []
    for name in order:
        spec = specs[name]
        parent = spec["parent"]
        stage_rows.append({
            **{column: spec[column] for column in SHEETS["stages"] if column in spec},
            "parent": parent,
            "intensity_unit": (f"{specs[parent].get('quantity_unit', '')}/{spec.get('quantity_unit', '')}"
                               if parent else ""),
            "ref_parent_price": price[parent] if parent else NAN,
            "capex_intensity": capex_intensity[name],
            "base_price": price[name] if name in drawn else NAN,
            "production": q0[name],   # supply at the base prices equals the base quantity
        })

    sector_rows = [{k: v for k, v in s.items() if k not in ("intensities", "recycling_targets")} for s in sectors]
    intensity_rows = [{"sector": s["sector"], "stage": stage, "I0": I0,
                       "recycling_target": s.get("recycling_targets", {}).get(stage, "")}
                      for s in sectors for stage, I0 in s["intensities"].items()]
    return ModelInput(stages=_table(stage_rows, "stages"), plants=_table(plant_rows, "plants"),
                      demand_sectors=_table(sector_rows, "demand_sectors"),
                      sector_intensities=_table(intensity_rows, "sector_intensities"),
                      parameters=_table(_parameter_rows(params), "parameters"))


def _cap_costs(costs, capacities, price, share_above_price, max_cost_margin):
    """Starting costs of a stage's operating plants, relative to its base price.

    The costliest share_above_price of capacity (every plant whose capacity starts past that share,
    taken cheapest first) gets costs spread evenly, by rank, from just above the price to
    MAX_GENERATED_COST_FACTOR * price. Every other plant is capped at (1 - max_cost_margin) * price.

    Args:
        costs (array): Drawn total costs.
        capacities (array): The plants' capacities (any scale).
        price (float): The stage's base price.
        share_above_price (float): Share of capacity that starts above the price.
        max_cost_margin (float): Margin below the price of every other plant's cost cap.

    Returns:
        array: The costs, in the plants' original order.
    """
    order = np.argsort(costs)
    before = (np.cumsum(capacities[order]) - capacities[order])/capacities.sum()
    tail = order[before >= 1 - share_above_price]
    capped = np.minimum(costs, (1 - max_cost_margin)*price)
    capped[tail] = price*np.linspace(1.0, MAX_GENERATED_COST_FACTOR, len(tail) + 1)[1:]
    return capped


def _n_plants(capacity, reference_count, reference_capacity):
    """Number of plants for a pool: the same average size as the reference pool, at least one if the
    pool has any capacity."""
    if capacity <= 0:
        return 0
    return max(1, int(round(reference_count*capacity/reference_capacity)))


def _place_below(costs, capacities, boundary, capacity_below):
    """Scale costs so that the cheapest `capacity_below` of capacity costs less than `boundary`.

    The boundary falls between two plants (at the geometric mean of their scaled costs), never on one,
    so no plant sits exactly at it. If capacity_below is less than the cheapest plant's capacity, the
    cheapest plant ends up 5% above the boundary.
    """
    order = np.argsort(costs)
    cum = np.cumsum(capacities[order])
    k = int(np.sum(cum <= capacity_below*(1 + 1e-9)))
    if k == 0:
        reference = costs[order[0]]/1.05
    elif k == len(costs):
        reference = costs[order[-1]]*1.05
    else:
        reference = np.sqrt(costs[order[k - 1]]*costs[order[k]])
    return costs*boundary/reference


def _generate_mines(name, spec, q0, growth, p0, capex_intensity, n_operating, known, params, rng, *,
                    cost_curve_steepness, p90_margin, max_cost_margin, share_above_price, reserve_life_range,
                    incentive_cost_spread,
                    resource_years, resource_cost_max_factor, capacity_log_sd, **_):
    """Rows of every mine of a mining stage, pool by pool (steps 3-7 of generate_inputs)."""
    eta = spec["eta"]
    low_life, high_life = reserve_life_range
    floor = MIN_GENERATED_COST_FRACTION*p0

    def lives(n):
        return rng.uniform(low_life, high_life, n)

    # 3. Operating: costs to the calibration targets, capacities scaled so supply(p0) = q0
    p90 = p0*(1 - p90_margin)
    capacities, costs = generate_cost_curve(n_operating, 1.0, rng=rng, capacity_log_sd=capacity_log_sd,
                                            cost_quantiles=((25, p90/cost_curve_steepness), (90, p90)))
    costs = _cap_costs(np.maximum(costs, floor), capacities, p0, share_above_price, max_cost_margin)

    # 4. Reserves: operating mines start partly depleted, spread evenly from nearly empty to full, as in
    # a pool that has been replaced at a steady rate, so exhaustion runs at that rate from the first year.
    # Remaining reserves are in years of capacity, so a mine with under a year left supplies only that.
    operating_lives = lives(n_operating)
    remaining_years = operating_lives*rng.uniform(0.0, 1.0, n_operating)

    known_operating = [row for row in known if row["pool"] == "operating"]
    known_supply = sum(float(plant_quantities(
        p0, np.array([min(row["capacity"], row["reserves"]) if not _missing(row["reserves"]) else row["capacity"]]),
        np.array([row["cost"]]), eta).sum()) for row in known_operating)
    unit_supply = float(plant_quantities(p0, capacities*np.minimum(remaining_years, 1.0), costs, eta).sum())
    scale = (q0 - known_supply)/unit_supply
    if scale < 0:
        warnings.warn(f"Known operating mines of {name!r} already supply more than the base quantity; "
                      "no operating mines are generated.")
        scale = 0.0
    capacities = capacities*scale
    remaining = remaining_years*capacities
    rows = [{**row, "synthetic": bool(row.get("synthetic", False))} for row in known]
    if scale > 0:
        rows += _plant_rows(name, "mine", "operating", capacities, costs, reserves=remaining)

    # 5. Pipeline pools sized by the yearly flow of new capacity
    K_operating = float(np.sum(capacities)) + _known_capacity(known, "operating")
    exhaustion = float(np.sum(capacities/operating_lives)/np.sum(capacities)) if scale > 0 else 1.0/np.mean(reserve_life_range)
    flow = q0*(params.grade_decline_rate + growth + exhaustion)
    K_opening = flow*params.construction_time
    K_developing = flow*params.feasibility_time
    K_incentive = params.incentive_ratio*K_operating - K_developing
    if K_incentive <= 0:
        raise ValueError(
            f"incentive_ratio is too small to hold the development pipeline of {name!r}: it must exceed "
            f"F * feasibility_time / K_operating = {flow:.4g} * {params.feasibility_time} / {K_operating:.4g} "
            f"= {flow*params.feasibility_time/K_operating:.4g}, but it is {params.incentive_ratio}.")

    # 6. Break-even cost c* of a new mine at a flat p0
    def npv_at(cost):
        mine = Mine(capacity=1.0, cost=cost, reserves=float(np.mean(reserve_life_range)), capex=capex_intensity)
        return mine_npv(mine, np.full(params.mine_life, p0), params, default_grade_fn)
    c_star = brentq(npv_at, 1e-6*p0, p0)

    def incentive_curve(capacity):
        """Mines with the operating curve's steepness, one year's flow of capacity below c*, capped."""
        n = _n_plants(capacity, n_operating, K_operating)
        if n == 0:
            return [], []
        caps, unit_costs = generate_cost_curve(n, capacity, rng=rng, capacity_log_sd=capacity_log_sd,
                                               cost_quantiles=((25, 1.0), (90, cost_curve_steepness)))
        unit_costs = np.maximum(unit_costs, 1e-3)
        share_below = flow/K_incentive
        placed = _place_below(unit_costs, caps, c_star, share_below*capacity)
        return caps, np.minimum(placed, incentive_cost_spread*c_star)

    for pool, target, residence in [("incentive", K_incentive, 0), ("developing", K_developing, params.feasibility_time)]:
        caps, pool_costs = incentive_curve(_residual(known, pool, target, name))
        rows += _plant_rows(name, "mine", pool, caps, pool_costs, reserves=lives(len(caps))*caps,
                            years_in_pool=_years_in_pool(len(caps), residence, rng))

    # Opening mines passed the gate: costs just below c*
    capacity = _residual(known, "opening", K_opening, name)
    n = _n_plants(capacity, n_operating, K_operating)
    if n:
        caps, _ = generate_cost_curve(n, capacity, rng=rng, capacity_log_sd=capacity_log_sd)
        rows += _plant_rows(name, "mine", "opening", caps, c_star*rng.uniform(0.9, 1.0, n),
                            reserves=lives(n)*caps, years_in_pool=_years_in_pool(n, params.construction_time, rng))

    # 7. Resource pool sized by reserves, costs from c* up
    resource_reserves = resource_years*q0 - sum(row["reserves"] if not _missing(row["reserves"])
                                                else params.default_reserve_life*row["capacity"]
                                                for row in known if row["pool"] == "resource")
    if resource_reserves > 0:
        # About as many mines per unit of reserves as the operating pool has
        n = max(1, int(round(n_operating*resource_reserves/(q0*np.mean(reserve_life_range)))))
        caps, pool_costs = generate_cost_curve(n, 1.0, rng=rng, capacity_log_sd=capacity_log_sd, cost_bounds=(c_star, resource_cost_max_factor*c_star))
        resource_lives = lives(n)
        caps = caps*resource_reserves/np.sum(caps*resource_lives)
        rows += _plant_rows(name, "mine", "resource", caps, pool_costs, reserves=resource_lives*caps)
    return rows


def _generate_processing(name, spec, q0, growth, parent_price, conversion_scale, n_operating, known, params, rng, *,
                         max_cost_margin, share_above_price, processing_cost_steepness, plant_capex_conversion_ratio,
                         capacity_log_sd, **_):
    """Rows of every plant of a processing stage, its base price and its capex intensity (step 3b, 8).

    Returns:
        tuple: (rows, base price, capex_intensity).
    """
    eta = spec["eta"]
    intensity = spec.get("intensity", 0.0) if spec["parent"] else 0.0

    # 3b. Conversion costs around the scale target; the median is the starting frontier
    capacities, conversion = generate_cost_curve(n_operating, 1.0, rng=rng, capacity_log_sd=capacity_log_sd,
                                                 cost_quantiles=((25, 1.0), (90, processing_cost_steepness)))
    conversion = np.maximum(conversion, 1e-3)*conversion_scale/np.median(np.maximum(conversion, 1e-3))
    frontier = float(np.median(conversion))
    capex_intensity = plant_capex_conversion_ratio*frontier

    # Base price: the template plant's break-even at flat prices
    life = params.plant_life

    def npv_at(price):
        template = SupplyPlant(1.0, frontier, intensity=intensity, capex=capex_intensity)
        return plant_npv(template, np.full(life, price), np.full(life, parent_price), params)[0]
    input_cost = intensity*parent_price
    base_price = brentq(npv_at, input_cost + frontier, input_cost + 20*frontier + 1e-9)

    conversion = np.maximum(conversion, MIN_GENERATED_COST_FRACTION*base_price)
    totals = _cap_costs(conversion + input_cost, capacities, base_price, share_above_price, max_cost_margin)

    # Capacities scaled so that supply at the base prices equals q0
    known_operating = [row for row in known if row["pool"] == "operating" and row.get("kind", "plant") != "waste"]
    known_supply = sum(float(plant_quantities(base_price, np.array([row["capacity"]]), np.array([row["cost"]]), eta).sum())
                       for row in known_operating)
    scale = (q0 - known_supply)/float(plant_quantities(base_price, capacities, totals, eta).sum())
    if scale < 0:
        warnings.warn(f"Known operating plants of {name!r} already supply more than the base quantity; "
                      "no operating plants are generated.")
        scale = 0.0
    capacities = capacities*scale

    rows = [{**row, "synthetic": bool(row.get("synthetic", False))} for row in known]
    if scale > 0:
        rows += _plant_rows(name, "plant", "operating", capacities, totals)

    # 8. Construction pool from base growth, at the frontier
    K_operating = float(np.sum(capacities)) + _known_capacity(known, "operating")
    capacity = _residual(known, "construction", growth*K_operating*params.plant_construction_time, name)
    if capacity > 0 and scale > 0:
        typical = float(np.median(capacities))
        n = max(1, int(round(capacity/typical)))
        rows += _plant_rows(name, "plant", "construction", np.full(n, capacity/n), np.full(n, frontier + input_cost),
                            years_in_pool=_years_in_pool(n, params.plant_construction_time, rng))
    return rows, base_price, capex_intensity
