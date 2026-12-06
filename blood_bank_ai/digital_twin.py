"""
Blood Network Digital Twin & Emergency Scenario Simulator (Feature 3).

Uses SimPy discrete-event simulation to model hospital-wise stock cohorts,
incoming blood demand requests, FEFO & compatible consumption, scheduled
replenishment, biological expiry losses, inter-hospital transfers, and
transportation delays across three comparable strategies:
1. Baseline (reactive local management, static replenishment, no transfers)
2. Forecast-Based (Feature 1 AI demand-informed proactive replenishment)
3. Optimized Redistribution (Feature 1 forecasts + Feature 2 OR-Tools transfers)

NOTE: Clearly labelled as a simulated digital-twin environment using synthetic/
demonstration logistics parameters; results represent scenario projections rather
than actual hospital clinical performance.
"""

import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import simpy

from blood_bank_ai.compatibility import RBC_COMPATIBILITY
from blood_bank_ai.demand_intelligence import BLOOD_GROUPS
from blood_bank_ai.redistribution import (
    DEMONSTRATION_HOSPITALS,
    build_demonstration_network_state,
    get_route_metrics,
)


DIGITAL_TWIN_SCENARIOS: Dict[str, Dict[str, Any]] = {
    "Sudden Accident / Trauma Surge": {
        "description": "Acute multi-vehicle trauma incident driving sharp emergency O-/O+/A+ demand spikes at affected hospitals.",
        "default_demand_increase_pct": 120,
        "default_inventory_scale_pct": 100,
        "default_affected_hospitals": 2,
        "default_disruption": "Moderate disruption",
        "default_duration_days": 10,
        "surge_groups": {"O-": 1.6, "O+": 1.4, "A+": 1.25},
        "replenish_factor": 1.0,
        "uneven_skew": False,
    },
    "Multi-Hospital Simultaneous Shortage": {
        "description": "Concurrent regional inpatient surge across multiple hospitals starting with strained blood reserves.",
        "default_demand_increase_pct": 90,
        "default_inventory_scale_pct": 70,
        "default_affected_hospitals": 4,
        "default_disruption": "No disruption",
        "default_duration_days": 14,
        "surge_groups": {},
        "replenish_factor": 0.9,
        "uneven_skew": False,
    },
    "Transportation Corridor Disruption": {
        "description": "Flooding/road closures cause severe transit delays and reduced courier capacity between hospitals.",
        "default_demand_increase_pct": 60,
        "default_inventory_scale_pct": 90,
        "default_affected_hospitals": 3,
        "default_disruption": "Severe disruption",
        "default_duration_days": 14,
        "surge_groups": {},
        "replenish_factor": 0.95,
        "uneven_skew": False,
    },
    "Sudden Reduction in Blood Availability": {
        "description": "Donor turnout drops sharply (-55% replenishment) alongside reduced starting stock across the network.",
        "default_demand_increase_pct": 40,
        "default_inventory_scale_pct": 60,
        "default_affected_hospitals": 3,
        "default_disruption": "Moderate disruption",
        "default_duration_days": 14,
        "surge_groups": {},
        "replenish_factor": 0.45,
        "uneven_skew": False,
    },
    "Uneven Inventory Distribution": {
        "description": "Surplus blood is concentrated in the Central Hub while peripheral & trauma hospitals face acute deficits.",
        "default_demand_increase_pct": 75,
        "default_inventory_scale_pct": 100,
        "default_affected_hospitals": 3,
        "default_disruption": "No disruption",
        "default_duration_days": 14,
        "surge_groups": {},
        "replenish_factor": 1.0,
        "uneven_skew": True,
    },
    "Multi-Group Broad Surge": {
        "description": "Simultaneous inpatient & surgical demand surge across multiple ABO/Rh groups (O-, O+, A+, B+, AB+).",
        "default_demand_increase_pct": 95,
        "default_inventory_scale_pct": 85,
        "default_affected_hospitals": 3,
        "default_disruption": "Moderate disruption",
        "default_duration_days": 14,
        "surge_groups": {"O-": 1.45, "O+": 1.35, "A+": 1.35, "B+": 1.30, "AB+": 1.25},
        "replenish_factor": 0.95,
        "uneven_skew": False,
    },
}

DISRUPTION_PROFILES: Dict[str, Dict[str, Any]] = {
    "No disruption": {"delay_mult": 1.0, "capacity_mult": 1.0, "route_success_prob": 1.0},
    "Moderate disruption": {"delay_mult": 2.5, "capacity_mult": 0.65, "route_success_prob": 0.90},
    "Severe disruption": {"delay_mult": 5.0, "capacity_mult": 0.30, "route_success_prob": 0.65},
}


def _init_age_cohorts(total_units: int, expiring_soon: int) -> List[int]:
    """
    Creates an age-cohort vector of length 35 (index 0 = 1 day left, index 34 = 35 days left)
    representing viable RBC/Whole Blood units for daily aging & expiry tracking.
    """
    cohorts = [0] * 35
    if total_units <= 0:
        return cohorts
    exp = min(total_units, max(0, int(expiring_soon)))
    rem = total_units - exp
    if exp > 0:
        # Spread expiring units over 1..3 days remaining
        for i in range(exp):
            cohorts[i % 3] += 1
    if rem > 0:
        aging = int(round(rem * 0.30))
        mid = int(round(rem * 0.40))
        fresh = max(0, rem - aging - mid)
        for i in range(aging):
            cohorts[3 + (i % 7)] += 1  # 4..10 days
        for i in range(mid):
            cohorts[10 + (i % 15)] += 1  # 11..25 days
        for i in range(fresh):
            cohorts[25 + (i % 10)] += 1  # 26..35 days
    return cohorts


def _consume_fefo(cohorts: List[int], qty: int) -> Tuple[int, List[int]]:
    """Consumes up to `qty` units using FEFO (shortest remaining shelf life first)."""
    taken = 0
    for idx in range(len(cohorts)):
        if taken >= qty:
            break
        avail = cohorts[idx]
        if avail > 0:
            take = min(avail, qty - taken)
            cohorts[idx] -= take
            taken += take
    return taken, cohorts


def _add_fresh_units(cohorts: List[int], qty: int, shelf_days: int = 30) -> None:
    """Adds newly collected or transferred units into the appropriate shelf-life bucket."""
    if qty <= 0:
        return
    bucket = max(0, min(len(cohorts) - 1, shelf_days - 1))
    cohorts[bucket] += int(qty)


def _age_and_expire(cohorts: List[int]) -> Tuple[int, List[int]]:
    """Advances shelf life by 1 day; index 0 units expire and are removed."""
    expired = cohorts[0]
    new_cohorts = cohorts[1:] + [0]
    return expired, new_cohorts


def _plan_fast_redistribution(
    stocks: Dict[str, Dict[str, int]],
    daily_demands: Dict[str, Dict[str, float]],
    hospitals: List[Dict[str, Any]],
    capacity_mult: float,
    rng: np.random.Generator,
    route_success_prob: float,
) -> List[Tuple[str, str, str, int, float]]:
    """
    Computes constrained inter-hospital transfers using OR-Tools (when available) or
    capacity-bounded minimum-distance heuristic inside the SimPy daily loop.
    Returns list of (src_hosp, dst_hosp, blood_group, units, transit_hours).
    """
    hosp_map = {h["name"]: h for h in hospitals}
    surplus_map: Dict[Tuple[str, str], int] = {}
    shortage_map: Dict[Tuple[str, str], int] = {}

    for hname in hosp_map:
        for bg in BLOOD_GROUPS:
            avail = stocks[hname][bg]
            proj_3d = daily_demands[hname][bg] * 3.0
            reserve = max(4, int(math.ceil(proj_3d * 0.8)))
            target = max(6, int(math.ceil(proj_3d * 1.1)))
            if avail > reserve + 2:
                surplus_map[(hname, bg)] = avail - reserve
            elif avail < target:
                shortage_map[(hname, bg)] = target - avail

    if not surplus_map or not shortage_map:
        return []

    transfers: List[Tuple[str, str, str, int, float]] = []

    try:
        from ortools.linear_solver import pywraplp

        solver = pywraplp.Solver.CreateSolver("CBC")
    except Exception:
        solver = None

    if solver is not None:
        obj = solver.Objective()
        obj.SetMinimization()
        x_vars = {}
        unmet = {}
        edge_vars: Dict[Tuple[str, str], List[Any]] = {}
        src_vars: Dict[Tuple[str, str], List[Any]] = {}
        dst_vars: Dict[Tuple[str, str], List[Any]] = {}

        for (dh, dbg), need in shortage_map.items():
            uv = solver.NumVar(0.0, float(need), f"u_{dh}_{dbg}")
            unmet[(dh, dbg)] = uv
            obj.SetCoefficient(uv, 5000.0)

        for (sh, sbg), cap in surplus_map.items():
            for (dh, dbg), need in shortage_map.items():
                if sh == dh:
                    continue
                if sbg not in RBC_COMPATIBILITY.get(dbg, []):
                    continue
                route = get_route_metrics(hosp_map[sh], hosp_map[dh])
                eff_cap = max(1, int(round(route["capacity_units"] * capacity_mult)))
                ub = float(min(cap, need, eff_cap))
                if ub < 1:
                    continue
                v = solver.IntVar(0.0, ub, f"t_{sh}_{sbg}_{dh}_{dbg}")
                x_vars[(sh, sbg, dh, dbg)] = v
                edge_vars.setdefault((sh, dh), []).append(v)
                src_vars.setdefault((sh, sbg), []).append(v)
                dst_vars.setdefault((dh, dbg), []).append(v)
                sub_pen = 0.0 if sbg == dbg else 30.0
                obj.SetCoefficient(v, 5.0 + route["distance_km"] + sub_pen)

        for (sh, sbg), vlist in src_vars.items():
            ct = solver.Constraint(0.0, float(surplus_map[(sh, sbg)]))
            for v in vlist:
                ct.SetCoefficient(v, 1.0)

        for (sh, dh), vlist in edge_vars.items():
            route = get_route_metrics(hosp_map[sh], hosp_map[dh])
            eff_cap = max(1, int(round(route["capacity_units"] * capacity_mult)))
            ct = solver.Constraint(0.0, float(eff_cap))
            for v in vlist:
                ct.SetCoefficient(v, 1.0)

        for (dh, dbg), need in shortage_map.items():
            ct = solver.Constraint(float(need), float(need))
            ct.SetCoefficient(unmet[(dh, dbg)], 1.0)
            for v in dst_vars.get((dh, dbg), []):
                ct.SetCoefficient(v, 1.0)

        status = solver.Solve()
        if status in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
            for (sh, sbg, dh, dbg), v in x_vars.items():
                qty = int(round(v.solution_value()))
                if qty > 0 and rng.random() <= route_success_prob:
                    route = get_route_metrics(hosp_map[sh], hosp_map[dh])
                    transfers.append((sh, dh, sbg, qty, route["transit_time_min"] / 60.0))
    else:
        rem_surplus = dict(surplus_map)
        for (dh, dbg), need in sorted(shortage_map.items(), key=lambda kv: -kv[1]):
            rem = need
            for (sh, sbg), avail in list(rem_surplus.items()):
                if sh == dh or avail <= 0 or rem <= 0:
                    continue
                if sbg not in RBC_COMPATIBILITY.get(dbg, []):
                    continue
                route = get_route_metrics(hosp_map[sh], hosp_map[dh])
                eff_cap = max(1, int(round(route["capacity_units"] * capacity_mult)))
                qty = min(rem, avail, eff_cap)
                if qty > 0 and rng.random() <= route_success_prob:
                    rem_surplus[(sh, sbg)] -= qty
                    rem -= qty
                    transfers.append((sh, dh, sbg, qty, route["transit_time_min"] / 60.0))
    return transfers


def _run_single_strategy_simpy(
    strategy: str,
    network_state: Dict[str, Any],
    demand_increase_pct: float,
    inventory_scale_pct: float,
    affected_hospitals: int,
    disruption_level: str,
    duration_days: int,
    scenario_meta: Dict[str, Any],
    target_surge_groups: Optional[List[str]] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Executes a SimPy discrete-event simulation for one strategy over `duration_days` * 24 hours.
    Uses identical demand realizations (via seeded RNG) for fair strategy comparison.
    """
    rng = np.random.default_rng(seed)
    hospitals = network_state["hospitals"]
    net_df = network_state["network_df"]
    disruption = DISRUPTION_PROFILES.get(disruption_level, DISRUPTION_PROFILES["No disruption"])

    hosp_names = [h["name"] for h in hospitals]
    affected_set = set(hosp_names[-min(affected_hospitals, len(hosp_names)):])  # Peripheral/trauma hospitals hit first
    if affected_hospitals >= len(hosp_names):
        affected_set = set(hosp_names)

    # Initialize hospital age cohorts and baseline daily demand rates
    cohorts: Dict[str, Dict[str, List[int]]] = {h: {} for h in hosp_names}
    base_daily_demand: Dict[str, Dict[str, float]] = {h: {} for h in hosp_names}
    initial_stock_total = 0

    for _, row in net_df.iterrows():
        h = row["Hospital"]
        bg = row["Blood Group"]
        raw_avail = int(row["Available Units"])
        exp_soon = int(row["Expiring (<3d)"])

        # Apply inventory scale & scenario skew
        scaled = int(round(raw_avail * (inventory_scale_pct / 100.0)))
        if scenario_meta.get("uneven_skew", False):
            scaled = int(round(scaled * 1.5)) if "National" in h else int(round(scaled * 0.45))

        cohorts[h][bg] = _init_age_cohorts(scaled, min(scaled, exp_soon))
        initial_stock_total += scaled

        # Base daily demand from Feature 1 7-day forecast / 7
        pred_7d = max(1.0, float(row["7-Day Predicted Demand"]))
        base_daily_demand[h][bg] = max(0.5, pred_7d / 7.0)

    # Pre-generate identical shift demand arrivals across all 3 strategies
    shifts_per_day = 3  # 8-hour clinical shifts
    demand_schedule: Dict[Tuple[int, str, str], int] = {}
    surge_groups = dict(scenario_meta.get("surge_groups", {}))
    if target_surge_groups:
        target_set = set(target_surge_groups)
        for bg in target_set:
            surge_groups.setdefault(bg, 1.35)
    else:
        target_set = set(BLOOD_GROUPS)

    for day in range(duration_days):
        # Trauma surges peak heavily in days 0..2 then taper
        trauma_wave = 1.35 if (day < 3 and surge_groups) else 1.0
        for h in hosp_names:
            for bg in BLOOD_GROUPS:
                apply_surge = (h in affected_set) and (bg in target_set)
                hosp_mult = (1.0 + demand_increase_pct / 100.0) if apply_surge else 1.0
                bg_mult = surge_groups.get(bg, 1.0) if apply_surge else 1.0
                expected_day = base_daily_demand[h][bg] * hosp_mult * bg_mult * trauma_wave
                day_total = int(rng.poisson(max(0.1, expected_day)))
                # Split across 3 shifts
                parts = rng.multinomial(day_total, [1 / 3, 1 / 3, 1 / 3]) if day_total > 0 else [0, 0, 0]
                for s_idx in range(shifts_per_day):
                    demand_schedule[(day * shifts_per_day + s_idx, h, bg)] = int(parts[s_idx])

    # Metrics accumulators
    env = simpy.Environment()
    stats = {
        "demand_generated": 0,
        "requests_fulfilled": 0,
        "unfulfilled_demand": 0,
        "replenished_stock": 0,
        "expired_units": 0,
        "shortage_shift_events": 0,
        "transfers_recommended": 0,
        "transfers_executed": 0,
        "units_transferred": 0,
    }
    daily_records: List[Dict[str, Any]] = []
    transfer_log: List[Dict[str, Any]] = []
    hosp_stats = {
        h: {"demand": 0, "fulfilled": 0, "unfulfilled": 0, "expired": 0}
        for h in hosp_names
    }

    def deliver_transfer(src: str, dst: str, bg: str, qty: int, transit_hours: float, sim_day: int):
        """SimPy process modeling cold-chain courier delay and arrival."""
        delayed_hours = max(0.5, transit_hours * disruption["delay_mult"])
        yield env.timeout(delayed_hours)
        _add_fresh_units(cohorts[dst][bg], qty, shelf_days=22)
        stats["transfers_executed"] += 1
        stats["units_transferred"] += qty
        transfer_log.append(
            {
                "Day": sim_day,
                "Source Hospital": src,
                "Destination Hospital": dst,
                "Blood Group": bg,
                "Units Transferred": qty,
                "Base Transit (hrs)": round(transit_hours, 2),
                "Disruption-Adjusted Transit (hrs)": round(delayed_hours, 2),
            }
        )

    def simulation_controller():
        replenish_factor = float(scenario_meta.get("replenish_factor", 1.0))
        for day in range(duration_days):
            day_demand = 0
            day_fulfilled = 0
            day_unfulfilled = 0
            day_expired = 0

            # 1. Start of day: Optimized Redistribution strategy runs OR-Tools transfer plan
            if strategy == "Optimized Redistribution":
                curr_stocks = {
                    h: {bg: int(sum(cohorts[h][bg])) for bg in BLOOD_GROUPS}
                    for h in hosp_names
                }
                # Effective anticipated demand incorporates surge awareness
                eff_demands = {
                    h: {
                        bg: base_daily_demand[h][bg] * ((1.0 + demand_increase_pct / 100.0) if h in affected_set else 1.0)
                        for bg in BLOOD_GROUPS
                    }
                    for h in hosp_names
                }
                planned = _plan_fast_redistribution(
                    stocks=curr_stocks,
                    daily_demands=eff_demands,
                    hospitals=hospitals,
                    capacity_mult=disruption["capacity_mult"],
                    rng=rng,
                    route_success_prob=disruption["route_success_prob"],
                )
                stats["transfers_recommended"] += len(planned)
                for src, dst, bg, qty, t_hrs in planned:
                    taken, cohorts[src][bg] = _consume_fefo(cohorts[src][bg], qty)
                    if taken > 0:
                        env.process(deliver_transfer(src, dst, bg, taken, t_hrs, day + 1))

            # 2. Simulate 3 x 8-hour clinical shifts per day
            for s_idx in range(shifts_per_day):
                shift_global = day * shifts_per_day + s_idx
                for h in hosp_names:
                    for bg in BLOOD_GROUPS:
                        req_qty = demand_schedule[(shift_global, h, bg)]
                        if req_qty <= 0:
                            continue
                        stats["demand_generated"] += req_qty
                        day_demand += req_qty
                        hosp_stats[h]["demand"] += req_qty

                        # Exact match consumption first
                        taken, cohorts[h][bg] = _consume_fefo(cohorts[h][bg], req_qty)
                        rem = req_qty - taken

                        # Emergency biological substitution if exact match exhausted
                        if rem > 0 and strategy in ("Forecast-Based", "Optimized Redistribution"):
                            for compat_bg in RBC_COMPATIBILITY.get(bg, []):
                                if compat_bg == bg or rem <= 0:
                                    continue
                                sub_taken, cohorts[h][compat_bg] = _consume_fefo(cohorts[h][compat_bg], rem)
                                taken += sub_taken
                                rem -= sub_taken

                        stats["requests_fulfilled"] += taken
                        stats["unfulfilled_demand"] += rem
                        day_fulfilled += taken
                        day_unfulfilled += rem
                        hosp_stats[h]["fulfilled"] += taken
                        hosp_stats[h]["unfulfilled"] += rem
                        if rem > 0:
                            stats["shortage_shift_events"] += 1

                yield env.timeout(8.0)

            # 3. End-of-day stock replenishment & biological aging/expiry
            for h in hosp_names:
                for bg in BLOOD_GROUPS:
                    exp_qty, cohorts[h][bg] = _age_and_expire(cohorts[h][bg])
                    stats["expired_units"] += exp_qty
                    day_expired += exp_qty
                    hosp_stats[h]["expired"] += exp_qty

                    # Replenishment logic by strategy
                    base_rep = base_daily_demand[h][bg] * 0.85 * replenish_factor
                    if strategy == "Baseline":
                        rep_qty = int(round(base_rep))
                    elif strategy == "Forecast-Based":
                        # Proactive donor drive mobilization after day 1 based on predicted surge
                        forecast_boost = (1.0 + min(1.0, demand_increase_pct / 150.0)) if (h in affected_set and day >= 1) else 1.05
                        rep_qty = int(round(base_rep * forecast_boost * 1.15))
                    else:
                        # Optimized Redistribution also leverages forecast-driven collection + network transfers
                        forecast_boost = (1.0 + min(1.0, demand_increase_pct / 150.0)) if (h in affected_set and day >= 1) else 1.05
                        rep_qty = int(round(base_rep * forecast_boost * 1.15))

                    if rep_qty > 0:
                        _add_fresh_units(cohorts[h][bg], rep_qty, shelf_days=32)
                        stats["replenished_stock"] += rep_qty

            total_rem_day = sum(sum(cohorts[h][bg]) for h in hosp_names for bg in BLOOD_GROUPS)
            daily_records.append(
                {
                    "Day": day + 1,
                    "Strategy": strategy,
                    "Demand Generated": day_demand,
                    "Requests Fulfilled": day_fulfilled,
                    "Unfulfilled Demand": day_unfulfilled,
                    "Expired Units": day_expired,
                    "Network Stock Remaining": total_rem_day,
                }
            )

    env.process(simulation_controller())
    env.run(until=duration_days * 24 + 24)  # Allow final in-transit deliveries to conclude

    remaining_total = sum(sum(cohorts[h][bg]) for h in hosp_names for bg in BLOOD_GROUPS)
    avail_total = initial_stock_total + stats["replenished_stock"]
    fulfilment_pct = round(
        (stats["requests_fulfilled"] / stats["demand_generated"] * 100.0)
        if stats["demand_generated"] > 0
        else 100.0,
        2,
    )
    shortage_duration_hours = stats["shortage_shift_events"] * 8

    hosp_rows = []
    for h in hosp_names:
        hs = hosp_stats[h]
        rem_h = sum(sum(cohorts[h][bg]) for bg in BLOOD_GROUPS)
        f_pct = round((hs["fulfilled"] / hs["demand"] * 100.0) if hs["demand"] > 0 else 100.0, 1)
        hosp_rows.append(
            {
                "Strategy": strategy,
                "Hospital": h,
                "Affected by Surge": "Yes" if h in affected_set else "No",
                "Demand Generated": hs["demand"],
                "Requests Fulfilled": hs["fulfilled"],
                "Unfulfilled Demand": hs["unfulfilled"],
                "Fulfilment (%)": f_pct,
                "Expired Units": hs["expired"],
                "Remaining Stock": rem_h,
            }
        )

    return {
        "strategy": strategy,
        "demand_generated": stats["demand_generated"],
        "initial_stock": initial_stock_total,
        "replenished_stock": stats["replenished_stock"],
        "available_stock": avail_total,
        "requests_fulfilled": stats["requests_fulfilled"],
        "unfulfilled_demand": stats["unfulfilled_demand"],
        "shortage_duration_hours": shortage_duration_hours,
        "shortage_hospital_days": round(shortage_duration_hours / 24.0, 1),
        "inventory_remaining": remaining_total,
        "expired_units": stats["expired_units"],
        "transfers_recommended": stats["transfers_recommended"],
        "transfers_executed": stats["transfers_executed"],
        "units_transferred": stats["units_transferred"],
        "fulfilment_pct": fulfilment_pct,
        "daily_df": pd.DataFrame(daily_records),
        "hospital_df": pd.DataFrame(hosp_rows),
        "transfer_log_df": pd.DataFrame(transfer_log),
    }


def run_digital_twin_simulation(
    scenario_name: str = "Sudden Accident / Trauma Surge",
    demand_increase_pct: int = 120,
    inventory_scale_pct: int = 100,
    affected_hospitals: int = 2,
    disruption_level: str = "Moderate disruption",
    duration_days: int = 14,
    active_inventory_df: Optional[pd.DataFrame] = None,
    active_demand_df: Optional[pd.DataFrame] = None,
    active_facility_name: str = "District Hospital",
    network_state: Optional[Dict[str, Any]] = None,
    target_surge_groups: Optional[List[str]] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Runs the SimPy Digital Twin across all 3 operational strategies under identical
    demand arrivals and returns comparative KPIs, trajectories, transfer logs, and explanation.
    """
    scenario_meta = DIGITAL_TWIN_SCENARIOS.get(
        scenario_name,
        {
            "description": "Custom emergency simulation scenario.",
            "surge_groups": {},
            "replenish_factor": 1.0,
            "uneven_skew": False,
        },
    )
    if network_state is None:
        network_state = build_demonstration_network_state(
            active_inventory_df=active_inventory_df,
            active_demand_df=active_demand_df,
            active_facility_name=active_facility_name,
            include_demo_hospitals=True,
        )

    strategies = ["Baseline", "Forecast-Based", "Optimized Redistribution"]
    strategy_results: Dict[str, Dict[str, Any]] = {}
    comparison_rows: List[Dict[str, Any]] = []
    all_daily: List[pd.DataFrame] = []
    all_hosp: List[pd.DataFrame] = []

    for strat in strategies:
        res = _run_single_strategy_simpy(
            strategy=strat,
            network_state=network_state,
            demand_increase_pct=demand_increase_pct,
            inventory_scale_pct=inventory_scale_pct,
            affected_hospitals=affected_hospitals,
            disruption_level=disruption_level,
            duration_days=duration_days,
            scenario_meta=scenario_meta,
            target_surge_groups=target_surge_groups,
            seed=seed,
        )
        strategy_results[strat] = res
        all_daily.append(res["daily_df"])
        all_hosp.append(res["hospital_df"])
        comparison_rows.append(
            {
                "Strategy": strat,
                "Demand Generated": res["demand_generated"],
                "Available Stock (Init + Rep)": res["available_stock"],
                "Requests Fulfilled": res["requests_fulfilled"],
                "Unfulfilled Demand": res["unfulfilled_demand"],
                "Fulfilment (%)": res["fulfilment_pct"],
                "Shortage Duration (Hrs)": res["shortage_duration_hours"],
                "Inventory Remaining": res["inventory_remaining"],
                "Expired Units": res["expired_units"],
                "Transfers Recommended": res["transfers_recommended"],
                "Transfers Executed": res["transfers_executed"],
                "Units Transferred": res["units_transferred"],
            }
        )

    comparison_df = pd.DataFrame(comparison_rows)
    daily_df = pd.concat(all_daily, ignore_index=True)
    hospital_df = pd.concat(all_hosp, ignore_index=True)

    # Identify winning strategy dynamically from simulation metrics
    best_strat = max(
        strategies,
        key=lambda s: (
            strategy_results[s]["fulfilment_pct"],
            -strategy_results[s]["unfulfilled_demand"],
            -strategy_results[s]["shortage_duration_hours"],
        ),
    )
    explanation = _generate_strategy_explanation(
        strategy_results=strategy_results,
        best_strategy=best_strat,
        scenario_name=scenario_name,
        demand_increase_pct=demand_increase_pct,
        disruption_level=disruption_level,
    )

    return {
        "scenario_name": scenario_name,
        "scenario_description": scenario_meta.get("description", ""),
        "parameters": {
            "demand_increase_pct": demand_increase_pct,
            "inventory_scale_pct": inventory_scale_pct,
            "affected_hospitals": affected_hospitals,
            "disruption_level": disruption_level,
            "duration_days": duration_days,
        },
        "comparison_df": comparison_df,
        "daily_df": daily_df,
        "hospital_df": hospital_df,
        "transfer_log_df": strategy_results["Optimized Redistribution"]["transfer_log_df"],
        "strategy_results": strategy_results,
        "best_strategy": best_strat,
        "explanation": explanation,
        "simulation_notice": (
            "SIMULATED DIGITAL TWIN ENVIRONMENT: Results reflect synthetic discrete-event "
            "modelling in SimPy using demonstration multi-hospital logistics and do not represent "
            "live hospital clinical performance."
        ),
    }


def _generate_strategy_explanation(
    strategy_results: Dict[str, Dict[str, Any]],
    best_strategy: str,
    scenario_name: str,
    demand_increase_pct: int,
    disruption_level: str,
) -> str:
    """Produces a clear, evidence-backed explanation of why the winning strategy outperformed."""
    base = strategy_results["Baseline"]
    fc = strategy_results["Forecast-Based"]
    opt = strategy_results["Optimized Redistribution"]

    gain_vs_base = round(opt["fulfilment_pct"] - base["fulfilment_pct"], 2)
    unmet_saved_opt = base["unfulfilled_demand"] - opt["unfulfilled_demand"]
    unmet_saved_fc = base["unfulfilled_demand"] - fc["unfulfilled_demand"]

    lines = [
        f"**Top Performing Strategy:** **{best_strategy}** ({strategy_results[best_strategy]['fulfilment_pct']:.1f}% overall fulfilment).",
        (
            f"- **Baseline** fulfilled {base['requests_fulfilled']:,} / {base['demand_generated']:,} units "
            f"({base['fulfilment_pct']:.1f}%), leaving **{base['unfulfilled_demand']:,} units unfulfilled** "
            f"across {base['shortage_duration_hours']:,} shortage-hours because replenishment stayed static and no inter-hospital transfers occurred."
        ),
        (
            f"- **Forecast-Based** improved fulfilment to **{fc['fulfilment_pct']:.1f}%** "
            f"(reducing unfulfilled demand by **{unmet_saved_fc:,} units** vs Baseline) by ramping up proactive "
            f"collection using Feature 1 demand predictions and enabling compatible RBC emergency substitution."
        ),
        (
            f"- **Optimized Redistribution** achieved **{opt['fulfilment_pct']:.1f}%** fulfilment "
            f"({gain_vs_base:+.1f} percentage points vs Baseline; **{unmet_saved_opt:,} fewer unfulfilled units**), "
            f"executing **{opt['transfers_executed']} inter-hospital transfers ({opt['units_transferred']} units)** "
            f"via OR-Tools routing."
        ),
    ]
    if disruption_level == "Severe disruption":
        lines.append(
            f"- **Disruption Impact ({disruption_level}):** Severe transit delays (5x) and tight vehicle capacities (30%) "
            f"constrained transfer throughput during '{scenario_name}', highlighting why combining local forecast-driven "
            "replenishment with selective high-priority transfers is essential."
        )
    else:
        lines.append(
            f"- **Network Synergy ({scenario_name}, +{demand_increase_pct}% surge):** Proactive demand forecasting "
            "anticipated surge pressure while OR-Tools moved surplus units from unaffected facilities before local stockouts escalated."
        )
    return "\n".join(lines)
