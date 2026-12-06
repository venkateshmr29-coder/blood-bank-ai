"""
Intelligent Blood Inventory Redistribution Engine (Feature 2).

Uses Google OR-Tools (MILP/CBC) to compute optimal, constraint-respecting
inter-hospital blood transfer recommendations integrating:
- Feature 1 AI demand forecasts (predicted + current shortages)
- Blood group & component compatibility (PRBC, Whole Blood, Platelets, FFP)
- Batch remaining shelf life & expiry prioritization
- Inter-hospital distance, transit time, and vehicle capacity limits
- Source safety reserve preservation

NOTE: Includes clearly-labelled Demonstration Network Metadata (coordinates,
transit capacities, and component batch shelf-life profiles) where multi-hospital
logistics attributes are absent from the base CSV files.
"""

from datetime import datetime, timedelta
import hashlib
import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from blood_bank_ai.compatibility import PLASMA_COMPATIBILITY, RBC_COMPATIBILITY
from blood_bank_ai.data import load_huggingface_facility_data
from blood_bank_ai.demand_intelligence import BLOOD_GROUPS, compute_network_demand_intelligence


CLINICAL_SAFETY_NOTICE = (
    "DECISION SUPPORT ONLY: Recommendations never automatically authorize the release or "
    "transfusion of blood. Actual compatibility cross-matching, infectious disease screening, "
    "cold-chain storage, transportation, and release decisions must be verified by qualified "
    "blood-bank personnel according to applicable clinical and regulatory requirements."
)

COMPONENTS = ["PRBC", "Whole Blood", "Platelets", "FFP"]

COMPONENT_SHELF_LIFE = {
    "PRBC": 42,
    "Whole Blood": 35,
    "Platelets": 5,
    "FFP": 365,
}

# Demonstration Hospital Registry (coordinates, tier, reserve policy, data provenance)
# Combines the 3 Hugging Face facilities with 2 clearly-labelled demonstration hospitals.
DEMONSTRATION_HOSPITALS: List[Dict[str, Any]] = [
    {
        "hospital_id": "HOSP-NBC",
        "name": "National Blood Centre",
        "tier": "Central Hub",
        "lat": 12.9716,
        "lon": 77.5946,
        "vehicle_capacity_units": 60,
        "data_origin": "HF Facility Snapshot + Demo Logistics Metadata",
        "hf_key": "National Blood Centre",
    },
    {
        "hospital_id": "HOSP-DIST",
        "name": "District Hospital",
        "tier": "District Facility",
        "lat": 13.0827,
        "lon": 77.5877,
        "vehicle_capacity_units": 35,
        "data_origin": "HF Facility Snapshot + Demo Logistics Metadata",
        "hf_key": "District Hospital",
    },
    {
        "hospital_id": "HOSP-RUR",
        "name": "Rural Hospital",
        "tier": "Rural Facility",
        "lat": 13.3409,
        "lon": 77.1010,
        "vehicle_capacity_units": 20,
        "data_origin": "HF Facility Snapshot + Demo Logistics Metadata",
        "hf_key": "Rural Hospital",
    },
    {
        "hospital_id": "HOSP-METRO",
        "name": "Metro Trauma Center (Demo)",
        "tier": "Tertiary Trauma",
        "lat": 12.9279,
        "lon": 77.6271,
        "vehicle_capacity_units": 30,
        "data_origin": "Demonstration Sample Hospital",
        "hf_key": None,
    },
    {
        "hospital_id": "HOSP-MAT",
        "name": "Maternal & Pediatric Hospital (Demo)",
        "tier": "Specialty Maternal",
        "lat": 13.0150,
        "lon": 77.6800,
        "vehicle_capacity_units": 25,
        "data_origin": "Demonstration Sample Hospital",
        "hf_key": None,
    },
]


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Computes great-circle distance in km between two coordinates."""
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return round(2 * r * math.asin(math.sqrt(a)), 1)


def get_route_metrics(src_hosp: Dict[str, Any], dst_hosp: Dict[str, Any]) -> Dict[str, Any]:
    """Returns distance (km), estimated cold-chain transit time (min), and route capacity."""
    dist_km = _haversine_km(src_hosp["lat"], src_hosp["lon"], dst_hosp["lat"], dst_hosp["lon"])
    dist_km = max(5.0, round(dist_km * 1.25, 1))  # road network factor
    speed_kmh = 38.0  # urban-regional cold-chain courier average
    time_min = max(15, int(round((dist_km / speed_kmh) * 60.0)))
    capacity = min(int(src_hosp["vehicle_capacity_units"]), int(dst_hosp["vehicle_capacity_units"]))
    return {
        "distance_km": dist_km,
        "transit_time_min": time_min,
        "capacity_units": capacity,
    }


def _abo_group(bg: str) -> str:
    """Extracts ABO portion ('A', 'B', 'AB', 'O') from an ABO+Rh string."""
    return bg.replace("+", "").replace("-", "").strip().upper()


def is_component_compatible(donor_bg: str, recipient_bg: str, component: str) -> Tuple[bool, str]:
    """
    Checks biological blood group compatibility for a given blood component.
    - PRBC & Whole Blood follow RBC ABO/Rh compatibility.
    - Platelets & FFP follow ABO plasma compatibility.
    Returns (is_compatible, match_type).
    """
    if donor_bg == recipient_bg:
        return True, "Exact Match"
    if component in ("PRBC", "Whole Blood"):
        allowed = RBC_COMPATIBILITY.get(recipient_bg, [])
        if donor_bg in allowed:
            return True, "Compatible RBC Substitute"
        return False, "Incompatible"
    # Platelets / FFP follow ABO plasma compatibility
    rec_abo = _abo_group(recipient_bg)
    don_abo = _abo_group(donor_bg)
    allowed_abo = PLASMA_COMPATIBILITY.get(rec_abo, [])
    if don_abo in allowed_abo:
        return True, "Compatible Plasma/Platelet ABO"
    return False, "Incompatible"


def build_demonstration_network_state(
    active_inventory_df: Optional[pd.DataFrame] = None,
    active_demand_df: Optional[pd.DataFrame] = None,
    active_facility_name: str = "District Hospital",
    include_demo_hospitals: bool = True,
    selected_model: str = "Weighted Ensemble (AI Stacking)",
    active_di_result: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Builds the multi-hospital network inventory & predicted-need snapshot.
    Integrates:
    - Real HF facility snapshots (National Blood Centre, District Hospital, Rural Hospital)
    - Active user-edited session inventory/demand for the selected facility
    - Centralized Feature 1 demand forecasts (7-day projected demand per hospital/blood group)
    - Clearly-labelled demonstration component & shelf-life batch profiles
    """
    hospitals = DEMONSTRATION_HOSPITALS if include_demo_hospitals else DEMONSTRATION_HOSPITALS[:3]

    # Pre-load HF inventories and demands
    hf_cache: Dict[str, Tuple[pd.DataFrame, pd.DataFrame]] = {}
    for h in hospitals:
        hf_key = h.get("hf_key")
        if hf_key:
            try:
                ddf, idf = load_huggingface_facility_data(hf_key)
                hf_cache[h["name"]] = (ddf.copy(), idf.copy())
            except Exception:
                pass

    # Override active facility with user's live edited inventory & demand if provided
    if active_inventory_df is not None and not active_inventory_df.empty:
        if active_facility_name in hf_cache:
            base_ddf, _ = hf_cache[active_facility_name]
            hf_cache[active_facility_name] = (
                active_demand_df.copy() if active_demand_df is not None and not active_demand_df.empty else base_ddf,
                active_inventory_df.copy(),
            )

    # Synthetic demonstration profiles for the 2 demo hospitals (clearly labelled)
    demo_stock_profiles = {
        "Metro Trauma Center (Demo)": {
            "A+": (18, 25, 2), "A-": (3, 8, 1), "B+": (14, 22, 1), "B-": (2, 7, 0),
            "AB+": (12, 10, 1), "AB-": (2, 4, 0), "O+": (16, 30, 2), "O-": (2, 12, 0),
        },
        "Maternal & Pediatric Hospital (Demo)": {
            "A+": (35, 18, 4), "A-": (14, 6, 2), "B+": (28, 15, 3), "B-": (8, 5, 1),
            "AB+": (16, 6, 2), "AB-": (9, 4, 1), "O+": (22, 20, 2), "O-": (3, 10, 0),
        },
    }

    network_rows: List[Dict[str, Any]] = []
    batch_rows: List[Dict[str, Any]] = []

    today = datetime.now().date()

    for h in hospitals:
        hname = h["name"]
        if hname in hf_cache:
            h_demand_df, h_inv_df = hf_cache[hname]
            if hname == active_facility_name and active_di_result is not None:
                di_res = active_di_result
            else:
                di_res = compute_network_demand_intelligence(
                    h_demand_df, h_inv_df, selected_model=selected_model
                )
            inv_map = h_inv_df.set_index("blood_group").to_dict(orient="index")
            for bg in BLOOD_GROUPS:
                entry = inv_map.get(bg, {})
                avail = int(entry.get("available_units", 0))
                thresh = int(entry.get("low_stock_threshold", 10))
                exp_soon = int(entry.get("units_expiring_soon", 0))
                di_bg = di_res["group_results"][bg]
                pred_7d = int(di_bg["pred_7d"])
                safety_reserve = max(thresh, int(round(pred_7d * 0.6)))
                target_needed = max(thresh, pred_7d)
                surplus_units = max(0, avail - safety_reserve)
                shortage_units = max(0, target_needed - avail)

                network_rows.append(
                    {
                        "Hospital": hname,
                        "Tier": h["tier"],
                        "Blood Group": bg,
                        "Available Units": avail,
                        "Safety Reserve": safety_reserve,
                        "7-Day Predicted Demand": pred_7d,
                        "Surplus Units": surplus_units,
                        "Shortage Units": shortage_units,
                        "Expiring (<3d)": exp_soon,
                        "Shortage Risk": di_bg["risk_level"],
                        "Data Origin": h["data_origin"],
                    }
                )
                # Derive component shelf-life batches (demonstration granularity)
                batch_rows.extend(
                    _derive_component_batches(hname, bg, avail, exp_soon, today)
                )
        else:
            profile = demo_stock_profiles.get(hname, {})
            for bg in BLOOD_GROUPS:
                avail, thresh, exp_soon = profile.get(bg, (10, 10, 1))
                # Demo 7-day demand proportional to trauma/maternal profile
                pred_7d = int(round(thresh * 1.45)) if "Trauma" in hname else int(round(thresh * 0.9))
                if bg == "O-":
                    pred_7d = max(pred_7d, 14)
                safety_reserve = max(thresh, int(round(pred_7d * 0.6)))
                target_needed = max(thresh, pred_7d)
                surplus_units = max(0, avail - safety_reserve)
                shortage_units = max(0, target_needed - avail)
                if avail == 0 or avail < pred_7d * 0.5:
                    risk_lvl = "Critical Risk"
                elif avail < pred_7d or avail <= thresh:
                    risk_lvl = "High Risk"
                elif avail < pred_7d * 1.3:
                    risk_lvl = "Medium Risk"
                else:
                    risk_lvl = "Low Risk"

                network_rows.append(
                    {
                        "Hospital": hname,
                        "Tier": h["tier"],
                        "Blood Group": bg,
                        "Available Units": avail,
                        "Safety Reserve": safety_reserve,
                        "7-Day Predicted Demand": pred_7d,
                        "Surplus Units": surplus_units,
                        "Shortage Units": shortage_units,
                        "Expiring (<3d)": exp_soon,
                        "Shortage Risk": risk_lvl,
                        "Data Origin": h["data_origin"],
                    }
                )
                batch_rows.extend(
                    _derive_component_batches(hname, bg, avail, exp_soon, today)
                )

    return {
        "hospitals": hospitals,
        "network_df": pd.DataFrame(network_rows),
        "batches_df": pd.DataFrame(batch_rows),
    }


def _derive_component_batches(
    hospital_name: str,
    blood_group: str,
    total_avail: int,
    exp_soon: int,
    today: Any,
) -> List[Dict[str, Any]]:
    """
    Partitions total blood-group units into component-level shelf-life batches
    (PRBC, Whole Blood, Platelets, FFP) for demonstration redistribution modeling.
    """
    if total_avail <= 0:
        return []

    prbc_total = int(round(total_avail * 0.55))
    wb_total = int(round(total_avail * 0.25))
    plt_total = int(round(total_avail * 0.10))
    ffp_total = max(0, total_avail - prbc_total - wb_total - plt_total)

    batches = []
    specs = [
        ("PRBC", prbc_total, min(exp_soon, prbc_total), 14, 30),
        ("Whole Blood", wb_total, max(0, exp_soon - min(exp_soon, prbc_total)), 10, 24),
        ("Platelets", plt_total, 0, 3, 4),
        ("FFP", ffp_total, 0, 180, 300),
    ]
    for comp, qty, near_exp, age_mid, age_fresh in specs:
        if qty <= 0:
            continue
        aging_qty = min(qty, near_exp + max(0, int(round(qty * 0.25))))
        fresh_qty = max(0, qty - aging_qty)
        if near_exp > 0:
            batches.append(
                {
                    "Hospital": hospital_name,
                    "Blood Group": blood_group,
                    "Component": comp,
                    "Units": near_exp,
                    "Remaining Shelf Life (Days)": 2 if comp != "Platelets" else 1,
                    "Expiry Date": (today + timedelta(days=2 if comp != "Platelets" else 1)).strftime("%Y-%m-%d"),
                }
            )
            aging_rem = max(0, aging_qty - near_exp)
        else:
            aging_rem = aging_qty

        if aging_rem > 0:
            rem_days = min(age_mid, COMPONENT_SHELF_LIFE[comp] - 1)
            batches.append(
                {
                    "Hospital": hospital_name,
                    "Blood Group": blood_group,
                    "Component": comp,
                    "Units": aging_rem,
                    "Remaining Shelf Life (Days)": rem_days,
                    "Expiry Date": (today + timedelta(days=rem_days)).strftime("%Y-%m-%d"),
                }
            )
        if fresh_qty > 0:
            batches.append(
                {
                    "Hospital": hospital_name,
                    "Blood Group": blood_group,
                    "Component": comp,
                    "Units": fresh_qty,
                    "Remaining Shelf Life (Days)": age_fresh,
                    "Expiry Date": (today + timedelta(days=age_fresh)).strftime("%Y-%m-%d"),
                }
            )
    return batches


def optimize_blood_redistribution(
    network_state: Dict[str, Any],
    component: str = "PRBC",
    allow_compatible_substitutes: bool = True,
    min_viable_shelf_days: int = 3,
    existing_decisions_df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """
    Runs Google OR-Tools MILP optimization to produce ranked blood inventory
    redistribution recommendations across hospitals.

    Prioritizes:
    1. Meeting critical and predicted shortages.
    2. Respecting source hospital safety reserves and route vehicle capacities.
    3. Ensuring remaining shelf life comfortably exceeds transit time + clinical buffer.
    4. Minimizing distance, transit time, and unnecessary stock movement.
    """
    hospitals = network_state["hospitals"]
    network_df = network_state["network_df"]
    batches_df = network_state["batches_df"]

    hosp_meta = {h["name"]: h for h in hospitals}
    hosp_names = [h["name"] for h in hospitals]

    # Component share scaling so component-level capacity reflects that component's inventory
    comp_share = {"PRBC": 0.55, "Whole Blood": 0.25, "Platelets": 0.10, "FFP": 0.10}.get(component, 0.55)

    # Calculate viable surplus per (hospital, blood_group) and best viable shelf life
    viable_batches = batches_df[
        (batches_df["Component"] == component)
        & (batches_df["Remaining Shelf Life (Days)"] >= min_viable_shelf_days)
    ].copy()

    surplus_cap: Dict[Tuple[str, str], int] = {}
    best_shelf_life: Dict[Tuple[str, str], int] = {}
    best_expiry_date: Dict[Tuple[str, str], str] = {}
    source_avail_map: Dict[Tuple[str, str], int] = {}
    source_reserve_map: Dict[Tuple[str, str], int] = {}
    shortage_req: Dict[Tuple[str, str], int] = {}
    shortage_risk_map: Dict[Tuple[str, str], str] = {}

    for _, row in network_df.iterrows():
        h = row["Hospital"]
        bg = row["Blood Group"]
        source_avail_map[(h, bg)] = int(row["Available Units"])
        source_reserve_map[(h, bg)] = int(row["Safety Reserve"])
        raw_surplus = int(round(row["Surplus Units"] * comp_share))
        raw_shortage = int(round(row["Shortage Units"] * comp_share))

        # Check viable component units available at source
        hb = viable_batches[(viable_batches["Hospital"] == h) & (viable_batches["Blood Group"] == bg)]
        viable_units = int(hb["Units"].sum()) if not hb.empty else 0
        # Keep source safety reserve untouched: transferable <= min(raw_surplus, viable_units)
        transferable = max(0, min(raw_surplus, viable_units))
        if transferable > 0:
            surplus_cap[(h, bg)] = transferable
            # Prefer aging-but-viable batches (shortest remaining shelf life >= min_viable_shelf_days)
            oldest_row = hb.sort_values("Remaining Shelf Life (Days)").iloc[0]
            best_shelf_life[(h, bg)] = int(oldest_row["Remaining Shelf Life (Days)"])
            best_expiry_date[(h, bg)] = str(oldest_row["Expiry Date"])

        if raw_shortage > 0:
            shortage_req[(h, bg)] = raw_shortage
            shortage_risk_map[(h, bg)] = str(row["Shortage Risk"])

    if not surplus_cap or not shortage_req:
        return {
            "solver_used": "Google OR-Tools (CBC MILP)",
            "recommendations_df": pd.DataFrame(),
            "surplus_summary_df": network_df[network_df["Surplus Units"] > 0].copy(),
            "shortage_summary_df": network_df[network_df["Shortage Units"] > 0].copy(),
            "total_recommended_units": 0,
            "total_shortage_units": sum(shortage_req.values()),
            "shortage_coverage_pct": 100.0 if not shortage_req else 0.0,
            "clinical_notice": CLINICAL_SAFETY_NOTICE,
        }

    # Build OR-Tools MILP model
    try:
        from ortools.linear_solver import pywraplp

        solver = pywraplp.Solver.CreateSolver("CBC")
        if solver is None:
            solver = pywraplp.Solver.CreateSolver("SCIP")
        solver_name = "Google OR-Tools (CBC MILP)"
    except Exception:
        solver = None
        solver_name = "Deterministic Greedy Fallback"

    recommendations: List[Dict[str, Any]] = []

    if solver is not None:
        x_vars: Dict[Tuple[str, str, str, str], Any] = {}
        unmet_vars: Dict[Tuple[str, str], Any] = {}
        edge_vars: Dict[Tuple[str, str], List[Any]] = {}
        src_vars: Dict[Tuple[str, str], List[Any]] = {}
        dst_vars: Dict[Tuple[str, str], List[Any]] = {}

        objective = solver.Objective()
        objective.SetMinimization()

        # Unmet shortage variables
        for (dst_h, dst_bg), req_qty in shortage_req.items():
            u_var = solver.NumVar(0.0, float(req_qty), f"unmet_{dst_h}_{dst_bg}")
            unmet_vars[(dst_h, dst_bg)] = u_var
            risk_lvl = shortage_risk_map.get((dst_h, dst_bg), "Medium Risk")
            penalty = 10000.0 if "Critical" in risk_lvl else (6000.0 if "High" in risk_lvl else 2500.0)
            objective.SetCoefficient(u_var, penalty)

        # Transfer decision variables
        for (src_h, src_bg), cap_qty in surplus_cap.items():
            for (dst_h, dst_bg), req_qty in shortage_req.items():
                if src_h == dst_h:
                    continue
                compatible, match_type = is_component_compatible(src_bg, dst_bg, component)
                if not compatible:
                    continue
                if not allow_compatible_substitutes and match_type != "Exact Match":
                    continue

                route = get_route_metrics(hosp_meta[src_h], hosp_meta[dst_h])
                shelf_days = best_shelf_life.get((src_h, src_bg), min_viable_shelf_days)
                transit_days = route["transit_time_min"] / (60.0 * 24.0)
                if shelf_days - transit_days < max(1.0, min_viable_shelf_days - 0.5):
                    continue

                ub = float(min(cap_qty, req_qty, route["capacity_units"]))
                if ub < 1:
                    continue

                var = solver.IntVar(0.0, ub, f"x_{src_h}_{src_bg}_{dst_h}_{dst_bg}")
                x_vars[(src_h, src_bg, dst_h, dst_bg)] = var
                edge_vars.setdefault((src_h, dst_h), []).append(var)
                src_vars.setdefault((src_h, src_bg), []).append(var)
                dst_vars.setdefault((dst_h, dst_bg), []).append(var)

                # Cost function: distance + transit time + substitution penalty + shelf-life preference + base handling
                sub_pen = 0.0 if match_type == "Exact Match" else 45.0
                shelf_pen = min(shelf_days, 42) * 0.4  # slightly favors moving aging viable units first
                unit_cost = 12.0 + route["distance_km"] * 1.2 + route["transit_time_min"] * 0.4 + sub_pen + shelf_pen
                objective.SetCoefficient(var, unit_cost)

        # Source reserve constraints
        for (src_h, src_bg), vlist in src_vars.items():
            ct = solver.Constraint(0.0, float(surplus_cap[(src_h, src_bg)]), f"src_{src_h}_{src_bg}")
            for v in vlist:
                ct.SetCoefficient(v, 1.0)

        # Edge vehicle capacity constraints
        for (src_h, dst_h), vlist in edge_vars.items():
            cap = get_route_metrics(hosp_meta[src_h], hosp_meta[dst_h])["capacity_units"]
            ct = solver.Constraint(0.0, float(cap), f"edge_{src_h}_{dst_h}")
            for v in vlist:
                ct.SetCoefficient(v, 1.0)

        # Destination demand balance constraints
        for (dst_h, dst_bg), req_qty in shortage_req.items():
            vlist = dst_vars.get((dst_h, dst_bg), [])
            u_var = unmet_vars[(dst_h, dst_bg)]
            # sum(incoming) + unmet == req_qty
            ct = solver.Constraint(float(req_qty), float(req_qty), f"dst_{dst_h}_{dst_bg}")
            ct.SetCoefficient(u_var, 1.0)
            for v in vlist:
                ct.SetCoefficient(v, 1.0)

        status = solver.Solve()
        if status in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
            for (src_h, src_bg, dst_h, dst_bg), var in x_vars.items():
                qty = int(round(var.solution_value()))
                if qty > 0:
                    recommendations.append(
                        _format_recommendation(
                            src_h=src_h,
                            dst_h=dst_h,
                            src_bg=src_bg,
                            dst_bg=dst_bg,
                            component=component,
                            qty=qty,
                            surplus_avail=surplus_cap[(src_h, src_bg)],
                            shortage_need=shortage_req[(dst_h, dst_bg)],
                            risk_lvl=shortage_risk_map.get((dst_h, dst_bg), "Medium Risk"),
                            shelf_days=best_shelf_life.get((src_h, src_bg), min_viable_shelf_days),
                            expiry_date=best_expiry_date.get((src_h, src_bg), ""),
                            source_available=source_avail_map.get((src_h, src_bg), 0),
                            source_reserve=source_reserve_map.get((src_h, src_bg), 0),
                            route=get_route_metrics(hosp_meta[src_h], hosp_meta[dst_h]),
                        )
                    )
    else:
        # Deterministic greedy fallback if OR-Tools unavailable
        rem_surplus = dict(surplus_cap)
        sorted_shortages = sorted(
            shortage_req.items(),
            key=lambda kv: (0 if "Critical" in shortage_risk_map.get(kv[0], "") else 1, -kv[1]),
        )
        for (dst_h, dst_bg), req_qty in sorted_shortages:
            needed = req_qty
            candidates = []
            for (src_h, src_bg), avail in rem_surplus.items():
                if src_h == dst_h or avail <= 0:
                    continue
                ok, mtype = is_component_compatible(src_bg, dst_bg, component)
                if not ok or (not allow_compatible_substitutes and mtype != "Exact Match"):
                    continue
                route = get_route_metrics(hosp_meta[src_h], hosp_meta[dst_h])
                candidates.append((0 if mtype == "Exact Match" else 1, route["distance_km"], src_h, src_bg, route))
            candidates.sort()
            for _, _, src_h, src_bg, route in candidates:
                if needed <= 0:
                    break
                qty = min(needed, rem_surplus[(src_h, src_bg)], route["capacity_units"])
                if qty > 0:
                    rem_surplus[(src_h, src_bg)] -= qty
                    needed -= qty
                    recommendations.append(
                        _format_recommendation(
                            src_h=src_h,
                            dst_h=dst_h,
                            src_bg=src_bg,
                            dst_bg=dst_bg,
                            component=component,
                            qty=qty,
                            surplus_avail=surplus_cap[(src_h, src_bg)],
                            shortage_need=req_qty,
                            risk_lvl=shortage_risk_map.get((dst_h, dst_bg), "Medium Risk"),
                            shelf_days=best_shelf_life.get((src_h, src_bg), min_viable_shelf_days),
                            expiry_date=best_expiry_date.get((src_h, src_bg), ""),
                            source_available=source_avail_map.get((src_h, src_bg), 0),
                            source_reserve=source_reserve_map.get((src_h, src_bg), 0),
                            route=route,
                        )
                    )

    # Rank recommendations by priority score descending
    recommendations.sort(key=lambda r: (-r["_score"], r["Distance (km)"]))
    for idx, rec in enumerate(recommendations, 1):
        rec["Rank"] = idx
        rec["Transfer ID"] = f"RDB-{idx:03d}"
        rec.pop("_score", None)

    rec_df = pd.DataFrame(recommendations)
    if not rec_df.empty and existing_decisions_df is not None and not existing_decisions_df.empty:
        dec_map = existing_decisions_df.set_index("transfer_key").to_dict(orient="index")
        rec_df["Admin Status"] = rec_df["Transfer Key"].map(
            lambda k: dec_map[k]["status"] if k in dec_map else "Pending Review"
        )
        rec_df["Reviewer Notes"] = rec_df["Transfer Key"].map(
            lambda k: dec_map[k].get("notes", "") if k in dec_map else ""
        )
    elif not rec_df.empty:
        rec_df["Admin Status"] = "Pending Review"
        rec_df["Reviewer Notes"] = ""

    total_rec_units = int(rec_df["Recommended Units"].sum()) if not rec_df.empty else 0
    total_shortage = int(sum(shortage_req.values()))
    coverage_pct = round((total_rec_units / total_shortage * 100.0), 1) if total_shortage > 0 else 100.0

    return {
        "solver_used": solver_name,
        "recommendations_df": rec_df,
        "surplus_summary_df": network_df[network_df["Surplus Units"] > 0].sort_values("Surplus Units", ascending=False).copy(),
        "shortage_summary_df": network_df[network_df["Shortage Units"] > 0].sort_values("Shortage Units", ascending=False).copy(),
        "total_recommended_units": total_rec_units,
        "total_shortage_units": total_shortage,
        "shortage_coverage_pct": min(100.0, coverage_pct),
        "clinical_notice": CLINICAL_SAFETY_NOTICE,
    }


def _format_recommendation(
    src_h: str,
    dst_h: str,
    src_bg: str,
    dst_bg: str,
    component: str,
    qty: int,
    surplus_avail: int,
    shortage_need: int,
    risk_lvl: str,
    shelf_days: int,
    route: Dict[str, Any],
    expiry_date: str = "",
    source_available: int = 0,
    source_reserve: int = 0,
) -> Dict[str, Any]:
    """Formats a single ranked redistribution recommendation with a transparent rationale."""
    _, match_type = is_component_compatible(src_bg, dst_bg, component)
    if "Critical" in risk_lvl:
        priority = "🔴 Critical Priority"
        base_score = 300
    elif "High" in risk_lvl:
        priority = "🟠 High Priority"
        base_score = 200
    else:
        priority = "🟡 Medium Priority"
        base_score = 100

    if not expiry_date:
        expiry_date = (datetime.now().date() + timedelta(days=int(shelf_days))).strftime("%Y-%m-%d")

    score = base_score + qty + (20 if match_type == "Exact Match" else 0) - route["distance_km"] * 0.2
    key_raw = f"{src_h}|{dst_h}|{src_bg}|{dst_bg}|{component}"
    t_key = hashlib.sha1(key_raw.encode("utf-8")).hexdigest()[:12]

    reason = (
        f"{dst_h} faces a {risk_lvl} ({shortage_need}u {component} deficit for {dst_bg}). "
        f"{src_h} holds {source_available}u {src_bg} on hand (min reserve {source_reserve}u; "
        f"{surplus_avail}u transferable {component} surplus, shelf life ~{shelf_days}d, exp {expiry_date}). "
        f"{match_type} transfer over {route['distance_km']} km (~{route['transit_time_min']} mins, "
        f"vehicle cap {route['capacity_units']}u)."
    )

    return {
        "Rank": 0,
        "Transfer ID": "",
        "Transfer Key": t_key,
        "Priority": priority,
        "Source Hospital": src_h,
        "Destination Hospital": dst_h,
        "Source Group": src_bg,
        "Needed Group": dst_bg,
        "Component": component,
        "Compatibility": match_type,
        "Recommended Units": int(qty),
        "Source Available": int(source_available),
        "Source Reserve": int(source_reserve),
        "Shelf Life (Days)": int(shelf_days),
        "Expiry Date": expiry_date,
        "Distance (km)": route["distance_km"],
        "Transit Time (mins)": route["transit_time_min"],
        "Route Capacity (Units)": route["capacity_units"],
        "Recommendation Reason": reason,
        "_score": score,
    }


def apply_approved_transfer_to_state(
    network_state: Dict[str, Any],
    source_hospital: str,
    destination_hospital: str,
    source_group: str,
    needed_group: str,
    component: str,
    units: int,
    min_viable_shelf_days: int = 3,
) -> Dict[str, Any]:
    """
    Validates reserve and availability constraints before applying an administrator-approved
    transfer to the demonstration network state and FEFO component batch ledger.
    Raises ValueError if the transfer would breach source safety reserve or available stock.
    """
    qty = int(units)
    if qty <= 0:
        raise ValueError("Transfer quantity must be positive.")

    ndf = network_state["network_df"].copy()
    bdf = network_state["batches_df"].copy() if "batches_df" in network_state else pd.DataFrame()

    src_m = (ndf["Hospital"] == source_hospital) & (ndf["Blood Group"] == source_group)
    dst_m = (ndf["Hospital"] == destination_hospital) & (ndf["Blood Group"] == needed_group)

    if not src_m.any():
        raise ValueError(f"Source record ({source_hospital}, {source_group}) not found.")
    if not dst_m.any():
        raise ValueError(f"Destination record ({destination_hospital}, {needed_group}) not found.")

    src_avail = int(ndf.loc[src_m, "Available Units"].iloc[0])
    src_reserve = int(ndf.loc[src_m, "Safety Reserve"].iloc[0])
    transferable = max(0, src_avail - src_reserve)
    if qty > transferable:
        raise ValueError(
            f"Constraint violation: transferring {qty}u from {source_hospital} ({source_group}) "
            f"would breach safety reserve ({src_reserve}u; max transferable is {transferable}u)."
        )

    # Update source & destination available stock and recalculate surplus/shortage/risk
    new_src_avail = src_avail - qty
    ndf.loc[src_m, "Available Units"] = new_src_avail
    ndf.loc[src_m, "Surplus Units"] = max(0, new_src_avail - src_reserve)
    src_pred = int(ndf.loc[src_m, "7-Day Predicted Demand"].iloc[0])
    ndf.loc[src_m, "Shortage Units"] = max(0, max(src_reserve, src_pred) - new_src_avail)

    dst_avail = int(ndf.loc[dst_m, "Available Units"].iloc[0])
    dst_reserve = int(ndf.loc[dst_m, "Safety Reserve"].iloc[0])
    dst_pred = int(ndf.loc[dst_m, "7-Day Predicted Demand"].iloc[0])
    new_dst_avail = dst_avail + qty
    ndf.loc[dst_m, "Available Units"] = new_dst_avail
    ndf.loc[dst_m, "Surplus Units"] = max(0, new_dst_avail - dst_reserve)
    ndf.loc[dst_m, "Shortage Units"] = max(0, max(dst_reserve, dst_pred) - new_dst_avail)

    for mask, avail_val, pred_val, res_val in [
        (src_m, new_src_avail, src_pred, src_reserve),
        (dst_m, new_dst_avail, dst_pred, dst_reserve),
    ]:
        if avail_val == 0 or avail_val < pred_val * 0.5:
            risk_lvl = "Critical Risk"
        elif avail_val < pred_val or avail_val <= res_val:
            risk_lvl = "High Risk"
        elif avail_val < pred_val * 1.3:
            risk_lvl = "Medium Risk"
        else:
            risk_lvl = "Low Risk"
        ndf.loc[mask, "Shortage Risk"] = risk_lvl

    # Update FEFO component batches if available
    if not bdf.empty:
        rem = qty
        src_b_idx = bdf[
            (bdf["Hospital"] == source_hospital)
            & (bdf["Blood Group"] == source_group)
            & (bdf["Component"] == component)
            & (bdf["Remaining Shelf Life (Days)"] >= min_viable_shelf_days)
        ].sort_values("Remaining Shelf Life (Days)").index
        moved_shelf = min_viable_shelf_days
        moved_exp = (datetime.now().date() + timedelta(days=moved_shelf)).strftime("%Y-%m-%d")
        for idx in src_b_idx:
            if rem <= 0:
                break
            b_units = int(bdf.loc[idx, "Units"])
            take = min(rem, b_units)
            if take > 0:
                bdf.loc[idx, "Units"] = b_units - take
                moved_shelf = int(bdf.loc[idx, "Remaining Shelf Life (Days)"])
                moved_exp = str(bdf.loc[idx, "Expiry Date"])
                rem -= take
        bdf = bdf[bdf["Units"] > 0].reset_index(drop=True)
        bdf = pd.concat(
            [
                bdf,
                pd.DataFrame(
                    [
                        {
                            "Hospital": destination_hospital,
                            "Blood Group": needed_group,
                            "Component": component,
                            "Units": qty,
                            "Remaining Shelf Life (Days)": moved_shelf,
                            "Expiry Date": moved_exp,
                        }
                    ]
                ),
            ],
            ignore_index=True,
        )

    return {
        "hospitals": network_state["hospitals"],
        "network_df": ndf,
        "batches_df": bdf,
    }
