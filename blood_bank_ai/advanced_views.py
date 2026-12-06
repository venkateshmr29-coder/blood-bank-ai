"""
Dedicated Streamlit Views for BloodGrid AI Advanced Modules:
1. AI Demand Intelligence (Feature 1)
2. Smart Inventory Redistribution (Feature 2)
3. Blood Network Digital Twin & Emergency Scenario Simulator (Feature 3)
"""

from typing import Any, Dict, Optional
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from blood_bank_ai.data import update_inventory_units
from blood_bank_ai.db import (
    clear_redistribution_decisions,
    get_audit_events,
    get_redistribution_decisions,
    get_simulation_runs,
    save_redistribution_decision,
    save_simulation_run,
)
from blood_bank_ai.demand_intelligence import (
    BLOOD_GROUPS,
    compute_network_demand_intelligence,
)
from blood_bank_ai.digital_twin import (
    DIGITAL_TWIN_SCENARIOS,
    run_digital_twin_simulation,
)
from blood_bank_ai.redistribution import (
    CLINICAL_SAFETY_NOTICE,
    COMPONENTS,
    apply_approved_transfer_to_state,
    build_demonstration_network_state,
    optimize_blood_redistribution,
)


def _risk_card_colors(risk_level: str):
    if risk_level == "Critical Risk":
        return "#fdecea", "#b71c1c", "#7f0000"
    if risk_level == "High Risk":
        return "#fff3e0", "#e65100", "#bf360c"
    if risk_level == "Medium Risk":
        return "#fffde7", "#f9a825", "#8d6e00"
    return "#e8f5e9", "#2e7d32", "#1b5e20"


@st.cache_data(show_spinner=False)
def _cached_demand_intelligence(
    demand_df: pd.DataFrame,
    inventory_df: pd.DataFrame,
    hospital_requests_df: pd.DataFrame,
    selected_model: str = "Weighted Ensemble (AI Stacking)",
    confidence_level: float = 0.95,
):
    return compute_network_demand_intelligence(
        demand_df=demand_df,
        inventory_df=inventory_df,
        hospital_requests_df=hospital_requests_df,
        selected_model=selected_model,
        confidence_level=confidence_level,
    )


@st.cache_data(show_spinner=False)
def _cached_network_state(
    inventory_df: pd.DataFrame,
    demand_df: pd.DataFrame,
    facility_name: str,
    include_demo: bool,
    selected_model: str = "Weighted Ensemble (AI Stacking)",
):
    return build_demonstration_network_state(
        active_inventory_df=inventory_df,
        active_demand_df=demand_df,
        active_facility_name=facility_name,
        include_demo_hospitals=include_demo,
        selected_model=selected_model,
    )


def render_ai_demand_intelligence_page(
    demand_df: pd.DataFrame,
    inventory_df: pd.DataFrame,
    hospital_requests_df: pd.DataFrame,
    selected_blood_group: str,
    forecast_horizon: int = 7,
    selected_model: str = "Weighted Ensemble (AI Stacking)",
    confidence_level: float = 0.95,
    precomputed_di: Optional[Dict[str, Any]] = None,
) -> None:
    """Renders Feature 1: AI Blood Shortage Prediction & Demand Intelligence."""
    st.subheader("🧠 AI Demand Intelligence — 7 / 14 / 30-Day Shortage Prediction")
    st.markdown(
        f"Evaluates all 8 blood groups individually using **{selected_model}** "
        "(chronological Train / Validation / Held-Out Test split benchmarked against a Historical-Average Baseline), "
        "current inventory levels, expiring stock, confidence bounds, and demand anomaly alerts."
    )

    if demand_df is None or demand_df.empty:
        st.warning("⚠️ No historical demand dataset is currently loaded. Please load a dataset or add records in Live Data Studio.")
        return

    if precomputed_di is not None:
        di = precomputed_di
    else:
        with st.spinner("Computing 7-, 14-, and 30-day blood group demand intelligence..."):
            di = _cached_demand_intelligence(
                demand_df=demand_df,
                inventory_df=inventory_df,
                hospital_requests_df=hospital_requests_df,
                selected_model=selected_model,
                confidence_level=confidence_level,
            )

    summary_df = di["summary_df"].copy()
    risk_counts = di["risk_counts"]

    # Active horizon demand column
    active_horizon_col = f"{forecast_horizon}-Day Demand"
    if active_horizon_col not in summary_df.columns:
        summary_df[active_horizon_col] = [
            int(round(float(di["group_results"][bg]["forecast_30d_df"].head(forecast_horizon)["predicted_units"].sum())))
            for bg in summary_df["Blood Group"]
        ]
        summary_df[f"{forecast_horizon}-Day Net Balance"] = (
            summary_df["Available Stock"] - summary_df[active_horizon_col]
        )

    # KPI Banner
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Stock On Hand", f"{di['total_available_stock']:,} units")
    k2.metric("7-Day Predicted Demand", f"{di['total_7d_demand']:,} units")
    k3.metric("14-Day Predicted Demand", f"{di['total_14d_demand']:,} units")
    k4.metric("30-Day Predicted Demand", f"{di['total_30d_demand']:,} units")
    k5.metric(
        "High / Critical Risk Groups",
        f"{risk_counts['Critical Risk'] + risk_counts['High Risk']} / 8",
        delta=f"{risk_counts['Critical Risk']} Critical, {risk_counts['High Risk']} High",
        delta_color="inverse" if (risk_counts["Critical Risk"] + risk_counts["High Risk"]) > 0 else "normal",
    )

    # Shortage Warning Cards
    st.markdown("### 🚨 Shortage Warning Cards & Risk Alerts")
    alert_groups = di["alert_groups"]
    if alert_groups:
        cols = st.columns(2)
        for idx, grp in enumerate(alert_groups):
            bg_col, border_col, text_col = _risk_card_colors(grp["risk_level"])
            with cols[idx % 2]:
                st.markdown(
                    f"""
                    <div style="background:{bg_col}; border-left:5px solid {border_col}; border-radius:8px; padding:12px 14px; margin-bottom:10px;">
                        <div style="display:flex; justify-content:space-between; align-items:center;">
                            <span style="font-size:1.05rem; font-weight:700; color:{text_col};">🩸 Blood Group {grp['blood_group']} — {grp['risk_badge']}</span>
                            <span style="font-size:0.82rem; font-weight:600; color:#444;">Supply: {grp['days_of_supply']}d | Stock: {grp['available_units']}u</span>
                        </div>
                        <div style="font-size:0.86rem; color:#222; margin-top:6px;">
                            <b>7d:</b> {grp['pred_7d']}u (Net {grp['projected_net_7d']:+d}u) •
                            <b>14d:</b> {grp['pred_14d']}u (Net {grp['projected_net_14d']:+d}u) •
                            <b>30d:</b> {grp['pred_30d']}u (Net {grp['projected_net_30d']:+d}u)
                        </div>
                        <div style="font-size:0.83rem; color:#333; margin-top:6px;">{grp['explanation']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
    else:
        st.success("✅ **Zero High or Critical Shortages Projected:** All 8 blood groups maintain adequate 7-day buffer coverage.")

    # Predicted Demand vs Available Stock Chart
    st.markdown("### 📊 Predicted Demand vs Available Inventory Across All 8 Blood Groups")
    horizon_options = ["7-Day", "14-Day", "30-Day"]
    col_map = {"7-Day": "7-Day Demand", "14-Day": "14-Day Demand", "30-Day": "30-Day Demand"}
    if forecast_horizon not in (7, 14, 30):
        custom_lbl = f"{forecast_horizon}-Day (Active)"
        horizon_options = [custom_lbl] + horizon_options
        col_map[custom_lbl] = active_horizon_col
        default_idx = 0
    else:
        default_idx = {7: 0, 14: 1, 30: 2}[forecast_horizon]

    horizon_choice = st.radio(
        "Select Forecast Horizon for Comparison",
        horizon_options,
        index=default_idx,
        horizontal=True,
        key="di_horizon_radio",
    )
    demand_col = col_map[horizon_choice]

    chart_df = summary_df[["Blood Group", "Available Stock", demand_col, "Risk Tier"]].melt(
        id_vars=["Blood Group", "Risk Tier"],
        value_vars=["Available Stock", demand_col],
        var_name="Metric",
        value_name="Units",
    )
    fig_vs = px.bar(
        chart_df,
        x="Blood Group",
        y="Units",
        color="Metric",
        barmode="group",
        title=f"Available Stock vs {horizon_choice} Predicted Demand by Blood Group",
        color_discrete_map={"Available Stock": "#2e7d32", demand_col: "#c62828"},
        text_auto=True,
    )
    fig_vs.update_layout(height=370, xaxis_title="Blood Group", yaxis_title="Blood Units")
    st.plotly_chart(fig_vs, use_container_width=True)

    # Multi-horizon comparison matrix table
    st.markdown("### 📋 Blood Group-Wise 7 / 14 / 30-Day Forecast & Shortage Risk Table")
    display_cols = [
        "Blood Group",
        "Available Stock",
        "Pending Req",
        "7-Day Demand",
        "14-Day Demand",
        "30-Day Demand",
        "7-Day Net Balance",
        "Days of Supply",
        "Expiring (<3d)",
        "Anomalies",
        "Shortage Risk",
        "Forecast Engine",
    ]
    st.dataframe(summary_df[display_cols], use_container_width=True, hide_index=True)

    # Detailed Explanation & Validation Section
    st.markdown("### 🔍 Per-Group Trajectory, Confidence Intervals, Model Benchmark & Anomalies")
    focus_bg = st.selectbox(
        "Inspect Blood Group Forecast & Drivers",
        BLOOD_GROUPS,
        index=BLOOD_GROUPS.index(selected_blood_group) if selected_blood_group in BLOOD_GROUPS else 0,
        key="di_focus_bg",
    )
    grp_res = di["group_results"][focus_bg]

    if grp_res.get("reliability_warning"):
        st.warning(f"⚠️ **Model Reliability / Dataset Limitation ({focus_bg}):** {grp_res['reliability_warning']}")

    c_d1, c_d2 = st.columns([1.6, 1.0])
    with c_d1:
        hist_slice = demand_df[demand_df["blood_group"] == focus_bg].sort_values("date").tail(45)
        fc_df = grp_res["forecast_30d_df"]
        fig_traj = go.Figure()
        if not hist_slice.empty:
            fig_traj.add_trace(
                go.Scatter(
                    x=hist_slice["date"],
                    y=hist_slice["demand_units"],
                    mode="lines+markers",
                    name="Historical Demand",
                    line=dict(color="#495057", width=2),
                    marker=dict(size=4),
                )
            )
        if "upper_bound" in fc_df.columns and "lower_bound" in fc_df.columns:
            fig_traj.add_trace(
                go.Scatter(
                    x=fc_df["date"],
                    y=fc_df["upper_bound"],
                    mode="lines",
                    line=dict(width=0),
                    showlegend=False,
                    name="Upper Confidence",
                )
            )
            fig_traj.add_trace(
                go.Scatter(
                    x=fc_df["date"],
                    y=fc_df["lower_bound"],
                    mode="lines",
                    line=dict(width=0),
                    fill="tonexty",
                    fillcolor="rgba(183, 28, 28, 0.14)",
                    showlegend=True,
                    name=f"{int(confidence_level * 100)}% Confidence Band",
                )
            )
        fig_traj.add_trace(
            go.Scatter(
                x=fc_df["date"],
                y=fc_df["predicted_units"],
                mode="lines+markers",
                name=f"30d Forecast ({grp_res['method_used']})",
                line=dict(color="#b71c1c", width=3),
                marker=dict(size=5),
            )
        )
        fig_traj.add_trace(
            go.Scatter(
                x=fc_df["date"],
                y=fc_df["baseline_units"],
                mode="lines",
                name="Historical-Average Baseline",
                line=dict(color="#1565c0", width=2, dash="dash"),
            )
        )
        fig_traj.update_layout(
            title=f"30-Day Daily Demand Forecast vs Historical Average — {focus_bg}",
            xaxis_title="Date",
            yaxis_title="Daily Units",
            height=350,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_traj, use_container_width=True)

    with c_d2:
        st.markdown(f"#### Why `{focus_bg}` is **{grp_res['risk_badge']}**")
        st.info(grp_res["explanation"])
        st.caption(f"**Validation Note:** {grp_res['method_note']}")
        if grp_res["is_ml_model"]:
            m1, m2 = st.columns(2)
            m1.metric(
                "Test MAE (vs Base)",
                f"{grp_res['ml_mae']:.2f}",
                f"Train: {grp_res['train_mae']:.2f} | Base: {grp_res['baseline_mae']:.2f}",
            )
            m2.metric(
                "Test RMSE / R²",
                f"{grp_res['ml_rmse']:.2f}",
                f"Test R²: {grp_res['ml_r2']:.2f} (Train: {grp_res['train_r2']:.2f})",
            )
            imp_df = grp_res["feature_importance_df"]
            if not imp_df.empty:
                imp_col = "Importance (%)" if "Importance (%)" in imp_df.columns else "ImportancePct"
                if imp_col not in imp_df.columns:
                    imp_col = "Importance"
                fig_f = px.bar(
                    imp_df.head(6),
                    x=imp_col,
                    y="Feature",
                    orientation="h",
                    title="Top Forecast Signal Drivers",
                    color=imp_col,
                    color_continuous_scale="Reds",
                )
                fig_f.update_layout(height=210, margin=dict(l=10, r=10, t=35, b=10), yaxis=dict(autorange="reversed"), showlegend=False)
                st.plotly_chart(fig_f, use_container_width=True)
        else:
            st.warning(
                "ℹ️ **Transparent Fallback Notice:** Fewer than 30 chronological observations were available, "
                "so no ML model accuracy is reported and no metrics are fabricated."
            )

    anomalies_df = grp_res.get("anomalies_df", pd.DataFrame())
    if anomalies_df is not None and not anomalies_df.empty:
        with st.expander(f"🚨 Demand Anomaly Alerts for {focus_bg} ({len(anomalies_df)} events)", expanded=False):
            st.dataframe(anomalies_df, use_container_width=True, hide_index=True)

    with st.expander("📐 Chronological Train / Validation / Held-Out Test Benchmark (All 8 Blood Groups)", expanded=False):
        st.dataframe(di["benchmark_df"], use_container_width=True, hide_index=True)


def render_smart_redistribution_page(
    demand_df: pd.DataFrame,
    inventory_df: pd.DataFrame,
    facility_name: str,
    selected_model: str = "Weighted Ensemble (AI Stacking)",
    active_di_result: Optional[Dict[str, Any]] = None,
) -> None:
    """Renders Feature 2: Intelligent Blood Inventory Redistribution."""
    st.subheader("🚚 Smart Inventory Redistribution (OR-Tools Optimizer)")

    st.warning(f"⚕️ **{CLINICAL_SAFETY_NOTICE}**")
    st.info(
        "🧪 **Demonstration Multi-Hospital Network Mode:** Combines Hugging Face facility stock snapshots "
        "(`National Blood Centre`, `District Hospital`, `Rural Hospital`) with clearly-labelled **Demonstration Logistics Metadata** "
        "(GPS coordinates, road distances, courier capacities, component shelf-life batches, and 2 specialty demo hospitals)."
    )

    c_ctrl1, c_ctrl2, c_ctrl3, c_ctrl4, c_ctrl5 = st.columns([1.1, 1.1, 1.1, 1.1, 1.0])
    with c_ctrl1:
        comp_choice = st.selectbox("Blood Component", COMPONENTS, index=0, key="rdb_component")
    with c_ctrl2:
        min_shelf = st.slider(
            "Min Viable Shelf Life (Days)",
            min_value=2,
            max_value=14,
            value=2 if comp_choice == "Platelets" else 3,
            key="rdb_min_shelf",
        )
    with c_ctrl3:
        allow_compat = st.checkbox("Allow Compatible Substitutes", value=True, key="rdb_allow_compat")
    with c_ctrl4:
        include_demo = st.checkbox("Include 2 Demo Specialty Hospitals", value=True, key="rdb_inc_demo")
    with c_ctrl5:
        user_role = st.selectbox("Active Role", ["Administrator", "Clinical Viewer"], key="rdb_role")

    # Initialize or refresh demonstration network state when upstream data/facility changes
    # Exclude self-triggered approved-transfer inventory syncs via rdb_internal_sync_sig
    state_sig = f"{facility_name}|{include_demo}|{selected_model}|{len(inventory_df)}|{int(inventory_df['available_units'].sum())}|{len(demand_df)}"
    opt_sig = f"{state_sig}|{comp_choice}|{min_shelf}|{allow_compat}"
    if (
        "rdb_network_state" not in st.session_state
        or (
            st.session_state.get("rdb_state_sig") != state_sig
            and st.session_state.get("rdb_internal_sync_sig") != state_sig
        )
    ):
        base_net = build_demonstration_network_state(
            active_inventory_df=inventory_df,
            active_demand_df=demand_df,
            active_facility_name=facility_name,
            include_demo_hospitals=include_demo,
            selected_model=selected_model,
            active_di_result=active_di_result,
        )
        st.session_state["rdb_network_state"] = {
            "hospitals": base_net["hospitals"],
            "network_df": base_net["network_df"].copy(),
            "batches_df": base_net["batches_df"].copy(),
        }
        st.session_state["rdb_state_sig"] = state_sig
        st.session_state.pop("rdb_opt_snapshot", None)

    c_btn1, c_btn2 = st.columns([1, 1])
    with c_btn1:
        if st.button("🔄 Reset Demonstration Network & Decision Log", key="rdb_reset_btn", use_container_width=True):
            clear_redistribution_decisions()
            base_net = build_demonstration_network_state(
                active_inventory_df=inventory_df,
                active_demand_df=demand_df,
                active_facility_name=facility_name,
                include_demo_hospitals=include_demo,
                selected_model=selected_model,
                active_di_result=active_di_result,
            )
            st.session_state["rdb_network_state"] = {
                "hospitals": base_net["hospitals"],
                "network_df": base_net["network_df"].copy(),
                "batches_df": base_net["batches_df"].copy(),
            }
            st.session_state["rdb_state_sig"] = state_sig
            st.session_state.pop("rdb_opt_snapshot", None)
            st.success("Demonstration network inventories and review log reset.")
            st.rerun()
    with c_btn2:
        if st.button("🧮 Re-Optimize Remaining Shortages", key="rdb_reopt_btn", use_container_width=True):
            st.session_state.pop("rdb_opt_snapshot", None)
            st.rerun()

    net_state = st.session_state["rdb_network_state"]
    decisions_df = get_redistribution_decisions()

    # Keep ranked recommendations stable during Approve/Reject review unless user explicitly re-optimizes
    if "rdb_opt_snapshot" not in st.session_state or st.session_state.get("rdb_opt_sig") != opt_sig:
        st.session_state["rdb_opt_snapshot"] = optimize_blood_redistribution(
            network_state=net_state,
            component=comp_choice,
            allow_compatible_substitutes=allow_compat,
            min_viable_shelf_days=min_shelf,
            existing_decisions_df=decisions_df,
        )
        st.session_state["rdb_opt_sig"] = opt_sig

    opt = dict(st.session_state["rdb_opt_snapshot"])
    st.session_state["last_redistribution_summary"] = {
        "solver_used": opt["solver_used"],
        "total_transfers": len(opt["recommendations_df"]),
        "total_recommended_units": opt["total_recommended_units"],
        "total_shortage_units": opt["total_shortage_units"],
        "shortage_coverage_pct": opt["shortage_coverage_pct"],
    }

    rec_df = opt["recommendations_df"].copy()
    if not rec_df.empty:
        if decisions_df is not None and not decisions_df.empty:
            dec_map = decisions_df.set_index("transfer_key").to_dict(orient="index")
            rec_df["Admin Status"] = rec_df["Transfer Key"].map(
                lambda k: dec_map[k]["status"] if k in dec_map else "Pending Review"
            )
            rec_df["Reviewer Notes"] = rec_df["Transfer Key"].map(
                lambda k: dec_map[k].get("notes", "") if k in dec_map else ""
            )
        else:
            rec_df["Admin Status"] = "Pending Review"
            rec_df["Reviewer Notes"] = ""

    # Refresh surplus/shortage summary from live net_state so approved stock movements reflect immediately
    live_ndf = net_state["network_df"]
    surplus_df = live_ndf[live_ndf["Surplus Units"] > 0].sort_values("Surplus Units", ascending=False).copy()
    shortage_df = live_ndf[live_ndf["Shortage Units"] > 0].sort_values("Shortage Units", ascending=False).copy()

    # KPI Row
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Optimization Engine", "OR-Tools MILP" if "OR-Tools" in opt["solver_used"] else "Greedy Fallback")
    k2.metric("Proposed Transfers", f"{len(rec_df)} routes")
    k3.metric("Recommended Units", f"{opt['total_recommended_units']} units")
    k4.metric("Shortage Units Identified", f"{opt['total_shortage_units']} units")
    k5.metric("Projected Shortage Coverage", f"{opt['shortage_coverage_pct']:.1f}%")

    # Hospital-wise inventory overview chart
    st.markdown("### 🏥 Hospital-Wise Inventory vs 7-Day Predicted Requirement")
    hosp_agg = (
        net_state["network_df"]
        .groupby(["Hospital", "Data Origin"], as_index=False)[["Available Units", "7-Day Predicted Demand", "Surplus Units", "Shortage Units"]]
        .sum()
    )
    fig_hosp = px.bar(
        hosp_agg.melt(id_vars=["Hospital", "Data Origin"], value_vars=["Available Units", "7-Day Predicted Demand"], var_name="Metric", value_name="Units"),
        x="Hospital",
        y="Units",
        color="Metric",
        barmode="group",
        title="Hospital-Wise Available Stock vs 7-Day Predicted Demand",
        color_discrete_map={"Available Units": "#1565c0", "7-Day Predicted Demand": "#c62828"},
        text_auto=True,
    )
    fig_hosp.update_layout(height=340)
    st.plotly_chart(fig_hosp, use_container_width=True)

    c_sur, c_sho = st.columns(2)
    with c_sur:
        st.markdown("#### 🟢 Surplus Stock Identification")
        if not surplus_df.empty:
            st.dataframe(
                surplus_df[["Hospital", "Blood Group", "Available Units", "Safety Reserve", "Surplus Units", "Data Origin"]].head(15),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No surplus units above hospital safety reserves.")

    with c_sho:
        st.markdown("#### 🔴 Shortage Hospital Identification")
        if not shortage_df.empty:
            st.dataframe(
                shortage_df[["Hospital", "Blood Group", "Available Units", "7-Day Predicted Demand", "Shortage Units", "Shortage Risk"]].head(15),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.success("No hospital shortages detected for current thresholds.")

    # Ranked Redistribution Recommendations + Approve / Reject Workflow
    st.markdown(f"### 📋 Ranked Redistribution Recommendations ({comp_choice})")
    if rec_df.empty:
        st.success("✅ No inter-hospital transfers needed or no viable surplus matches constraints.")
    else:
        show_cols = [
            "Rank",
            "Transfer ID",
            "Priority",
            "Source Hospital",
            "Destination Hospital",
            "Source Group",
            "Needed Group",
            "Compatibility",
            "Recommended Units",
            "Source Available",
            "Source Reserve",
            "Expiry Date",
            "Shelf Life (Days)",
            "Transit Time (mins)",
            "Admin Status",
        ]
        show_cols = [c for c in show_cols if c in rec_df.columns]
        st.dataframe(rec_df[show_cols], use_container_width=True, hide_index=True)

        st.markdown("#### 🛡️ Administrator Review, Explanation & Approval Queue")
        for _, row in rec_df.head(12).iterrows():
            status_str = row["Admin Status"]
            header_lbl = (
                f"#{row['Rank']} {row['Transfer ID']} | {row['Priority']} | "
                f"{row['Recommended Units']}u {row['Source Group']}→{row['Needed Group']} ({row['Component']}) | "
                f"{row['Source Hospital']} → {row['Destination Hospital']} [{status_str}]"
            )
            with st.expander(header_lbl, expanded=(row["Rank"] <= 3 and status_str == "Pending Review")):
                st.write(f"**Optimization Rationale:** {row['Recommendation Reason']}")
                c_meta1, c_meta2, c_meta3, c_meta4 = st.columns(4)
                c_meta1.metric("Compatibility", row["Compatibility"])
                c_meta2.metric("Shelf Life / Expiry", f"{row['Shelf Life (Days)']}d ({row.get('Expiry Date', 'N/A')})")
                c_meta3.metric("Distance / Time", f"{row['Distance (km)']} km / {row['Transit Time (mins)']}m")
                c_meta4.metric("Route Capacity", f"{row['Route Capacity (Units)']} units")

                if status_str == "Approved":
                    st.success("✅ **Approved & Applied:** Demonstration network inventory and audit log have been updated.")
                elif user_role == "Administrator":
                    note_val = st.text_input(
                        "Administrator Review Note (Optional)",
                        value=row.get("Reviewer Notes", ""),
                        key=f"rdb_note_{row['Transfer Key']}",
                    )
                    b_app, b_rej, _ = st.columns([1, 1, 2])
                    with b_app:
                        if st.button("✅ Approve Transfer", key=f"rdb_app_{row['Transfer Key']}", type="primary", use_container_width=True):
                            try:
                                updated_net = apply_approved_transfer_to_state(
                                    network_state=net_state,
                                    source_hospital=row["Source Hospital"],
                                    destination_hospital=row["Destination Hospital"],
                                    source_group=row["Source Group"],
                                    needed_group=row["Needed Group"],
                                    component=row["Component"],
                                    units=int(row["Recommended Units"]),
                                    min_viable_shelf_days=min_shelf,
                                )
                                save_redistribution_decision(
                                    transfer_key=row["Transfer Key"],
                                    transfer_id=row["Transfer ID"],
                                    source_hospital=row["Source Hospital"],
                                    destination_hospital=row["Destination Hospital"],
                                    blood_group=row["Source Group"],
                                    component=row["Component"],
                                    units=int(row["Recommended Units"]),
                                    priority=row["Priority"],
                                    status="Approved",
                                    reason=row["Recommendation Reason"],
                                    notes=note_val,
                                )
                                st.session_state["rdb_network_state"] = updated_net

                                # Synchronize active facility's live dashboard inventory if involved in transfer
                                updated_inv = st.session_state["active_inventory_df"].copy()
                                inv_changed = False
                                qty = int(row["Recommended Units"])
                                if row["Source Hospital"] == facility_name:
                                    cur_u = int(updated_inv.loc[updated_inv["blood_group"] == row["Source Group"], "available_units"].iloc[0])
                                    updated_inv = update_inventory_units(
                                        updated_inv, row["Source Group"], available_units=max(0, cur_u - qty)
                                    )
                                    inv_changed = True
                                if row["Destination Hospital"] == facility_name:
                                    cur_u = int(updated_inv.loc[updated_inv["blood_group"] == row["Needed Group"], "available_units"].iloc[0])
                                    updated_inv = update_inventory_units(
                                        updated_inv, row["Needed Group"], available_units=cur_u + qty
                                    )
                                    inv_changed = True
                                if inv_changed:
                                    st.session_state["active_inventory_df"] = updated_inv
                                    st.session_state["data_modified"] = True
                                    st.session_state["last_change_event"] = (
                                        f"Approved transfer {row['Transfer ID']}: {qty}u {row['Source Group']} "
                                        f"({row['Source Hospital']} -> {row['Destination Hospital']})"
                                    )
                                    new_sig = (
                                        f"{facility_name}|{include_demo}|{selected_model}|"
                                        f"{len(updated_inv)}|{int(updated_inv['available_units'].sum())}|{len(demand_df)}"
                                    )
                                    st.session_state["rdb_internal_sync_sig"] = new_sig
                                    st.session_state["rdb_state_sig"] = new_sig
                                    st.session_state["rdb_opt_sig"] = f"{new_sig}|{comp_choice}|{min_shelf}|{allow_compat}"

                                st.success(
                                    f"Approved {row['Transfer ID']} (Demonstration stock updated; clinical release requires blood-bank verification)."
                                )
                                st.rerun()
                            except ValueError as err:
                                st.error(f"⚠️ Cannot approve transfer: {err}")
                    with b_rej:
                        if st.button("❌ Reject Transfer", key=f"rdb_rej_{row['Transfer Key']}", use_container_width=True):
                            save_redistribution_decision(
                                transfer_key=row["Transfer Key"],
                                transfer_id=row["Transfer ID"],
                                source_hospital=row["Source Hospital"],
                                destination_hospital=row["Destination Hospital"],
                                blood_group=row["Source Group"],
                                component=row["Component"],
                                units=int(row["Recommended Units"]),
                                priority=row["Priority"],
                                status="Rejected",
                                reason=row["Recommendation Reason"],
                                notes=note_val,
                            )
                            st.warning(f"Rejected {row['Transfer ID']}.")
                            st.rerun()
                else:
                    st.caption("Switch Active Role to **Administrator** to Approve or Reject transfer recommendations.")

    with st.expander("🗄️ Persisted Redistribution Decision Audit Log (SQLite)", expanded=False):
        latest_decisions = get_redistribution_decisions()
        if latest_decisions.empty:
            st.caption("No administrator decisions recorded yet.")
        else:
            st.dataframe(latest_decisions.drop(columns=["transfer_key"]), use_container_width=True, hide_index=True)


def render_digital_twin_page(
    demand_df: pd.DataFrame,
    inventory_df: pd.DataFrame,
    facility_name: str,
    selected_model: str = "Weighted Ensemble (AI Stacking)",
) -> None:
    """Renders Feature 3: Blood Network Digital Twin & Emergency Scenario Simulator."""
    st.subheader("🧬 Blood Network Digital Twin & Emergency Scenario Simulator (SimPy)")
    st.info(
        "🧪 **Simulated Digital Twin Environment:** Runs a discrete-event **SimPy** simulation modelling "
        "hospital-wise stock cohorts, incoming demand surges, consumption, replenishment, biological expiry, "
        "OR-Tools transfers, and transit delays. Results are synthetic scenario projections and do not represent live hospital performance."
    )

    scenario_list = list(DIGITAL_TWIN_SCENARIOS.keys()) + ["Custom Emergency Configuration"]
    selected_scen = st.selectbox("Select Emergency Scenario", scenario_list, index=0, key="dt_scenario_sel")

    preset = DIGITAL_TWIN_SCENARIOS.get(
        selected_scen,
        {
            "description": "Configure custom emergency surge, stock availability, disruption, and duration parameters.",
            "default_demand_increase_pct": 80,
            "default_inventory_scale_pct": 90,
            "default_affected_hospitals": 3,
            "default_disruption": "Moderate disruption",
            "default_duration_days": 14,
            "surge_groups": {},
        },
    )
    st.caption(f"**Scenario Profile:** {preset['description']}")

    c_p1, c_p2, c_p3, c_p4, c_p5 = st.columns(5)
    with c_p1:
        demand_inc = st.slider(
            "Emergency Demand Increase (%)",
            min_value=0,
            max_value=200,
            value=int(preset["default_demand_increase_pct"]),
            step=5,
            key=f"dt_dem_{selected_scen}",
        )
    with c_p2:
        inv_scale = st.slider(
            "Available Blood Inventory (%)",
            min_value=25,
            max_value=200,
            value=int(preset["default_inventory_scale_pct"]),
            step=5,
            key=f"dt_inv_{selected_scen}",
        )
    with c_p3:
        aff_hosp = st.slider(
            "Affected Hospitals",
            min_value=1,
            max_value=5,
            value=int(preset["default_affected_hospitals"]),
            key=f"dt_hosp_{selected_scen}",
        )
    with c_p4:
        disruption_opts = ["No disruption", "Moderate disruption", "Severe disruption"]
        disruption_lvl = st.selectbox(
            "Transportation Disruption",
            disruption_opts,
            index=disruption_opts.index(preset["default_disruption"]),
            key=f"dt_dis_{selected_scen}",
        )
    with c_p5:
        dur_days = st.slider(
            "Emergency Duration (Days)",
            min_value=3,
            max_value=30,
            value=int(preset["default_duration_days"]),
            key=f"dt_dur_{selected_scen}",
        )

    default_groups = list(preset.get("surge_groups", {}).keys()) or list(BLOOD_GROUPS)
    target_groups = st.multiselect(
        "Blood Groups Experiencing Emergency Surge",
        options=list(BLOOD_GROUPS),
        default=default_groups,
        key=f"dt_groups_{selected_scen}",
        help="Select one or multiple blood groups affected by the emergency surge.",
    )
    if not target_groups:
        target_groups = list(BLOOD_GROUPS)

    run_clicked = st.button("🚀 Run SimPy Digital Twin Simulation (3-Strategy Comparison)", type="primary", use_container_width=True, key="dt_run_btn")

    dem_sum = int(round(float(demand_df["demand_units"].sum()))) if not demand_df.empty else 0
    inv_sum = int(inventory_df["available_units"].sum()) if not inventory_df.empty else 0
    sim_sig = (
        f"{selected_scen}|{demand_inc}|{inv_scale}|{aff_hosp}|{disruption_lvl}|{dur_days}|"
        f"{','.join(sorted(target_groups))}|{facility_name}|{selected_model}|{len(demand_df)}|{dem_sum}|{inv_sum}"
    )

    if run_clicked or "dt_last_result" not in st.session_state or st.session_state.get("dt_last_sig") != sim_sig:
        with st.spinner("Running SimPy discrete-event simulation across Baseline, Forecast-Based, and Optimized Redistribution..."):
            shared_net = _cached_network_state(
                inventory_df=inventory_df,
                demand_df=demand_df,
                facility_name=facility_name,
                include_demo=True,
                selected_model=selected_model,
            )
            dt_res = run_digital_twin_simulation(
                scenario_name=selected_scen,
                demand_increase_pct=demand_inc,
                inventory_scale_pct=inv_scale,
                affected_hospitals=aff_hosp,
                disruption_level=disruption_lvl,
                duration_days=dur_days,
                active_inventory_df=inventory_df,
                active_demand_df=demand_df,
                active_facility_name=facility_name,
                network_state=shared_net,
                target_surge_groups=target_groups,
            )
        st.session_state["dt_last_result"] = dt_res
        st.session_state["dt_last_sig"] = sim_sig
        st.session_state["last_simulation_summary"] = {
            "scenario_name": selected_scen,
            "best_strategy": dt_res["best_strategy"],
            "baseline_pct": dt_res["strategy_results"]["Baseline"]["fulfilment_pct"],
            "forecast_pct": dt_res["strategy_results"]["Forecast-Based"]["fulfilment_pct"],
            "optimized_pct": dt_res["strategy_results"]["Optimized Redistribution"]["fulfilment_pct"],
        }
        if run_clicked:
            summary_payload = {
                s: {
                    "fulfilment_pct": r["fulfilment_pct"],
                    "unfulfilled_demand": r["unfulfilled_demand"],
                    "expired_units": r["expired_units"],
                }
                for s, r in dt_res["strategy_results"].items()
            }
            save_simulation_run(selected_scen, dt_res["parameters"], summary_payload)

    dt_res = st.session_state["dt_last_result"]
    comp_df = dt_res["comparison_df"]
    daily_df = dt_res["daily_df"]
    hosp_df = dt_res["hospital_df"]
    strat_res = dt_res["strategy_results"]

    # Winner Banner
    best_s = dt_res["best_strategy"]
    st.success(
        f"🏆 **Best Strategy Under This Scenario:** **{best_s}** — "
        f"Fulfilment: **{strat_res[best_s]['fulfilment_pct']:.1f}%** | "
        f"Unfulfilled Demand: **{strat_res[best_s]['unfulfilled_demand']:,} units** | "
        f"Transfers Executed: **{strat_res[best_s]['transfers_executed']} ({strat_res[best_s]['units_transferred']} units)**"
    )

    # Top strategy comparison cards
    c_s1, c_s2, c_s3 = st.columns(3)
    for col, sname in zip([c_s1, c_s2, c_s3], ["Baseline", "Forecast-Based", "Optimized Redistribution"]):
        sr = strat_res[sname]
        col.metric(
            f"{sname} Fulfilment",
            f"{sr['fulfilment_pct']:.1f}%",
            delta=f"{sr['unfulfilled_demand']} unfulfilled | {sr['shortage_duration_hours']}h shortage",
            delta_color="normal" if sr["unfulfilled_demand"] == 0 else "inverse",
        )

    st.markdown("### 📊 Strategy Comparison Matrix (SimPy Simulation Output)")
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    # Comparative Charts
    ch1, ch2 = st.columns(2)
    with ch1:
        melt_bar = comp_df.melt(
            id_vars="Strategy",
            value_vars=["Requests Fulfilled", "Unfulfilled Demand", "Expired Units"],
            var_name="Outcome",
            value_name="Units",
        )
        fig_bar = px.bar(
            melt_bar,
            x="Strategy",
            y="Units",
            color="Outcome",
            barmode="group",
            title="Fulfilled vs Unfulfilled Demand & Expiry Loss by Strategy",
            color_discrete_map={
                "Requests Fulfilled": "#2e7d32",
                "Unfulfilled Demand": "#c62828",
                "Expired Units": "#ef6c00",
            },
            text_auto=True,
        )
        fig_bar.update_layout(height=360)
        st.plotly_chart(fig_bar, use_container_width=True)

    with ch2:
        fig_ful = px.line(
            daily_df,
            x="Day",
            y="Unfulfilled Demand",
            color="Strategy",
            markers=True,
            title="Daily Unfulfilled Demand Trajectory Over Emergency Duration",
            color_discrete_map={
                "Baseline": "#6c757d",
                "Forecast-Based": "#1565c0",
                "Optimized Redistribution": "#b71c1c",
            },
        )
        fig_ful.update_layout(height=360, xaxis_title="Simulated Day", yaxis_title="Unfulfilled Units/Day")
        st.plotly_chart(fig_ful, use_container_width=True)

    ch3, ch4 = st.columns(2)
    with ch3:
        fig_stk = px.line(
            daily_df,
            x="Day",
            y="Network Stock Remaining",
            color="Strategy",
            markers=True,
            title="Network Blood Inventory Trajectory Over Simulation",
            color_discrete_map={
                "Baseline": "#6c757d",
                "Forecast-Based": "#1565c0",
                "Optimized Redistribution": "#b71c1c",
            },
        )
        fig_stk.update_layout(height=340, xaxis_title="Simulated Day", yaxis_title="Total Units Across Network")
        st.plotly_chart(fig_stk, use_container_width=True)

    with ch4:
        fig_hosp_f = px.bar(
            hosp_df,
            x="Hospital",
            y="Fulfilment (%)",
            color="Strategy",
            barmode="group",
            title="Hospital-Wise Demand Fulfilment (%) Comparison",
            color_discrete_map={
                "Baseline": "#6c757d",
                "Forecast-Based": "#1565c0",
                "Optimized Redistribution": "#b71c1c",
            },
        )
        fig_hosp_f.update_layout(height=340, yaxis_range=[0, 105])
        st.plotly_chart(fig_hosp_f, use_container_width=True)

    st.markdown("### 🧠 Strategy Performance Explanation")
    st.markdown(dt_res["explanation"])

    tlog_df = dt_res.get("transfer_log_df", pd.DataFrame())
    with st.expander(f"🚚 Simulated OR-Tools Transfer Recommendations Log ({len(tlog_df)} executed)", expanded=False):
        if tlog_df is not None and not tlog_df.empty:
            st.dataframe(tlog_df, use_container_width=True, hide_index=True)
        else:
            st.caption("No inter-hospital transfers were required or feasible under this scenario's disruption & stock constraints.")

    with st.expander("🏥 Detailed Hospital-Wise Simulation Breakdown", expanded=False):
        st.dataframe(hosp_df, use_container_width=True, hide_index=True)

    with st.expander("🗄️ Saved Digital Twin Simulation History & Audit Log (SQLite)", expanded=False):
        runs = get_simulation_runs(limit=8)
        if runs:
            hist_rows = [
                {
                    "Run ID": r["id"],
                    "Timestamp": r["created_at"],
                    "Scenario": r["scenario_name"],
                    "Surge (%)": r["params"].get("demand_increase_pct"),
                    "Disruption": r["params"].get("disruption_level"),
                    "Duration (d)": r["params"].get("duration_days"),
                    "Baseline (%)": r["results"].get("Baseline", {}).get("fulfilment_pct"),
                    "Forecast-Based (%)": r["results"].get("Forecast-Based", {}).get("fulfilment_pct"),
                    "Optimized Redistr (%)": r["results"].get("Optimized Redistribution", {}).get("fulfilment_pct"),
                }
                for r in runs
            ]
            st.dataframe(pd.DataFrame(hist_rows), use_container_width=True, hide_index=True)
        else:
            st.caption("Click 'Run SimPy Digital Twin Simulation' to persist scenario runs to SQLite history.")

        events_df = get_audit_events(limit=15)
        if not events_df.empty:
            st.markdown("**Recent Platform Audit Events:**")
            st.dataframe(events_df, use_container_width=True, hide_index=True)
