"""
Academic Mini-Project Web Application.
Interactive Dashboard for AI Blood Bank Demand Forecasting & Inventory Optimization.
Aligned with Vemana IT CSE (Data Science) Review 0 Presentation Specifications.
"""

import io
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from blood_bank_ai.advanced_views import (
    render_ai_demand_intelligence_page,
    render_digital_twin_page,
    render_smart_redistribution_page,
)
from blood_bank_ai.compatibility import (
    get_compatibility_matrix_df,
    get_compatible_donors,
    get_compatible_recipients,
    simulate_emergency_allocation,
)
from blood_bank_ai.copilot import ask_blood_bank_copilot, PRESET_QUICK_QUESTIONS
from blood_bank_ai.db import init_db
from blood_bank_ai.data import (
    VALID_BLOOD_GROUPS,
    add_donor_to_registry,
    add_hospital_request,
    generate_sample_donor_registry,
    generate_sample_hospital_requests,
    get_dataset_summary,
    insert_batch_demand_records,
    insert_or_update_demand_record,
    load_demand_data,
    load_huggingface_facility_data,
    load_inventory_data,
    parse_pasted_demand_text,
    update_inventory_units,
    validate_and_load_demand_data,
)
from blood_bank_ai.disaster import (
    get_preset_disaster_scenarios,
    simulate_disaster_surge,
)
from blood_bank_ai.forecasting import (
    compute_stock_risk_status,
    detect_demand_anomalies,
    evaluate_all_blood_groups,
    get_feature_importances,
    get_xgboost_regressor,
    recommend_best_model,
)
from blood_bank_ai.inventory import (
    SHELF_LIFE_DAYS,
    compute_inventory_metrics,
    generate_inventory_health_summary,
    get_inventory_assumptions,
)
from blood_bank_ai.network import (
    execute_network_transfer,
    generate_facility_comparison_matrix,
    load_all_facility_snapshots,
    optimize_inter_hospital_transfers,
)
from blood_bank_ai.pipeline import (
    build_core_forecast_state,
    evaluate_selected_group_models,
    get_horizon_snapshot,
)
from blood_bank_ai.report import (
    calculate_facility_readiness_score,
    generate_audit_report_markdown,
)
from blood_bank_ai.spoilage import (
    COMPONENT_VALUATION,
    compute_spoilage_risk_matrix,
    generate_component_batch_breakdown,
    generate_fefo_dispatch_queue,
)


@st.cache_data
def load_default_demand():
    return load_demand_data()


@st.cache_data
def load_default_inventory():
    return load_inventory_data()


@st.cache_data
def get_cached_hf_data(facility_name: str):
    return load_huggingface_facility_data(facility_name)


@st.cache_data
def get_cached_all_group_benchmark(demand_df):
    return evaluate_all_blood_groups(demand_df)


@st.cache_data(show_spinner=False)
def get_cached_core_pipeline(
    demand_df: pd.DataFrame,
    inventory_df: pd.DataFrame,
    hospital_requests_df: pd.DataFrame,
    selected_model: str,
    lead_time: int,
    service_level: float,
):
    return build_core_forecast_state(
        demand_df=demand_df,
        inventory_df=inventory_df,
        hospital_requests_df=hospital_requests_df,
        selected_model=selected_model,
        lead_time=lead_time,
        service_level=service_level,
    )


@st.cache_data(show_spinner=False)
def get_cached_selected_eval(demand_df: pd.DataFrame, selected_blood_group: str):
    return evaluate_selected_group_models(demand_df, selected_blood_group)


def apply_custom_styles():
    st.markdown(
        """
        <style>
        .header-box {
            background: linear-gradient(135deg, #8b0000 0%, #c62828 50%, #b71c1c 100%);
            color: white;
            padding: 24px;
            border-radius: 12px;
            margin-bottom: 20px;
            box-shadow: 0 4px 12px rgba(139, 0, 0, 0.2);
        }
        .header-box h1 {
            color: white !important;
            margin: 0;
            font-size: 2.1rem;
            font-weight: 700;
        }
        .header-box p {
            color: #ffebee;
            margin: 6px 0 0 0;
            font-size: 0.95rem;
        }
        .team-badge {
            background: rgba(255, 255, 255, 0.15);
            border-radius: 6px;
            padding: 4px 10px;
            display: inline-block;
            margin-top: 8px;
            font-size: 0.82rem;
            color: #ffffff;
        }
        .kpi-card-banner {
            background: #ffffff;
            border: 1px solid #e0e0e0;
            border-radius: 10px;
            padding: 16px;
            text-align: center;
            box-shadow: 0 2px 5px rgba(0,0,0,0.05);
            border-top: 4px solid #b71c1c;
        }
        .kpi-title {
            font-size: 0.85rem;
            color: #666;
            text-transform: uppercase;
            font-weight: 600;
        }
        .kpi-value {
            font-size: 1.8rem;
            font-weight: 700;
            color: #b71c1c;
            margin: 4px 0;
        }
        .kpi-sub {
            font-size: 0.78rem;
            color: #888;
        }
        .badge-healthy {
            background-color: #d4edda;
            color: #155724;
            padding: 4px 8px;
            border-radius: 4px;
            font-weight: 600;
        }
        .badge-warning {
            background-color: #fff3cd;
            color: #856404;
            padding: 4px 8px;
            border-radius: 4px;
            font-weight: 600;
        }
        .badge-danger {
            background-color: #f8d7da;
            color: #721c24;
            padding: 4px 8px;
            border-radius: 4px;
            font-weight: 600;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def run_dashboard():
    st.set_page_config(
        page_title="BloodGrid AI — Intelligent Blood Bank & Emergency Coordination Platform",
        page_icon="🩸",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    init_db()
    apply_custom_styles()

    # Title Banner with Academic & Review Metadata
    st.markdown(
        """
        <div class="header-box">
            <h1>🩸 BloodGrid AI — Intelligent Blood Bank & Emergency Coordination</h1>
            <p><b>PREDICT → OPTIMIZE → SIMULATE</b> &nbsp;|&nbsp; AI Demand Intelligence (XGBoost &amp; Stacking) • Smart Inventory Redistribution (OR-Tools) • Blood Network Digital Twin (SimPy)</p>
            <div class="team-badge">
                👥 <b>Project Team:</b> Venkatesh M.R (1VI24CD045) • Tejas S (1VI24CD043) • Karthik S (1VI24CD018) | <b>CSE (Data Science) Academic Year:</b> 2026–27
            </div>
            <div style="margin-top: 10px; display: flex; gap: 8px; flex-wrap: wrap;">
                <a href="https://venkateshmr29-coder-blood-bank-ai-app-98ipak.streamlit.app" target="_blank" style="background: #2e7d32; color: #ffffff; padding: 4px 12px; border-radius: 6px; text-decoration: none; font-size: 0.82rem; font-weight: 600;">
                    🌐 Live Cloud App: venkateshmr29-coder-blood-bank-ai-app-98ipak.streamlit.app
                </a>
                <a href="https://github.com/venkateshmr29-coder/blood-bank-ai" target="_blank" style="background: rgba(255,255,255,0.22); color: #ffffff; padding: 4px 12px; border-radius: 6px; text-decoration: none; font-size: 0.82rem;">
                    📂 GitHub Repository
                </a>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(
        "⚕️ **Academic Notice:** Designed for academic demonstration and research simulation. "
        "Not intended for clinical patient-care decisions. All recommendations require qualified blood-bank personnel approval."
    )

    # Sidebar Controls
    with st.sidebar:
        st.header("⚙️ Project Controls")
        
        st.markdown(
            """
            <div style="background: #e8f5e9; border: 1px solid #a5d6a7; border-radius: 8px; padding: 10px; margin-bottom: 12px;">
                <div style="color: #2e7d32; font-weight: 700; font-size: 0.85rem;">🟢 Live Cloud Deployment</div>
                <a href="https://venkateshmr29-coder-blood-bank-ai-app-98ipak.streamlit.app" target="_blank" style="font-size: 0.78rem; color: #1b5e20; word-break: break-all; text-decoration: underline;">
                    Open Streamlit App Link ↗
                </a>
            </div>
            """,
            unsafe_allow_html=True,
        )
        
        # Dataset Selection
        data_source_mode = st.radio(
            "Dataset Source",
            [
                "🌐 Hugging Face Healthcare Dataset (Real)",
                "📊 Daily Time-Series Benchmark (Synthetic)",
                "📁 Upload Custom Demand CSV",
            ],
            index=0,
            help="Select Hugging Face real-world healthcare multi-facility records, benchmark daily series, or upload a custom CSV.",
        )

        facility_choice = "District Hospital"
        uploaded_file = None

        if data_source_mode == "🌐 Hugging Face Healthcare Dataset (Real)":
            facility_choice = st.selectbox(
                "Select Healthcare Facility Tier",
                ["District Hospital", "National Blood Centre", "Rural Hospital"],
                index=0,
                help="Dataset from Hugging Face: electricsheepafrica/blood-bank-supply-management (~30,000 facility observations).",
            )
            source_key = f"HF_{facility_choice}"
        elif data_source_mode == "📁 Upload Custom Demand CSV":
            uploaded_file = st.file_uploader(
                "Upload Demand CSV (columns: date, blood_group, demand_units)",
                type=["csv"],
            )
            source_key = f"UPLOAD_{uploaded_file.name if uploaded_file else 'NONE'}"
        else:
            source_key = "BENCHMARK_SYNTHETIC"

        # Initialize or reload session state if source changed or missing
        if ("active_demand_df" not in st.session_state) or (st.session_state.get("current_source_key") != source_key):
            upload_validation_report = None
            if data_source_mode == "🌐 Hugging Face Healthcare Dataset (Real)":
                init_demand, init_inventory = get_cached_hf_data(facility_choice)
                data_origin_label = f"Real HF Dataset ({facility_choice})"
            elif data_source_mode == "📁 Upload Custom Demand CSV" and uploaded_file is not None:
                try:
                    init_demand, upload_validation_report = validate_and_load_demand_data(uploaded_file.getvalue())
                    init_inventory = load_default_inventory()
                    data_origin_label = f"Uploaded Custom CSV ({uploaded_file.name})"
                except Exception as e:
                    st.error(f"Error loading uploaded CSV: {e}")
                    st.stop()
            else:
                init_demand = load_default_demand()
                init_inventory = load_default_inventory()
                data_origin_label = "Synthetic Daily Benchmark"

            st.session_state["active_demand_df"] = init_demand.copy()
            st.session_state["active_inventory_df"] = init_inventory.copy()
            st.session_state["hospital_requests"] = generate_sample_hospital_requests()
            st.session_state["donor_registry"] = generate_sample_donor_registry()
            st.session_state["facility_snapshots"] = load_all_facility_snapshots()
            st.session_state["current_source_key"] = source_key
            st.session_state["data_origin_label"] = data_origin_label
            st.session_state["upload_validation_report"] = upload_validation_report
            st.session_state["data_modified"] = False
            st.session_state["last_change_event"] = None

        if "facility_snapshots" not in st.session_state:
            st.session_state["facility_snapshots"] = load_all_facility_snapshots()

        demand_df = st.session_state["active_demand_df"]
        inventory_df = st.session_state["active_inventory_df"]

        if data_source_mode == "🌐 Hugging Face Healthcare Dataset (Real)":
            st.success(f"Active HF (Real): **{facility_choice}** ({len(demand_df):,} daily records).")
        elif data_source_mode == "📁 Upload Custom Demand CSV" and uploaded_file is not None:
            st.success(f"Uploaded CSV loaded ({len(demand_df):,} valid records).")
        elif data_source_mode == "📊 Daily Time-Series Benchmark (Synthetic)":
            st.info(f"Synthetic Benchmark active ({len(demand_df):,} daily records).")
        else:
            st.info("Upload a Demand CSV above or switch to a built-in dataset.")

        if st.session_state.get("data_modified", False):
            st.info("🟢 **Live Data Mode:** Custom records added/modified in this session.")
            if st.button("🔄 Reset to Baseline Dataset", key="btn_reset_sidebar", use_container_width=True):
                if data_source_mode == "🌐 Hugging Face Healthcare Dataset (Real)":
                    init_demand, init_inventory = get_cached_hf_data(facility_choice)
                elif data_source_mode == "📁 Upload Custom Demand CSV" and uploaded_file is not None:
                    init_demand, _ = validate_and_load_demand_data(uploaded_file.getvalue())
                    init_inventory = load_default_inventory()
                else:
                    init_demand = load_default_demand()
                    init_inventory = load_default_inventory()
                st.session_state["active_demand_df"] = init_demand.copy()
                st.session_state["active_inventory_df"] = init_inventory.copy()
                st.session_state["hospital_requests"] = generate_sample_hospital_requests()
                st.session_state["donor_registry"] = generate_sample_donor_registry()
                st.session_state["data_modified"] = False
                st.session_state["last_change_event"] = None
                st.rerun()

        st.markdown("---")
        st.subheader("📥 Export Live Session Data")
        c_exp1, c_exp2 = st.columns(2)
        with c_exp1:
            st.download_button(
                label="Demand CSV",
                data=demand_df.to_csv(index=False),
                file_name="active_demand_session.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with c_exp2:
            st.download_button(
                label="Inventory CSV",
                data=inventory_df.to_csv(index=False),
                file_name="active_inventory_session.csv",
                mime="text/csv",
                use_container_width=True,
            )

        available_groups = sorted(demand_df["blood_group"].unique())

        st.markdown("---")
        with st.expander("⚡ 1-Click Quick Add Observation", expanded=False):
            st.caption("Quickly log a daily observation from any dashboard tab.")
            current_active_bg = st.session_state.get("selected_blood_group", "A+" if "A+" in available_groups else available_groups[0])
            sb_ins_bg = st.selectbox(
                "Target Blood Group",
                available_groups,
                index=available_groups.index(current_active_bg) if current_active_bg in available_groups else 0,
                key="sb_quick_bg",
            )
            sb_bg_dates = demand_df[demand_df["blood_group"] == sb_ins_bg]["date"]
            sb_def_date = (sb_bg_dates.max() + pd.Timedelta(days=1)).date() if not sb_bg_dates.empty else pd.Timestamp.today().date()
            sb_date = st.date_input("Observation Date", value=sb_def_date, key="sb_quick_date")
            sb_units = st.number_input("Demand Units", min_value=0, max_value=500, value=15, step=1, key="sb_quick_units")
            sb_mode = st.radio("Mode", ["Add to existing", "Overwrite"], horizontal=True, key="sb_quick_mode")
            if st.button("➕ Log Record Now", type="primary", use_container_width=True, key="sb_quick_submit"):
                mode_v = "add" if sb_mode == "Add to existing" else "overwrite"
                st.session_state["active_demand_df"] = insert_or_update_demand_record(
                    st.session_state["active_demand_df"],
                    entry_date=sb_date,
                    blood_group=sb_ins_bg,
                    demand_units=sb_units,
                    mode=mode_v,
                )
                st.session_state["data_modified"] = True
                st.session_state["selected_blood_group"] = sb_ins_bg
                st.session_state["last_change_event"] = f"Logged {sb_units} units for {sb_ins_bg} on {sb_date}"
                st.success(f"✅ Added {sb_units} units for {sb_ins_bg}!")
                st.rerun()

        st.markdown("---")
        st.subheader("🎯 Forecasting Parameters")

        if "selected_blood_group" not in st.session_state or st.session_state["selected_blood_group"] not in available_groups:
            st.session_state["selected_blood_group"] = "A+" if "A+" in available_groups else available_groups[0]

        default_bg_idx = available_groups.index(st.session_state["selected_blood_group"])
        selected_blood_group = st.selectbox(
            "Select Blood Group",
            available_groups,
            index=default_bg_idx,
            key="sb_selected_bg",
        )
        st.session_state["selected_blood_group"] = selected_blood_group

        forecast_horizon = st.slider(
            "Forecast Horizon (Days Ahead)",
            min_value=1,
            max_value=30,
            value=7,
            help="Number of days to forecast recursively into the future.",
        )

        _, xgb_label, is_native_xgb = get_xgboost_regressor()
        model_options = [
            "Weighted Ensemble (AI Stacking)",
            xgb_label,
            "Gradient Boosting",
            "Random Forest",
            "Linear Regression",
            "Ridge Regression",
            "7-day seasonal naive",
        ]
        selected_model_name = st.selectbox(
            "Active ML Model",
            model_options,
            index=0,
            help="Candidate models: AI Weighted Stacking Ensemble, XGBoost (or fallback), Gradient Boosting, RF, Linear Regression, Ridge, Naive.",
        )

        st.markdown("---")
        st.subheader("📦 Inventory Parameters")
        lead_time = st.slider("Replenishment Lead Time (Days)", 1, 7, 2)
        service_level = st.select_slider(
            "Target Service Level",
            options=[0.90, 0.95, 0.98, 0.99],
            value=0.95,
            format_func=lambda x: f"{int(x*100)}%",
        )

        st.caption(
            "📌 **Academic Notice:** Designed for academic demonstration and research simulation. "
            "Not intended for clinical patient-care decisions. All recommendations require qualified blood-bank personnel approval."
        )

    # Display Data Provenance & CSV Validation Summary
    upload_report = st.session_state.get("upload_validation_report")
    if upload_report is not None and not upload_report.get("is_clean", True):
        with st.expander("📋 Uploaded CSV Data Quality & Validation Summary", expanded=True):
            for w in upload_report["warnings"]:
                st.warning(f"• {w}")

    # Filter data for selected group
    group_df = demand_df[demand_df["blood_group"] == selected_blood_group].sort_values("date").copy()

    # Centralized Cross-Module Pipeline (single source of truth for ALL tabs, banners, & reports)
    with st.spinner("Running centralized AI forecasting & inventory intelligence pipeline..."):
        core_state = get_cached_core_pipeline(
            demand_df=demand_df,
            inventory_df=inventory_df,
            hospital_requests_df=st.session_state["hospital_requests"],
            selected_model=selected_model_name,
            lead_time=lead_time,
            service_level=service_level,
        )
        sel_eval = get_cached_selected_eval(demand_df, selected_blood_group)
        horizon_snap = get_horizon_snapshot(core_state, selected_blood_group, forecast_horizon)

    models = sel_eval["models"]
    features = sel_eval["features"]
    train_split_df = sel_eval["train"]
    val_split_df = sel_eval["val"]
    test = sel_eval["test"]
    test_predictions = sel_eval["test_predictions"]
    metrics_df = sel_eval["metrics_df"]
    eval_metadata = sel_eval["metadata"]

    if sel_eval.get("limitation_note"):
        st.warning(f"⚠️ **Dataset Limitation ({selected_blood_group}):** {sel_eval['limitation_note']}")
    elif eval_metadata.get("reliability_warning"):
        st.info(f"ℹ️ **Model Reliability Note ({selected_blood_group}):** {eval_metadata['reliability_warning']}")

    if selected_model_name in metrics_df["model"].values:
        selected_eval_metrics = metrics_df.set_index("model").loc[selected_model_name]
    else:
        selected_eval_metrics = metrics_df.iloc[0]

    # Unpack unified horizon-synchronized predictions & inventory metrics
    forecast_df = horizon_snap["active_forecast_df"]
    cur_stock = horizon_snap["active_available_stock"]
    cur_threshold = horizon_snap["active_threshold"]
    cur_expiring = horizon_snap["active_expiring"]
    forecast_sum = horizon_snap["active_forecast_sum"]
    projected_gap = horizon_snap["active_net_balance"]  # Available Stock - Forecast Demand
    opt_metrics = horizon_snap["active_opt_metrics"]
    stock_risk = horizon_snap["active_rop_risk"]
    key_forecasts = horizon_snap["key_forecasts"]

    # ==========================================
    # SLIDE 13 EXPECTED RESULTS TOP BANNER
    # ==========================================
    st.markdown(f"### 🎯 Expected Results Forecast Banner (`{selected_model_name}` • {forecast_horizon}-Day Horizon)")

    col_k1, col_k2, col_k3, col_k4 = st.columns(4)
    with col_k1:
        st.markdown(
            f"""
            <div class="kpi-card-banner">
                <div class="kpi-title">A+ Forecast ({forecast_horizon} Days)</div>
                <div class="kpi-value">{key_forecasts.get('A+', '—')} <span style="font-size:1rem;color:#555;">units</span></div>
                <div class="kpi-sub">Key Population Blood Group</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_k2:
        st.markdown(
            f"""
            <div class="kpi-card-banner">
                <div class="kpi-title">B+ Forecast ({forecast_horizon} Days)</div>
                <div class="kpi-value">{key_forecasts.get('B+', '—')} <span style="font-size:1rem;color:#555;">units</span></div>
                <div class="kpi-sub">High Clinical Utilization</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_k3:
        st.markdown(
            f"""
            <div class="kpi-card-banner" style="border-top-color: #d32f2f;">
                <div class="kpi-title">O− Forecast ({forecast_horizon} Days)</div>
                <div class="kpi-value">{key_forecasts.get('O-', '—')} <span style="font-size:1rem;color:#555;">units</span></div>
                <div class="kpi-sub">Universal RBC Donor • High Priority</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_k4:
        st.markdown(
            f"""
            <div class="kpi-card-banner">
                <div class="kpi-title">AB+ Forecast ({forecast_horizon} Days)</div>
                <div class="kpi-value">{key_forecasts.get('AB+', '—')} <span style="font-size:1rem;color:#555;">units</span></div>
                <div class="kpi-sub">Universal Recipient Component</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='margin-bottom: 16px;'></div>", unsafe_allow_html=True)

    # Active Group Operational KPI Row
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(f"Current Stock ({selected_blood_group})", f"{cur_stock} units")
    c2.metric(f"Forecast Demand ({forecast_horizon}d)", f"{forecast_sum} units")
    c3.metric(
        "Projected Net Balance",
        f"{projected_gap:+d} units",
        delta="Surplus" if projected_gap >= 0 else "Deficit Alert",
        delta_color="normal" if projected_gap >= 0 else "inverse",
    )
    c4.metric(
        "Stock Risk Category",
        stock_risk["level"],
        delta=stock_risk["badge"],
        delta_color="normal" if stock_risk["level"] == "Normal" else "inverse",
    )
    mae_val = selected_eval_metrics.get("MAE (units/day)")
    r2_score_val = selected_eval_metrics.get("R² Score")
    mae_fmt = f"{float(mae_val):.2f} units" if (mae_val is not None and pd.notna(mae_val)) else "N/A (Rule-Based)"
    r2_fmt = f"Test R²: {float(r2_score_val):.2f}" if (r2_score_val is not None and pd.notna(r2_score_val)) else "Test R²: N/A"
    c5.metric(
        f"{selected_eval_metrics.get('model', selected_model_name)} Test MAE",
        mae_fmt,
        r2_fmt,
    )

    # ==========================================
    # 15 MAIN NAVIGATION TABS (12 EXISTING + 3 BLOODGRID AI MODULES)
    # ==========================================
    (
        tab_studio,
        tab_overview,
        tab_demand_intel,
        tab_redistribution,
        tab_digital_twin,
        tab_copilot,
        tab_forecast,
        tab_network,
        tab_disaster,
        tab_spoilage,
        tab_eda,
        tab_inventory,
        tab_emergency,
        tab_hospital,
        tab_benchmark,
    ) = st.tabs(
        [
            "⚡ Live Data Studio & Instant AI Output",
            "🩺 Executive Dashboard & Audit Report",
            "🧠 AI Demand Intelligence",
            "🚚 Smart Inventory Redistribution",
            "🧬 Blood Network Digital Twin",
            "🤖 AI Clinical Decision Copilot",
            "🔮 AI Demand Forecasting & Anomalies",
            "🌐 Inter-Hospital Network Rebalancing",
            "🚨 Disaster Surge & MCI Simulator",
            "⏳ FEFO & Component Spoilage Planner",
            "📊 Exploratory Data Analysis (EDA)",
            "📦 Safety Stock & ROP Planner",
            "🩸 Emergency Allocation Matrix",
            "🏥 Hospital Requests & Donor Operations",
            "📑 Multi-Group Benchmark",
        ]
    )

    active_fac_name = facility_choice if data_source_mode == "🌐 Hugging Face Healthcare Dataset (Real)" else "District Hospital"

    with tab_demand_intel:
        render_ai_demand_intelligence_page(
            demand_df=demand_df,
            inventory_df=inventory_df,
            hospital_requests_df=st.session_state["hospital_requests"],
            selected_blood_group=selected_blood_group,
            forecast_horizon=forecast_horizon,
            selected_model=selected_model_name,
            confidence_level=service_level,
            precomputed_di=core_state["di_result"],
        )

    with tab_redistribution:
        render_smart_redistribution_page(
            demand_df=demand_df,
            inventory_df=inventory_df,
            facility_name=active_fac_name,
            selected_model=selected_model_name,
            active_di_result=core_state["di_result"],
        )

    with tab_digital_twin:
        render_digital_twin_page(
            demand_df=demand_df,
            inventory_df=inventory_df,
            facility_name=active_fac_name,
            selected_model=selected_model_name,
        )

    # ==========================================
    # TAB 1: LIVE DATA STUDIO & INSTANT AI OUTPUT
    # ==========================================
    with tab_studio:
        st.subheader("⚡ Live Data Studio: Interactive Data Ingestion & Real-Time AI Output")
        st.markdown(
            "Directly change or insert demand records, adjust inventory stock levels, or run stress-test simulations. "
            "**All AI forecasts, safety stock thresholds, and risk alerts update simultaneously in real time on the right.**"
        )

        col_studio_in, col_studio_out = st.columns([1, 1.15], gap="large")

        with col_studio_in:
            st.markdown("### 📥 Change or Insert Data")
            sub_bulk, sub_single, sub_paste, sub_table, sub_stock, sub_sim = st.tabs(
                [
                    "⚡ 1-Click Multi-Group Intake",
                    "➕ Single Group Quick Insert",
                    "📋 Paste CSV / Text Data",
                    "✏️ Spreadsheet Editor",
                    "📦 Stock Adjuster",
                    "🎛️ Scenario Simulator",
                ]
            )

            # Pre-compute latest date and averages across all groups for easy pre-filling
            max_overall_date = demand_df["date"].max()
            next_series_date = (max_overall_date + pd.Timedelta(days=1)).date() if pd.notna(max_overall_date) else pd.Timestamp.today().date()
            today_date = pd.Timestamp.today().date()

            # Pre-compute recent 7-day average demand for smart defaults
            recent_avg_by_group = {}
            for g in available_groups:
                g_recent = demand_df[demand_df["blood_group"] == g].tail(7)
                recent_avg_by_group[g] = int(round(g_recent["demand_units"].mean())) if not g_recent.empty else 10

            # -------------------------------------------------------------
            # SUB-TAB 1: 1-CLICK MULTI-GROUP INTAKE (EASIEST & FASTEST!)
            # -------------------------------------------------------------
            with sub_bulk:
                st.markdown("##### ⚡ 1-Click Multi-Group Daily Intake (All 8 Groups at Once)")
                st.caption(
                    "Log today's or the next day's clinical demand/intake across all 8 blood groups in a single action. "
                    "Pre-filled with recent daily averages so you only tweak the numbers that changed."
                )

                # Initialize date session key if missing
                if "intake_target_date" not in st.session_state:
                    st.session_state["intake_target_date"] = next_series_date

                col_date_pick, col_btn_next, col_btn_today = st.columns([2, 1.2, 1.2])
                with col_date_pick:
                    intake_date_val = st.date_input(
                        "Target Intake Date",
                        value=st.session_state["intake_target_date"],
                        key="intake_date_input",
                    )
                    if isinstance(intake_date_val, (tuple, list)):
                        intake_date_val = intake_date_val[0] if len(intake_date_val) > 0 else today_date

                with col_btn_next:
                    st.write("")
                    st.write("")
                    if st.button("⚡ Next Day", use_container_width=True, help="Set date to next chronological day in sequence"):
                        st.session_state["intake_target_date"] = next_series_date
                        st.rerun()

                with col_btn_today:
                    st.write("")
                    st.write("")
                    if st.button("📅 Today", use_container_width=True, help="Set date to today's local date"):
                        st.session_state["intake_target_date"] = today_date
                        st.rerun()

                c_bulk_mode, _ = st.columns([2, 2])
                with c_bulk_mode:
                    bulk_mode = st.radio(
                        "If records exist on this date:",
                        ["Add to existing units", "Overwrite existing units"],
                        horizontal=True,
                        key="bulk_intake_mode",
                    )

                st.markdown("###### Enter Units for Each Blood Group:")
                # 4 columns x 2 rows responsive grid for all 8 blood groups
                b_cols1 = st.columns(4)
                bulk_inputs = {}
                common_order = ["A+", "A-", "B+", "B-", "O+", "O-", "AB+", "AB-"]
                display_groups = [g for g in common_order if g in available_groups] + [g for g in available_groups if g not in common_order]

                for i, bg in enumerate(display_groups[:4]):
                    with b_cols1[i]:
                        def_val = recent_avg_by_group.get(bg, 10)
                        bulk_inputs[bg] = st.number_input(
                            f"{bg} (Units)",
                            min_value=0,
                            max_value=500,
                            value=def_val,
                            step=1,
                            key=f"bulk_in_{bg}",
                        )

                b_cols2 = st.columns(4)
                for i, bg in enumerate(display_groups[4:8]):
                    with b_cols2[i]:
                        def_val = recent_avg_by_group.get(bg, 5)
                        bulk_inputs[bg] = st.number_input(
                            f"{bg} (Units)",
                            min_value=0,
                            max_value=500,
                            value=def_val,
                            step=1,
                            key=f"bulk_in_{bg}",
                        )

                if st.button("🚀 Save All 8 Records & Recalculate AI Output", type="primary", use_container_width=True, key="btn_save_bulk_intake"):
                    mode_val = "add" if bulk_mode == "Add to existing units" else "overwrite"
                    updated_demand = insert_batch_demand_records(
                        st.session_state["active_demand_df"],
                        entry_date=intake_date_val,
                        records_dict=bulk_inputs,
                        mode=mode_val,
                    )
                    st.session_state["active_demand_df"] = updated_demand
                    st.session_state["data_modified"] = True
                    st.session_state["last_change_event"] = f"Logged 8 blood groups for {intake_date_val} ({mode_val})"
                    st.success(f"✅ Successfully saved daily demand records for all 8 blood groups on {intake_date_val}! AI models retrained.")
                    st.rerun()

            # -------------------------------------------------------------
            # SUB-TAB 2: SINGLE GROUP QUICK INSERT
            # -------------------------------------------------------------
            with sub_single:
                st.markdown("##### ➕ Single Blood Group Quick Add")
                st.caption("Add or adjust a daily observation for a specific blood group. Machine learning models retrain instantly.")

                c_sg1, c_sg2 = st.columns([1.5, 1.5])
                with c_sg1:
                    ins_bg = st.selectbox(
                        "Target Blood Group",
                        available_groups,
                        index=available_groups.index(selected_blood_group) if selected_blood_group in available_groups else 0,
                        key="studio_single_bg",
                    )
                with c_sg2:
                    bg_dates = demand_df[demand_df["blood_group"] == ins_bg]["date"]
                    default_date = (bg_dates.max() + pd.Timedelta(days=1)).date() if not bg_dates.empty else next_series_date
                    ins_date = st.date_input("Observation Date", value=default_date, key="studio_single_date")
                    if isinstance(ins_date, (tuple, list)):
                        ins_date = ins_date[0] if len(ins_date) > 0 else default_date

                # Context Info
                bg_inv = inventory_df[inventory_df["blood_group"] == ins_bg]
                bg_avail = int(bg_inv.iloc[0]["available_units"]) if not bg_inv.empty else 0
                bg_avg = recent_avg_by_group.get(ins_bg, 12)
                st.info(f"💡 **Context for {ins_bg}:** Current Inventory: **{bg_avail} units** • Recent Daily Demand Avg: **~{bg_avg} units/day**")

                c_sg3, c_sg4 = st.columns([1.5, 1.5])
                with c_sg3:
                    ins_units = st.number_input(
                        "Demand Units Requested",
                        min_value=0,
                        max_value=500,
                        value=bg_avg,
                        step=1,
                        key="studio_single_units",
                    )
                with c_sg4:
                    ins_mode = st.radio(
                        "If date exists:",
                        ["Add to existing", "Overwrite"],
                        horizontal=True,
                        key="studio_single_mode",
                    )

                auto_switch = st.checkbox(
                    "Auto-switch active dashboard view to this blood group",
                    value=True,
                    key="studio_auto_switch",
                    help="Automatically update the displayed forecast, chart, and risk status to this blood group upon saving.",
                )

                if st.button(f"🚀 Insert Record for {ins_bg} & Recalculate AI Output", type="primary", use_container_width=True, key="btn_insert_single"):
                    mode_val = "add" if ins_mode == "Add to existing" else "overwrite"
                    updated_demand = insert_or_update_demand_record(
                        st.session_state["active_demand_df"],
                        entry_date=ins_date,
                        blood_group=ins_bg,
                        demand_units=ins_units,
                        mode=mode_val,
                    )
                    st.session_state["active_demand_df"] = updated_demand
                    st.session_state["data_modified"] = True
                    if auto_switch:
                        st.session_state["selected_blood_group"] = ins_bg
                    st.session_state["last_change_event"] = f"Inserted {ins_units} units for {ins_bg} on {ins_date}"
                    st.success(f"✅ Successfully saved {ins_units} units for {ins_bg} on {ins_date}! AI output refreshed.")
                    st.rerun()

            # -------------------------------------------------------------
            # SUB-TAB 3: QUICK TEXT / CSV BATCH PASTE
            # -------------------------------------------------------------
            with sub_paste:
                st.markdown("##### 📋 Paste CSV / Text Daily Records")
                st.caption("Paste lines of raw records (format: `YYYY-MM-DD, Blood_Group, Units`). Delimiters can be commas, tabs, or pipes.")

                sample_paste = f"{next_series_date}, A+, 18\n{next_series_date}, B+, 14\n{next_series_date}, O-, 7"
                pasted_text = st.text_area(
                    "Paste Daily Records Here",
                    value=sample_paste,
                    height=120,
                    key="studio_pasted_text",
                )

                if st.button("📥 Ingest Pasted Lines & Retrain Models", type="primary", use_container_width=True, key="btn_ingest_paste"):
                    try:
                        parsed_df = parse_pasted_demand_text(pasted_text)
                        df_curr = st.session_state["active_demand_df"].copy()
                        for _, row in parsed_df.iterrows():
                            df_curr = insert_or_update_demand_record(
                                df_curr,
                                entry_date=row["date"],
                                blood_group=row["blood_group"],
                                demand_units=row["demand_units"],
                                mode="overwrite",
                            )
                        st.session_state["active_demand_df"] = df_curr
                        st.session_state["data_modified"] = True
                        st.session_state["last_change_event"] = f"Ingested {len(parsed_df)} records via Batch Paste"
                        st.success(f"✅ Successfully ingested {len(parsed_df)} records! AI forecasts updated.")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Error parsing pasted records: {e}")

            # -------------------------------------------------------------
            # SUB-TAB 4: SPREADSHEET EDITOR
            # -------------------------------------------------------------
            with sub_table:
                st.markdown("##### ✏️ Interactive Spreadsheet Editor")
                st.caption("Click any cell to edit past demand numbers, or click the '+' button to add new rows directly in the table.")

                table_bg_filter = st.selectbox(
                    "Filter by Blood Group",
                    ["(All Blood Groups)"] + available_groups,
                    index=available_groups.index(selected_blood_group) + 1 if selected_blood_group in available_groups else 0,
                    key="studio_table_filter",
                )

                if table_bg_filter == "(All Blood Groups)":
                    edit_slice = demand_df.tail(60).copy()
                else:
                    edit_slice = demand_df[demand_df["blood_group"] == table_bg_filter].tail(60).copy()

                # Ensure edit_slice has a clean, reset index and valid compatible types for Streamlit data_editor
                edit_slice = edit_slice[["date", "blood_group", "demand_units"]].copy().reset_index(drop=True)
                edit_slice["date"] = pd.to_datetime(edit_slice["date"]).dt.date
                edit_slice["blood_group"] = edit_slice["blood_group"].astype(str).str.strip().str.upper()
                edit_slice["demand_units"] = pd.to_numeric(edit_slice["demand_units"], errors="coerce").fillna(0).astype(int)

                # Dynamic key per filter prevents Streamlit session state index mismatch
                editor_key = f"studio_demand_editor_{table_bg_filter}"
                edited_result = st.data_editor(
                    edit_slice,
                    num_rows="dynamic",
                    use_container_width=True,
                    key=editor_key,
                    column_config={
                        "date": st.column_config.DateColumn("Date", format="YYYY-MM-DD", required=True),
                        "blood_group": st.column_config.SelectboxColumn("Blood Group", options=list(VALID_BLOOD_GROUPS), required=True),
                        "demand_units": st.column_config.NumberColumn("Demand (Units)", min_value=0, max_value=500, step=1, required=True),
                    },
                )

                if st.button("💾 Apply & Save Table Changes", type="primary", use_container_width=True, key="btn_save_table"):
                    try:
                        edited_df = edited_result.copy()
                        # Drop incomplete/empty rows to prevent training NaN crashes
                        edited_df = edited_df.dropna(subset=["date"]).copy()
                        edited_df["date"] = pd.to_datetime(edited_df["date"]).dt.normalize()
                        edited_df["blood_group"] = edited_df["blood_group"].astype(str).str.strip().str.upper()
                        edited_df = edited_df[edited_df["blood_group"].isin(VALID_BLOOD_GROUPS)].copy()
                        edited_df["demand_units"] = pd.to_numeric(edited_df["demand_units"], errors="coerce").fillna(0).clip(lower=0)

                        if not edited_df.empty:
                            base_df = demand_df.copy()
                            base_df["date"] = pd.to_datetime(base_df["date"]).dt.normalize()
                            merged = pd.concat([base_df, edited_df]).drop_duplicates(subset=["date", "blood_group"], keep="last")
                            merged = merged.sort_values(["blood_group", "date"]).reset_index(drop=True)
                            st.session_state["active_demand_df"] = merged
                            st.session_state["data_modified"] = True
                            st.session_state["last_change_event"] = "Updated demand records via Spreadsheet Editor"
                            st.success(f"✅ Changes applied! {len(edited_df)} rows validated and AI models refreshed.")
                            st.rerun()
                        else:
                            st.warning("No valid rows to save.")
                    except Exception as e:
                        st.error(f"Error saving table: {e}")

            with sub_stock:
                st.markdown("##### 📦 Live Facility Stock & Threshold Adjuster")
                st.caption("Change available units, low stock thresholds, or expiring units for any blood group.")

                c_st1, c_st2 = st.columns(2)
                with c_st1:
                    stock_bg = st.selectbox(
                        "Target Blood Group",
                        available_groups,
                        index=available_groups.index(selected_blood_group) if selected_blood_group in available_groups else 0,
                        key="studio_stock_bg",
                    )
                with c_st2:
                    current_inv_row = inventory_df[inventory_df["blood_group"] == stock_bg]
                    def_avail = int(current_inv_row.iloc[0]["available_units"]) if not current_inv_row.empty else 20
                    def_thresh = int(current_inv_row.iloc[0]["low_stock_threshold"]) if not current_inv_row.empty else 10
                    def_exp = int(current_inv_row.iloc[0]["units_expiring_soon"]) if not current_inv_row.empty else 0

                c_st3, c_st4, c_st5 = st.columns(3)
                with c_st3:
                    new_avail = st.number_input("Available Stock", min_value=0, max_value=500, value=def_avail, step=1, key="studio_new_avail")
                with c_st4:
                    new_thresh = st.number_input("Low Stock Threshold", min_value=0, max_value=200, value=def_thresh, step=1, key="studio_new_thresh")
                with c_st5:
                    new_exp = st.number_input("Expiring Soon", min_value=0, max_value=100, value=def_exp, step=1, key="studio_new_exp")

                if st.button(f"⚡ Update Stock for {stock_bg}", type="primary", use_container_width=True, key="btn_update_stock"):
                    updated_inv = update_inventory_units(
                        st.session_state["active_inventory_df"],
                        blood_group=stock_bg,
                        available_units=new_avail,
                        low_stock_threshold=new_thresh,
                        units_expiring_soon=new_exp,
                    )
                    st.session_state["active_inventory_df"] = updated_inv
                    st.session_state["data_modified"] = True
                    st.session_state["last_change_event"] = f"Updated inventory for {stock_bg}: {new_avail} units"
                    st.success(f"✅ Inventory for {stock_bg} updated to {new_avail} units! Stock risk recalculated.")
                    st.rerun()

                st.markdown("###### Multi-Group Inventory Overview (All 8 Groups)")
                st.dataframe(inventory_df, use_container_width=True, hide_index=True)

            with sub_sim:
                st.markdown("##### 🎛️ Rapid What-If Scenario Sandbox")
                st.caption("Test hypothetical clinical stress scenarios without permanently modifying records.")

                sim_surge = st.slider("Demand Surge Factor", min_value=0.5, max_value=3.0, value=1.0, step=0.1, help="Simulate sudden demand change (e.g. 1.5 = +50% surge)")
                sim_lead = st.slider("Simulated Replenishment Lead Time (Days)", 1, 14, lead_time)
                sim_stock = st.slider("Simulated Available Units", 0, 150, cur_stock)

                sim_metrics = compute_inventory_metrics(
                    current_stock=sim_stock,
                    history_demand=group_df["demand_units"] * sim_surge,
                    lead_time_days=sim_lead,
                    service_level=service_level,
                )
                sim_risk = compute_stock_risk_status(
                    current_stock=sim_stock,
                    safety_stock=sim_metrics["safety_stock"],
                    reorder_point=sim_metrics["reorder_point"],
                    forecast_demand=int(forecast_sum * sim_surge),
                )

                st.markdown("###### Scenario Simulation Results:")
                col_sb1, col_sb2 = st.columns(2)
                col_sb1.metric("Simulated Safety Stock", f"{sim_metrics['safety_stock']} units")
                col_sb2.metric("Simulated Reorder Point", f"{sim_metrics['reorder_point']} units")
                col_sb3, col_sb4 = st.columns(2)
                col_sb3.metric("Simulated Risk Level", sim_risk["badge"])
                col_sb4.metric("Recommended Order", f"{sim_metrics['recommended_order']} units")

        with col_studio_out:
            st.markdown("### 📤 Live AI Output & Decision Engine")
            st.markdown(
                f"<div style='display:flex;gap:8px;align-items:center;margin-bottom:12px;'>"
                f"<span style='background:#b71c1c;color:white;padding:3px 10px;border-radius:12px;font-size:0.85rem;font-weight:600;'>Group: {selected_blood_group}</span>"
                f"<span style='background:#f1f3f5;color:#333;padding:3px 10px;border-radius:12px;font-size:0.85rem;'>Model: {selected_model_name}</span>"
                f"<span style='background:#f1f3f5;color:#333;padding:3px 10px;border-radius:12px;font-size:0.85rem;'>Horizon: {forecast_horizon} Days</span>"
                f"<span style='background:#f1f3f5;color:#333;padding:3px 10px;border-radius:12px;font-size:0.85rem;'>Lead Time: {lead_time}d</span>"
                f"</div>",
                unsafe_allow_html=True,
            )

            if st.session_state.get("last_change_event"):
                st.info(f"⚡ **Recent Ingestion Event:** {st.session_state['last_change_event']}")

            st.markdown("#### 1. Real-Time Operational Indicators")
            g_c1, g_c2, g_c3 = st.columns(3)
            g_c1.metric("Current Stock", f"{cur_stock} units")
            g_c2.metric(f"Forecast Demand ({forecast_horizon}d)", f"{forecast_sum} units")
            g_c3.metric(
                "Net Balance",
                f"{projected_gap:+d} units",
                delta="Surplus" if projected_gap >= 0 else "Deficit Alert",
                delta_color="normal" if projected_gap >= 0 else "inverse",
            )

            g_c4, g_c5, g_c6 = st.columns(3)
            g_c4.metric("Safety Stock (SS)", f"{opt_metrics['safety_stock']} units")
            g_c5.metric("Reorder Point (ROP)", f"{opt_metrics['reorder_point']} units")
            g_c6.metric(
                "Stock Risk Status",
                stock_risk["level"],
                delta=stock_risk["badge"],
                delta_color="normal" if stock_risk["level"] == "Normal" else "inverse",
            )

            st.markdown("#### 2. Synchronized Demand Trajectory & Forecast Bounds")
            fig_live = go.Figure()

            recent_hist = group_df.tail(45)
            fig_live.add_trace(
                go.Scatter(
                    x=recent_hist["date"],
                    y=recent_hist["demand_units"],
                    mode="lines+markers",
                    name="Historical Observed Demand",
                    line=dict(color="#495057", width=2),
                    marker=dict(size=5),
                )
            )

            fig_live.add_trace(
                go.Scatter(
                    x=forecast_df["date"],
                    y=forecast_df["upper_bound"],
                    mode="lines",
                    line=dict(width=0),
                    showlegend=False,
                    name="Upper Bound",
                )
            )
            fig_live.add_trace(
                go.Scatter(
                    x=forecast_df["date"],
                    y=forecast_df["lower_bound"],
                    mode="lines",
                    line=dict(width=0),
                    fill="tonexty",
                    fillcolor="rgba(183, 28, 28, 0.15)",
                    showlegend=False,
                    name="Lower Bound",
                )
            )

            fig_live.add_trace(
                go.Scatter(
                    x=forecast_df["date"],
                    y=forecast_df["predicted_demand_units"],
                    mode="lines+markers",
                    line=dict(color="#b71c1c", width=3, dash="solid"),
                    marker=dict(size=8, color="#b71c1c"),
                    name=f"AI Forecast ({selected_model_name})",
                )
            )

            fig_live.update_layout(
                title=f"Demand History & Forward AI Forecast — Blood Group {selected_blood_group}",
                xaxis_title="Date",
                yaxis_title="Units Requested",
                hovermode="x unified",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                margin=dict(l=20, r=20, t=50, b=20),
                height=320,
            )
            st.plotly_chart(fig_live, use_container_width=True)

            st.markdown("#### 3. AI Automated Prescriptive Recommendation")
            if cur_stock <= opt_metrics["safety_stock"]:
                st.error(
                    f"🚨 **CRITICAL SHORTAGE DETECTED:** Available stock ({cur_stock} units) is below Safety Stock "
                    f"({opt_metrics['safety_stock']} units). **Action:** Mobilize emergency donor drives for "
                    f"**{opt_metrics['recommended_order']} units** immediately!"
                )
            elif cur_stock <= opt_metrics["reorder_point"]:
                st.warning(
                    f"⚠️ **REORDER POINT BREACHED:** Current inventory ({cur_stock} units) has crossed the ROP "
                    f"({opt_metrics['reorder_point']} units). **Action:** Order/collect **{opt_metrics['recommended_order']} units** "
                    f"to return to target safe buffer."
                )
            else:
                st.success(
                    f"✅ **BUFFER HEALTHY:** Current inventory ({cur_stock} units) comfortably exceeds the Reorder Point "
                    f"({opt_metrics['reorder_point']} units). Estimated **{opt_metrics['days_of_supply']} days** of supply remaining."
                )

            with st.expander("🩸 Emergency Compatible Donor Substitutes (Biological Fallback)", expanded=False):
                compat_donors = get_compatible_donors(selected_blood_group)
                donor_stocks = []
                for d in compat_donors:
                    d_row = inventory_df[inventory_df["blood_group"] == d]
                    stock_qty = int(d_row.iloc[0]["available_units"]) if not d_row.empty else 0
                    donor_stocks.append({
                        "Compatible Donor Group": d,
                        "Match Status": "Exact Match" if d == selected_blood_group else "Biological Substitute",
                        "Units in Bank": stock_qty,
                    })
                st.dataframe(pd.DataFrame(donor_stocks), use_container_width=True, hide_index=True)

            with st.expander(f"📋 View Detailed {forecast_horizon}-Day Numerical Forecast Table", expanded=False):
                fc_tbl = forecast_df.copy()
                fc_tbl["date"] = fc_tbl["date"].dt.strftime("%Y-%m-%d")
                fc_tbl = fc_tbl.rename(
                    columns={
                        "date": "Future Date",
                        "predicted_demand_units": "Point Forecast (Units)",
                        "lower_bound": f"Lower Bound ({int(service_level*100)}%)",
                        "upper_bound": f"Upper Bound ({int(service_level*100)}%)",
                    }
                )
                st.dataframe(fc_tbl, use_container_width=True, hide_index=True)

    # ==========================================
    # TAB 2: EXECUTIVE DASHBOARD & STOCK RISK
    # ==========================================
    with tab_overview:
        st.subheader("🏥 Real-Time Blood Bank Inventory Status & Risk Indicators")
        
        # Risk Alert Banner matching Slide 9 & 12
        if stock_risk["level"] == "Critical":
            st.error(
                f"🚨 **CRITICAL STOCK ALERT:** {selected_blood_group} is at a critical risk level! "
                f"Current stock ({cur_stock} units) is below Safety Stock ({opt_metrics['safety_stock']} units) or "
                f"insufficient for {forecast_horizon}-day projected demand ({forecast_sum} units). "
                f"**Immediate action:** Mobilize {opt_metrics['recommended_order']} units from donor drives."
            )
        elif stock_risk["level"] == "Low":
            st.warning(
                f"⚠️ **LOW STOCK REORDER WARNING:** {selected_blood_group} inventory ({cur_stock} units) "
                f"has breached the Reorder Point ({opt_metrics['reorder_point']} units). "
                f"Order or collect {opt_metrics['recommended_order']} units to return to target buffer."
            )
        else:
            st.success(
                f"✅ **NORMAL BUFFER:** {selected_blood_group} inventory ({cur_stock} units) "
                f"exceeds the Reorder Point ({opt_metrics['reorder_point']} units) and adequately buffers against "
                f"the forecasted {forecast_horizon}-day demand ({forecast_sum} units)."
            )

        if cur_expiring > 0:
            st.info(
                f"⏰ **EXPIRATION WARNING:** {cur_expiring} units of {selected_blood_group} are nearing expiration! "
                "Prioritize issue according to FIFO (First-In, First-Out) transfusion protocol."
            )

        # Multi-group stock table
        st.markdown("### 📋 Multi-Blood Group Real-Time Inventory & Risk Classification")
        
        with st.expander("⚡ Quick Adjust Facility Stock Level (Real-Time Synchronized)", expanded=False):
            col_ov1, col_ov2, col_ov3 = st.columns([1, 1, 1])
            with col_ov1:
                ov_bg = st.selectbox("Select Blood Group", available_groups, index=available_groups.index(selected_blood_group) if selected_blood_group in available_groups else 0, key="ov_stock_bg")
            with col_ov2:
                ov_cur_row = inventory_df[inventory_df["blood_group"] == ov_bg]
                ov_cur_val = int(ov_cur_row.iloc[0]["available_units"]) if not ov_cur_row.empty else 20
                ov_new_val = st.number_input("Available Stock (Units)", min_value=0, max_value=500, value=ov_cur_val, step=1, key="ov_stock_val")
            with col_ov3:
                st.write("")
                st.write("")
                if st.button("Apply Stock Update", key="btn_apply_ov_stock", use_container_width=True):
                    st.session_state["active_inventory_df"] = update_inventory_units(
                        st.session_state["active_inventory_df"],
                        blood_group=ov_bg,
                        available_units=ov_new_val,
                    )
                    st.session_state["data_modified"] = True
                    st.session_state["last_change_event"] = f"Adjusted {ov_bg} stock to {ov_new_val} units"
                    st.success(f"Updated {ov_bg} stock to {ov_new_val} units!")
                    st.rerun()

        health_summary_df = generate_inventory_health_summary(
            inventory_df,
            demand_df,
            lead_time_days=lead_time,
            service_level=service_level,
            forecast_map=horizon_snap["group_horizon_forecasts"],
            horizon=forecast_horizon,
        )
        st.dataframe(health_summary_df, use_container_width=True, hide_index=True)

        st.markdown("### 🧬 Standard Component Storage & Shelf-Life Guidelines (Slide 5 & 14)")
        col_s1, col_s2, col_s3, col_s4 = st.columns(4)
        col_s1.info(f"**Whole Blood**\n\n• Shelf life: **{SHELF_LIFE_DAYS['Whole Blood']} days**\n• Storage: 2°C to 6°C\n• Target: Massive hemorrhage")
        col_s2.info(f"**Packed RBCs (PRBC)**\n\n• Shelf life: **{SHELF_LIFE_DAYS['Packed Red Blood Cells (PRBC)']} days**\n• Storage: 2°C to 6°C\n• Target: Anemia & surgery")
        col_s3.warning(f"**Platelets**\n\n• Shelf life: **{SHELF_LIFE_DAYS['Platelets']} days**\n• Storage: 20°C to 24°C (Agitated)\n• Target: Thrombocytopenia")
        col_s4.success(f"**Fresh Frozen Plasma (FFP)**\n\n• Shelf life: **{SHELF_LIFE_DAYS['Fresh Frozen Plasma (FFP)']} days**\n• Storage: ≤ -18°C\n• Target: Coagulation deficiency")

        st.markdown("---")
        st.markdown("### 📋 Executive Clinical Operational Audit & Review Report")
        score_val, score_rating = calculate_facility_readiness_score(inventory_df)

        c_rep1, c_rep2, c_rep3 = st.columns([1.2, 1.5, 1])
        with c_rep1:
            st.metric("Facility Preparedness Score", f"{score_val} / 100", score_rating)
        with c_rep2:
            st.info(f"**Readiness Status:** {score_rating}\n\nAutomated synthesis of real-time inventory buffers, safety stock, and AI holdout validation.")
        with c_rep3:
            report_md_str = generate_audit_report_markdown(
                inventory_df=inventory_df,
                demand_df=demand_df,
                metrics_df=metrics_df,
                key_forecasts=key_forecasts,
                facility_name=active_fac_name,
                horizon=forecast_horizon,
                active_model_name=selected_model_name,
                group_horizon_forecasts=horizon_snap["group_horizon_forecasts"],
                redistribution_summary=st.session_state.get("last_redistribution_summary"),
                simulation_summary=st.session_state.get("last_simulation_summary"),
            )
            st.download_button(
                label="📥 Download Clinical Audit Report (.md)",
                data=report_md_str,
                file_name="blood_bank_clinical_audit_report.md",
                mime="text/markdown",
                use_container_width=True,
            )

        with st.expander("📄 View Live Rendered Audit Report (Formatted)", expanded=False):
            st.markdown(report_md_str)

    # ==========================================
    # TAB 3: AI CLINICAL DECISION COPILOT
    # ==========================================
    with tab_copilot:
        st.subheader("🤖 AI Clinical Decision Support Copilot & Operations Assistant")
        st.caption(
            "Offline-capable expert clinical decision support synthesizing real-time inventory levels, "
            "predictive time-series forecasts, biological immunohematology compatibility, and donor readiness."
        )

        st.markdown("##### ⚡ Quick Clinical Intelligence Inquiries")
        col_chip1, col_chip2, col_chip3 = st.columns(3)
        col_chip4, col_chip5, col_chip6 = st.columns(3)

        if "copilot_active_query" not in st.session_state:
            st.session_state["copilot_active_query"] = PRESET_QUICK_QUESTIONS[0]

        if col_chip1.button(PRESET_QUICK_QUESTIONS[0], use_container_width=True):
            st.session_state["copilot_active_query"] = PRESET_QUICK_QUESTIONS[0]
        if col_chip2.button(PRESET_QUICK_QUESTIONS[1], use_container_width=True):
            st.session_state["copilot_active_query"] = PRESET_QUICK_QUESTIONS[1]
        if col_chip3.button(PRESET_QUICK_QUESTIONS[2], use_container_width=True):
            st.session_state["copilot_active_query"] = PRESET_QUICK_QUESTIONS[2]
        if col_chip4.button(PRESET_QUICK_QUESTIONS[3], use_container_width=True):
            st.session_state["copilot_active_query"] = PRESET_QUICK_QUESTIONS[3]
        if col_chip5.button(PRESET_QUICK_QUESTIONS[4], use_container_width=True):
            st.session_state["copilot_active_query"] = PRESET_QUICK_QUESTIONS[4]
        if col_chip6.button(PRESET_QUICK_QUESTIONS[5], use_container_width=True):
            st.session_state["copilot_active_query"] = PRESET_QUICK_QUESTIONS[5]

        st.markdown("---")
        custom_q = st.text_input(
            "Or ask a custom question (e.g., 'Emergency surge of 15 units A+', 'Evaluate donor readiness'):",
            value=st.session_state["copilot_active_query"],
            key="copilot_text_input",
        )

        copilot_response = ask_blood_bank_copilot(
            query=custom_q,
            inventory_df=inventory_df,
            demand_df=demand_df,
            donor_df=st.session_state["donor_registry"],
            hospital_reqs_df=st.session_state["hospital_requests"],
            selected_bg=selected_blood_group,
            lead_time=lead_time,
            service_level=service_level,
            forecast_map=horizon_snap["group_horizon_forecasts"],
            horizon=forecast_horizon,
        )

        st.markdown("#### 🎯 Clinical Copilot Diagnostic & Operational Guidance")
        c_k1, c_k2, c_k3 = st.columns(3)
        metrics_dict = copilot_response["key_metrics"]
        m_items = list(metrics_dict.items())
        if len(m_items) >= 1:
            c_k1.metric(m_items[0][0], m_items[0][1])
        if len(m_items) >= 2:
            c_k2.metric(m_items[1][0], m_items[1][1])
        if len(m_items) >= 3:
            c_k3.metric(m_items[2][0], m_items[2][1])

        st.markdown(copilot_response["answer_markdown"])

        st.markdown("##### 🩺 Prioritized Clinical Action Directives:")
        for idx, act in enumerate(copilot_response["action_items"], 1):
            st.success(f"**Step {idx}:** {act}")

    # ==========================================
    # TAB 4: AI DEMAND FORECASTING
    # ==========================================
    with tab_forecast:
        st.subheader(f"🔮 Demand Forecasting Engine — Blood Group {selected_blood_group}")

        if sel_eval["is_ml_model"]:
            best_rec = recommend_best_model(metrics_df)
            st.info(
                f"⭐ **AI Top Recommended Model:** **{best_rec['best_model']}** (Held-Out Test MAE: `{best_rec['mae']:.2f}` units/day, RMSE: `{best_rec['rmse']:.2f}`, R²: `{best_rec['r2']:.2f}`). "
                f"{best_rec['rationale']}"
            )
            st.caption(
                f"**Chronological Split:** Train `{eval_metadata['train_rows']}` rows ({eval_metadata.get('train_range', '')}) | "
                f"Validation `{eval_metadata['val_rows']}` rows ({eval_metadata.get('val_range', '')}) | "
                f"Held-Out Test `{eval_metadata['test_rows']}` rows ({eval_metadata.get('test_range', '')})"
            )
            if eval_metadata.get("ensemble_weights"):
                w_str = " • ".join(f"{k}: `{v*100:.1f}%`" for k, v in eval_metadata["ensemble_weights"].items())
                st.caption(f"**AI Stacking Weights (Learned on Validation Split):** {w_str}")
        else:
            st.warning(f"ℹ️ **Rule-Based Statistical Mode:** {sel_eval.get('limitation_note', 'Insufficient history for ML training.')}")

        tr_mae_v = selected_eval_metrics.get("Train MAE")
        tr_r2_v = selected_eval_metrics.get("Train R²")
        te_mae_v = selected_eval_metrics.get("MAE (units/day)")
        te_rmse_v = selected_eval_metrics.get("RMSE (units/day)")
        te_mape_v = selected_eval_metrics.get("MAPE (%)")
        te_r2_v = selected_eval_metrics.get("R² Score")
        st.caption(
            f"Active Model: **{selected_model_name}** | Horizon: **{forecast_horizon} days** | "
            f"Train MAE / R²: **{tr_mae_v if pd.notna(tr_mae_v) else 'N/A'} / {tr_r2_v if pd.notna(tr_r2_v) else 'N/A'}** | "
            f"Held-Out Test MAE / RMSE / MAPE / R²: **{te_mae_v if pd.notna(te_mae_v) else 'N/A'} / "
            f"{te_rmse_v if pd.notna(te_rmse_v) else 'N/A'} / "
            f"{f'{te_mape_v}%' if pd.notna(te_mape_v) else 'N/A'} / "
            f"{te_r2_v if pd.notna(te_r2_v) else 'N/A'}**"
        )

        with st.expander(f"➕ Quick Insert Observation for {selected_blood_group}", expanded=False):
            fc_c1, fc_c2, fc_c3 = st.columns([1, 1, 1])
            with fc_c1:
                fc_next_dt = (group_df["date"].max() + pd.Timedelta(days=1)).date()
                fc_in_dt = st.date_input("Date", value=fc_next_dt, key="fc_ins_date")
            with fc_c2:
                fc_in_units = st.number_input("Demand Units", min_value=0, max_value=500, value=15, step=1, key="fc_ins_units")
            with fc_c3:
                st.write("")
                st.write("")
                if st.button("Add Record & Retrain", key="btn_fc_add_record", use_container_width=True):
                    st.session_state["active_demand_df"] = insert_or_update_demand_record(
                        st.session_state["active_demand_df"],
                        entry_date=fc_in_dt,
                        blood_group=selected_blood_group,
                        demand_units=fc_in_units,
                        mode="add",
                    )
                    st.session_state["data_modified"] = True
                    st.session_state["last_change_event"] = f"Added {fc_in_units} units for {selected_blood_group} on {fc_in_dt}"
                    st.success(f"Added {fc_in_units} units for {selected_blood_group}! Models retrained.")
                    st.rerun()

        col_fc1, col_fc2 = st.columns(2)
        with col_fc1:
            st.markdown("#### 1. Historical Demand with 7-Day & 14-Day Moving Averages")
            hist_plot_df = group_df.tail(120).copy()
            hist_plot_df["7-Day Moving Avg"] = hist_plot_df["demand_units"].rolling(7).mean()
            hist_plot_df["14-Day Moving Avg"] = hist_plot_df["demand_units"].rolling(14).mean()

            fig_hist = px.line(
                hist_plot_df,
                x="date",
                y=["demand_units", "7-Day Moving Avg", "14-Day Moving Avg"],
                title=f"Historical Demand Trend (Last 120 Days) — {selected_blood_group}",
                color_discrete_map={
                    "demand_units": "#dc3545",
                    "7-Day Moving Avg": "#0d6efd",
                    "14-Day Moving Avg": "#198754",
                },
            )
            fig_hist.update_layout(xaxis_title="Date", yaxis_title="Units Requested", legend_title="Series")
            st.plotly_chart(fig_hist, use_container_width=True)

        with col_fc2:
            st.markdown("#### 2. Chronological Held-Out Test Backtesting (Actual vs All Models)")
            if not test.empty and test_predictions:
                comp_df = test[["date", "demand_units"]].rename(columns={"demand_units": "Actual Demand"}).copy()
                for m_name, preds_arr in test_predictions.items():
                    if len(preds_arr) == len(comp_df):
                        comp_df[m_name] = preds_arr

                fig_comp = px.line(
                    comp_df.tail(60),
                    x="date",
                    y=comp_df.columns.drop("date"),
                    title=f"Held-Out Test Comparison (Last 60 Days of Test Split) — {selected_blood_group}",
                )
                fig_comp.update_layout(xaxis_title="Date", yaxis_title="Daily Units", legend_title="Model")
                st.plotly_chart(fig_comp, use_container_width=True)
            else:
                st.info("Insufficient history for ML backtest comparison plot (< 30 daily records).")

        col_fc3, col_fc4 = st.columns(2)
        with col_fc3:
            st.markdown(f"#### 3. Forward Forecast with {int(service_level*100)}% Confidence Bounds")
            fig_fc = go.Figure()
            # Upper bound
            fig_fc.add_trace(
                go.Scatter(
                    x=forecast_df["date"],
                    y=forecast_df["upper_bound"],
                    mode="lines",
                    line=dict(width=0),
                    showlegend=False,
                    name="Upper Bound",
                )
            )
            # Lower bound with fill
            fig_fc.add_trace(
                go.Scatter(
                    x=forecast_df["date"],
                    y=forecast_df["lower_bound"],
                    mode="lines",
                    line=dict(width=0),
                    fill="tonexty",
                    fillcolor="rgba(220, 53, 69, 0.15)",
                    showlegend=False,
                    name="Lower Bound",
                )
            )
            # Predicted value line
            fig_fc.add_trace(
                go.Scatter(
                    x=forecast_df["date"],
                    y=forecast_df["predicted_demand_units"],
                    mode="lines+markers",
                    line=dict(color="#b71c1c", width=3),
                    marker=dict(size=7),
                    name="Forecast Demand",
                )
            )
            fig_fc.update_layout(
                title=f"Predicted Daily Demand ({forecast_horizon} Days Ahead) — {selected_blood_group}",
                xaxis_title="Future Date",
                yaxis_title="Predicted Demand (Units)",
            )
            st.plotly_chart(fig_fc, use_container_width=True)

        with col_fc4:
            st.markdown("#### 4. Feature Importance & Model Interpretability (XAI)")
            if selected_model_name in models:
                imp_df = get_feature_importances(models[selected_model_name])
                if not imp_df.empty:
                    fig_imp = px.bar(
                        imp_df,
                        x="Importance (%)",
                        y="Feature",
                        orientation="h",
                        title=f"Feature Relative Contribution ({selected_model_name})",
                        color="Importance (%)",
                        color_continuous_scale="Reds",
                    )
                    fig_imp.update_layout(yaxis=dict(autorange="reversed"))
                    st.plotly_chart(fig_imp, use_container_width=True)
                else:
                    st.info("Feature importance not applicable for the selected model.")
            else:
                st.info("Seasonal naive baseline relies strictly on the 7-day cyclical lag.")

        st.markdown("#### 📥 Forecast Data Table & Export")
        fc_display = forecast_df.copy()
        fc_display["date"] = fc_display["date"].dt.strftime("%Y-%m-%d")
        st.dataframe(fc_display, use_container_width=True, hide_index=True)

        csv_buffer = io.StringIO()
        fc_display.to_csv(csv_buffer, index=False)
        st.download_button(
            label="📥 Download Detailed Forecast (CSV)",
            data=csv_buffer.getvalue(),
            file_name=f"forecast_{selected_blood_group}_{forecast_horizon}d.csv",
            mime="text/csv",
        )

        anomalies_df = detect_demand_anomalies(group_df)
        if not anomalies_df.empty:
            with st.expander(f"🚨 Statistical Demand Anomalies & Surge Spikes ({len(anomalies_df)} Detected Events)", expanded=False):
                st.caption("Adaptive rolling Z-score anomaly detector identifying unusual clinical demand surges, trauma clusters, or intake deficits.")
                st.dataframe(anomalies_df, use_container_width=True, hide_index=True)

    # ==========================================
    # TAB 5: INTER-HOSPITAL NETWORK REBALANCING
    # ==========================================
    with tab_network:
        st.subheader("🌐 Regional Inter-Hospital Supply Chain & Transfer Optimizer")
        st.markdown(
            "Multi-facility coordination across **National Blood Centre**, **District Hospital**, and **Rural Hospital**. "
            "Optimizes inter-hospital transfers to eliminate localized stockouts and minimize wastage."
        )

        fac_snapshots = st.session_state["facility_snapshots"]
        transfers_opt = optimize_inter_hospital_transfers(fac_snapshots, safety_buffer=10)

        col_net1, col_net2, col_net3, col_net4 = st.columns(4)
        col_net1.metric("Network Logistics Status", transfers_opt["network_status"])
        col_net2.metric("Recommended Transfers", f"{transfers_opt['total_transfers_count']} shipments")
        col_net3.metric("Total Units Rebalanced", f"{transfers_opt['total_units_rebalanced']} units")
        col_net4.metric("Critical Stockouts Averted", f"{transfers_opt['critical_stockouts_prevented']} alerts")

        st.markdown("#### 1. Cross-Facility Regional Blood Stock Comparison Matrix")
        comp_matrix = generate_facility_comparison_matrix(fac_snapshots)
        st.dataframe(comp_matrix, use_container_width=True, hide_index=True)

        st.markdown("#### 2. Priority Inter-Facility Dispatch & Transfer Routing Table")
        transfers_df = transfers_opt["transfers_df"]
        if not transfers_df.empty:
            st.dataframe(transfers_df, use_container_width=True, hide_index=True)

            with st.expander("⚡ Execute Inter-Facility Transfer Shipment", expanded=False):
                c_tr1, c_tr2, c_tr3, c_tr4 = st.columns(4)
                with c_tr1:
                    tr_src = st.selectbox("Source Facility (Surplus)", ["National Blood Centre", "District Hospital", "Rural Hospital"], key="tr_src_sel")
                with c_tr2:
                    tr_dst = st.selectbox("Destination Facility (Deficit)", ["Rural Hospital", "District Hospital", "National Blood Centre"], key="tr_dst_sel")
                with c_tr3:
                    tr_bg = st.selectbox("Blood Group", available_groups, key="tr_bg_sel")
                with c_tr4:
                    tr_units = st.number_input("Units to Transfer", min_value=1, max_value=50, value=5, key="tr_u_inp")

                if st.button("🚀 Dispatch Transfer Shipment Now", type="primary", use_container_width=True, key="btn_dispatch_tr"):
                    if tr_src == tr_dst:
                        st.error("Source and destination facilities must be different.")
                    else:
                        st.session_state["facility_snapshots"] = execute_network_transfer(
                            st.session_state["facility_snapshots"],
                            source_fac=tr_src,
                            dest_fac=tr_dst,
                            blood_group=tr_bg,
                            units=tr_units,
                        )
                        st.session_state["data_modified"] = True
                        st.session_state["last_change_event"] = f"Dispatched {tr_units}x {tr_bg} from {tr_src} to {tr_dst}"
                        st.success(f"✅ Dispatched {tr_units} units of {tr_bg} from {tr_src} to {tr_dst}! Inventories rebalanced.")
                        st.rerun()
        else:
            st.success("✅ All facilities currently maintain balanced reserves. Zero inter-hospital transfers required.")

    # ==========================================
    # TAB 6: DISASTER SURGE & MCI SIMULATOR
    # ==========================================
    with tab_disaster:
        st.subheader("🚨 Disaster Surge & Mass-Casualty Incident (MCI) Triage Simulator")
        st.markdown(
            "Stress-tests blood bank operational capacity against high-acuity mass-casualty surges "
            "(multi-vehicle highway collisions, catastrophic blast incidents, dengue hemorrhagic outbreaks). "
            "Evaluates universal donor exhaustion and emergency cross-match fallback limits."
        )

        preset_scenarios = get_preset_disaster_scenarios()
        selected_scenario = st.selectbox(
            "Select Disaster Scenario Preset",
            list(preset_scenarios.keys()),
            index=0,
            key="mci_scenario_sel",
        )
        scen_info = preset_scenarios[selected_scenario]

        c_sc1, c_sc2, c_sc3 = st.columns([2, 1, 1])
        with c_sc1:
            st.info(f"**Scenario Profile:** {scen_info['description']}\n\n**Severity Level:** `{scen_info['severity']}`")
        with c_sc2:
            st.metric("Estimated Casualties", f"{scen_info['casualties']} patients")
        with c_sc3:
            total_scen_demand = sum(scen_info["demand"].values())
            st.metric("Total Blood Demanded", f"{total_scen_demand} units")

        mci_result = simulate_disaster_surge(inventory_df, scenario_name=selected_scenario)

        col_res1, col_res2, col_res3, col_res4 = st.columns(4)
        col_res1.metric("Pre-Surge Stock", f"{mci_result['pre_stock_total']} units")
        col_res2.metric("Total Units Allocated", f"{mci_result['total_allocated']} / {mci_result['total_requested']} units")
        col_res3.metric(
            "Shortfall Encountered",
            f"{mci_result['shortfall']} units",
            delta="Stock Shortage" if mci_result['shortfall'] > 0 else "Fully Met",
            delta_color="inverse" if mci_result['shortfall'] > 0 else "normal",
        )
        col_res4.metric("Operational Runway", f"~{mci_result['hours_of_runway']} hours")

        if mci_result["shortfall"] > 0:
            st.error(
                f"🚨 **CRITICAL DISASTER DEFICIT:** Blood bank inventory exhausted! Shortfall of {mci_result['shortfall']} units. "
                "Immediate regional code-black mobilization required."
            )
        else:
            st.success("✅ **SURGE CONTAINED:** All emergency casualty transfusions successfully met by current bank reserves and biological substitutes.")

        if mci_result["exhausted_groups"]:
            st.warning(f"⚠️ **Blood Groups Completely Depleted to Zero:** {', '.join(mci_result['exhausted_groups'])}")

        st.markdown("#### 1. Blood Group Pre- vs Post-Surge Impact Breakdown")
        st.dataframe(mci_result["impact_df"], use_container_width=True, hide_index=True)

        st.markdown("#### 2. Emergency Operational Directives & MCI Action Checklist")
        for directive in mci_result["emergency_checklist"]:
            if "CRITICAL" in directive or "SHORTFALL" in directive:
                st.error(f"• {directive}")
            else:
                st.info(f"• {directive}")

    # ==========================================
    # TAB 7: FEFO SPOILAGE & SHELF-LIFE PLANNER
    # ==========================================
    with tab_spoilage:
        st.subheader("⏳ Blood Component Shelf-Life & FEFO (First-Expired, First-Out) Optimization")
        st.markdown(
            "Blood components have distinct biological lifespans. Enforcing **FEFO** allocation "
            "prioritizes units nearing expiration for immediate scheduled transfusions, drastically cutting discard wastage and costs."
        )

        col_cv1, col_cv2, col_cv3, col_cv4 = st.columns(4)
        col_cv1.info("**Packed RBCs (PRBC)**\n\n• Lifespan: **42 Days**\n• Cost: ₹1,600 / unit\n• Temp: 2°C to 6°C")
        col_cv2.warning("**Platelets (Agitated)**\n\n• Lifespan: **5 Days** (Ultra-perishable)\n• Cost: ₹1,800 / unit\n• Temp: 20°C to 24°C")
        col_cv3.info("**Whole Blood**\n\n• Lifespan: **35 Days**\n• Cost: ₹1,400 / unit\n• Temp: 2°C to 6°C")
        col_cv4.success("**Fresh Frozen Plasma**\n\n• Lifespan: **365 Days**\n• Cost: ₹1,200 / unit\n• Temp: ≤ -18°C")

        st.markdown("#### 1. Inventory Batch Age Distribution Cohorts")
        batch_breakdown_df = generate_component_batch_breakdown(inventory_df)
        st.dataframe(batch_breakdown_df, use_container_width=True, hide_index=True)

        st.markdown("#### 2. Outdating Velocity & Discard Risk Matrix (3-Day Horizon)")
        spoilage_matrix_df = compute_spoilage_risk_matrix(inventory_df, demand_df)
        st.dataframe(spoilage_matrix_df, use_container_width=True, hide_index=True)

        total_financial_risk = int(spoilage_matrix_df["Financial Risk (₹)"].sum())
        total_units_risk = int(spoilage_matrix_df["Projected Waste (Units)"].sum())
        if total_units_risk > 0:
            st.warning(f"⚠️ **Financial Outdating Risk:** ₹{total_financial_risk:,} ({total_units_risk} units projected to outdate without FEFO priority dispatch).")
        else:
            st.success("✅ **Zero Waste Projected:** Expected clinical demand exceeds near-expiry batches across all groups.")

        st.markdown("#### 3. Interactive FEFO Order Dispatch Simulator")
        col_ff1, col_ff2, col_ff3 = st.columns([1, 1, 1.2])
        with col_ff1:
            fefo_bg = st.selectbox("Select Target Blood Group", available_groups, key="fefo_bg_sel")
        with col_ff2:
            fefo_qty = st.number_input("Units to Dispatch", min_value=1, max_value=60, value=8, key="fefo_qty_inp")
        with col_ff3:
            st.write("")
            st.write("")
            fefo_run_btn = st.button("🚀 Simulate FEFO Allocation", type="primary", use_container_width=True, key="btn_fefo_run")

        if fefo_run_btn:
            fefo_res = generate_fefo_dispatch_queue(batch_breakdown_df, requested_group=fefo_bg, units_needed=fefo_qty)
            st.markdown(f"##### FEFO Allocation Result for {fefo_qty} units of {fefo_bg}:")
            c_fa1, c_fa2, c_fa3 = st.columns(3)
            c_fa1.metric("Units Allocated", f"{fefo_res['units_allocated']} / {fefo_qty}")
            c_fa2.metric("Waste Prevented", f"{fefo_res['waste_prevented_units']} units", delta="FEFO Saved", delta_color="normal")
            c_fa3.metric("Financial Savings", f"₹{fefo_res['savings_inr']:,}", delta="Saved Cost", delta_color="normal")

            st.write("**Cohort Allocation Breakdown:**")
            fefo_df = pd.DataFrame(
                [{"Age Cohort": k, "Units Drawn": v} for k, v in fefo_res["cohort_breakdown"].items()]
            )
            st.dataframe(fefo_df, use_container_width=True, hide_index=True)
            st.success(fefo_res["message"])

    # ==========================================
    # TAB 8: EXPLORATORY DATA ANALYSIS (EDA)
    # ==========================================
    with tab_eda:
        st.subheader("📊 Exploratory Data Analysis & Demand Seasonality (Review 0 Slide 6 & 11)")
        st.markdown(
            "In-depth analysis of blood demand distributions, weekly cyclicality, monthly seasonality, "
            "and collection-to-request dynamics."
        )

        col_eda1, col_eda2 = st.columns(2)
        with col_eda1:
            st.markdown("#### 1. Demand Distribution Across Blood Groups")
            fig_box = px.box(
                demand_df,
                x="blood_group",
                y="demand_units",
                color="blood_group",
                title="Daily Demand Distribution by Blood Group (Variance & Outliers)",
                points="outliers",
            )
            fig_box.update_layout(xaxis_title="Blood Group", yaxis_title="Daily Units Requested", showlegend=False)
            st.plotly_chart(fig_box, use_container_width=True)

        with col_eda2:
            st.markdown("#### 2. Weekly Demand Seasonality")
            dow_df = demand_df.copy()
            dow_df["Day of Week"] = dow_df["date"].dt.day_name()
            dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            dow_avg = dow_df.groupby(["Day of Week", "blood_group"])["demand_units"].mean().reset_index()

            fig_dow = px.bar(
                dow_avg[dow_avg["blood_group"] == selected_blood_group],
                x="Day of Week",
                y="demand_units",
                category_orders={"Day of Week": dow_order},
                title=f"Average Daily Demand by Day of Week — {selected_blood_group}",
                color="demand_units",
                color_continuous_scale="Reds",
            )
            fig_dow.update_layout(yaxis_title="Average Units Requested")
            st.plotly_chart(fig_dow, use_container_width=True)

        col_eda3, col_eda4 = st.columns(2)
        with col_eda3:
            st.markdown("#### 3. Monthly Demand Trends Over Time")
            month_df = demand_df.copy()
            month_df["Year-Month"] = month_df["date"].dt.to_period("M").astype(str)
            monthly_totals = month_df.groupby(["Year-Month", "blood_group"])["demand_units"].sum().reset_index()
            
            fig_month = px.line(
                monthly_totals[monthly_totals["blood_group"] == selected_blood_group],
                x="Year-Month",
                y="demand_units",
                title=f"Total Monthly Demand Over Time — {selected_blood_group}",
                markers=True,
            )
            fig_month.update_layout(xaxis_title="Month", yaxis_title="Total Monthly Units")
            st.plotly_chart(fig_month, use_container_width=True)

        with col_eda4:
            st.markdown("#### 4. Blood Group Aggregate Demand Share")
            total_by_bg = demand_df.groupby("blood_group")["demand_units"].sum().reset_index()
            fig_pie = px.pie(
                total_by_bg,
                names="blood_group",
                values="demand_units",
                title="Total Historical Demand Share by Blood Group",
                hole=0.4,
                color_discrete_sequence=px.colors.sequential.Reds_r,
            )
            st.plotly_chart(fig_pie, use_container_width=True)

    # ==========================================
    # TAB 5: SAFETY STOCK & ROP PLANNER
    # ==========================================
    with tab_inventory:
        st.subheader("📦 Inventory Optimization & Safety Stock (ROP) Calculator (Review 0 Slide 8 & 9)")
        st.markdown(
            """
            Applies standard Supply Chain Management and Operations Research theory to determine optimal 
            buffer stock, minimizing the probability of shortages while controlling storage wastage.
            """
        )

        col_opt1, col_opt2, col_opt3, col_opt4 = st.columns(4)
        col_opt1.metric("Average Daily Demand (D)", f"{opt_metrics['avg_daily_demand']} units")
        col_opt2.metric("Safety Stock (SS)", f"{opt_metrics['safety_stock']} units")
        col_opt3.metric("Reorder Point (ROP)", f"{opt_metrics['reorder_point']} units")
        col_opt4.metric("Days of Supply Left", f"{opt_metrics['days_of_supply']} days")

        st.markdown("---")
        col_formula, col_rec = st.columns([1.2, 1])
        with col_formula:
            st.markdown("#### 📐 Mathematical Formulations")
            st.latex(r"SS = Z \times \sigma_D \times \sqrt{L}")
            st.latex(r"ROP = (\bar{D} \times L) + SS")
            st.markdown(
                f"""
                - **Average Daily Demand ($\\bar{{D}}$):** {opt_metrics['avg_daily_demand']} units/day
                - **Demand Standard Deviation ($\\sigma_D$):** {opt_metrics['std_daily_demand']} units
                - **Replenishment Lead Time ($L$):** {lead_time} days
                - **Service Level Factor ($Z$ for {int(service_level*100)}%):** {opt_metrics['z_score']}
                - **Lead Time Demand ($\\bar{{D}} \\times L$):** {opt_metrics['lead_time_demand']} units
                - **Calculated Safety Stock ($SS$):** **{opt_metrics['safety_stock']} units**
                - **Calculated Reorder Point ($ROP$):** **{opt_metrics['reorder_point']} units**
                """
            )

        with col_rec:
            st.markdown("#### 🎯 Decision Support Recommendation")
            st.markdown(f"**Current Stock:** `{cur_stock} units`")
            st.markdown(f"**Inventory Health:** `{opt_metrics['stock_status']}`")
            st.markdown(f"**Stock-Risk Indicator:** `{stock_risk['badge']}`")

            if opt_metrics["recommended_order"] > 0:
                st.error(
                    f"🚨 **Action Required:** Inventory is below Reorder Point ({opt_metrics['reorder_point']} units).\n\n"
                    f"**Suggested Replenishment:** **{opt_metrics['recommended_order']} units** to restore target reserve."
                )
            else:
                st.success(
                    f"✅ **Stock Level Adequate:** Current stock ({cur_stock} units) exceeds Reorder Point ({opt_metrics['reorder_point']} units). "
                    "No immediate donation campaign required."
                )

        with st.expander("📖 Inventory Model Assumptions & Academic Planning Disclaimer", expanded=False):
            for assumption in get_inventory_assumptions():
                st.markdown(f"- {assumption}")

    # ==========================================
    # TAB 6: EMERGENCY ALLOCATION MATRIX
    # ==========================================
    with tab_emergency:
        st.subheader("🩸 Emergency Cross-Matching & Compatibility Matrix (Review 0 Slide 8)")
        st.markdown(
            """
            In acute mass-casualty events or sudden blood shortages, clinicians rely on biological compatibility 
            hierarchies to allocate compatible substitute units when the identical blood group is depleted.
            """
        )

        col_c1, col_c2 = st.columns(2)
        with col_c1:
            st.markdown("#### 🔍 Recipient Compatibility Lookup")
            lookup_recipient = st.selectbox("Select Patient (Recipient) Blood Group", available_groups, index=0)
            valid_donors = get_compatible_donors(lookup_recipient)
            st.write(f"Patient with **{lookup_recipient}** can safely receive RBCs from:")
            st.info(", ".join([f"**{d}**" for d in valid_donors]))

        with col_c2:
            st.markdown("#### 🔍 Donor Compatibility Lookup")
            lookup_donor = st.selectbox(
                "Select Donor Blood Group",
                available_groups,
                index=available_groups.index("O-") if "O-" in available_groups else 0,
            )
            valid_recipients = get_compatible_recipients(lookup_donor)
            st.write(f"Donor with **{lookup_donor}** can safely donate RBCs to:")
            st.success(", ".join([f"**{r}**" for r in valid_recipients]))

        st.markdown("#### 📊 Standard ABO and Rh D Compatibility Grid")
        compat_grid = get_compatibility_matrix_df()
        st.dataframe(compat_grid, use_container_width=True)

        st.markdown("---")
        st.subheader("🚨 Emergency Shortage Allocation Simulator")
        st.markdown(
            "Simulate a trauma center emergency surge where units of a specific blood group are needed immediately."
        )

        col_sim1, col_sim2 = st.columns([1, 1.5])
        with col_sim1:
            sim_group = st.selectbox("Emergency Patient Blood Group", available_groups, key="sim_grp")
            sim_units = st.number_input("Units Needed", min_value=1, max_value=100, value=15)
            run_sim_btn = st.button("🚀 Run Emergency Allocation Simulation")

        with col_sim2:
            if run_sim_btn:
                sim_result = simulate_emergency_allocation(inventory_df, sim_group, sim_units)
                st.markdown(f"### Allocation Outcome for {sim_units} units of {sim_group}")
                if sim_result["success"]:
                    st.success(f"✅ **Full Request Satisfied!** Total allocated: {sim_result['units_allocated']}/{sim_units} units.")
                else:
                    st.error(
                        f"❌ **Shortfall Encountered!** Only {sim_result['units_allocated']} units available across all compatible donors. "
                        f"Shortfall: {sim_result['shortfall']} units."
                    )

                st.markdown("**Breakdown of Allocated Units by Donor Group:**")
                plan_df = pd.DataFrame(
                    [
                        {"Donor Group": g, "Units Taken": u, "Is Exact Match": (g == sim_group)}
                        for g, u in sim_result["allocation_plan"].items()
                    ]
                )
                st.dataframe(plan_df, use_container_width=True, hide_index=True)

                if sim_result["substitutions_used"]:
                    st.warning(
                        f"⚠️ **Cross-Group Substitutions Utilized:** {', '.join(sim_result['substitutions_used'])}. "
                        "Notify attending hematologist."
                    )

    # ==========================================
    # TAB 7: HOSPITAL REQUESTS & DONOR OPERATIONS
    # ==========================================
    with tab_hospital:
        st.subheader("🏥 Hospital Requests & Centralized Donor Registry (Review 0 Slide 6 & 10)")
        st.markdown(
            "Role-based platform integrating Hospital Emergency Requests with Donor Registry Mobilization. "
            "New clinical requests can be queued or fulfilled directly from available inventory in real time."
        )

        st.markdown("#### 1. Clinical Hospital Blood Requests")
        hospital_reqs = st.session_state["hospital_requests"]
        st.dataframe(hospital_reqs, use_container_width=True, hide_index=True)

        st.markdown("##### ➕ Submit New Clinical Hospital Request")
        col_req1, col_req2, col_req3, col_req4 = st.columns(4)
        with col_req1:
            new_hosp = st.text_input("Hospital Name", "District Trauma Hospital", key="req_hosp")
            new_ward = st.text_input("Department / Ward", "Emergency Trauma ICU", key="req_ward")
        with col_req2:
            new_bg = st.selectbox("Requested Blood Group", available_groups, key="req_bg")
            new_qty = st.number_input("Units Requested", min_value=1, max_value=50, value=3, key="req_qty")
        with col_req3:
            new_urgency = st.selectbox("Urgency", ["🚨 Emergency", "⚠️ Urgent", "Routine"], key="req_urgency")
            auto_fulfill = st.checkbox("Auto-fulfill & deduct from bank inventory", value=True, key="req_auto_fulfill")
        with col_req4:
            st.write("")
            st.write("")
            submit_req_btn = st.button("🚀 Submit Request", type="primary", use_container_width=True, key="btn_submit_req")

        if submit_req_btn:
            status_val = "Pending Review"
            if auto_fulfill:
                current_inv_df = st.session_state["active_inventory_df"]
                bg_inv = current_inv_df[current_inv_df["blood_group"] == new_bg]
                avail_units = int(bg_inv.iloc[0]["available_units"]) if not bg_inv.empty else 0
                if avail_units >= new_qty:
                    new_avail = avail_units - new_qty
                    st.session_state["active_inventory_df"] = update_inventory_units(
                        current_inv_df, blood_group=new_bg, available_units=new_avail
                    )
                    status_val = "Fulfilled & Dispatched"
                    st.success(f"✅ Request fulfilled! Allocated {new_qty} units of {new_bg}. Remaining stock: {new_avail} units.")
                else:
                    status_val = "Shortage - Fallback Alert"
                    st.warning(f"⚠️ Partial/Shortage: Only {avail_units} units available for {new_bg} ({new_qty} requested). Fallback crossmatch triggered!")
            else:
                st.info(f"✅ Request submitted for {new_qty} units of {new_bg}! Status: Pending Review.")

            updated_reqs, req_id = add_hospital_request(
                hospital_reqs,
                hospital_name=new_hosp,
                blood_group=new_bg,
                units_requested=new_qty,
                urgency_level=new_urgency,
                ward=new_ward,
                status=status_val,
            )
            st.session_state["hospital_requests"] = updated_reqs
            st.session_state["data_modified"] = True
            st.session_state["last_change_event"] = f"Hospital request {req_id} ({new_qty}x {new_bg}) submitted"
            st.rerun()

        st.markdown("---")
        st.markdown("#### 2. Centralized Donor Registry & Mobilization Tracker (Synthetic Demo)")
        st.caption("Tracks synthetic demonstration donor eligibility based on standard 90-day cooldown interval between whole blood donations.")
        donors_df = st.session_state["donor_registry"]
        st.dataframe(donors_df, use_container_width=True, hide_index=True)

        eligible_count = len(donors_df[donors_df["Eligibility Status"] == "Eligible"])
        st.info(f"💡 **{eligible_count} out of {len(donors_df)} registered donors** are currently eligible for immediate blood drive mobilization.")

        with st.expander("➕ Register New Donor to Centralized Registry", expanded=False):
            col_d1, col_d2, col_d3, col_d4 = st.columns(4)
            with col_d1:
                new_donor_name = st.text_input("Donor Full Name", "Ramesh Kumar", key="d_name_inp")
            with col_d2:
                new_donor_bg = st.selectbox("Donor Blood Group", available_groups, key="d_bg_inp")
            with col_d3:
                new_donor_days = st.number_input("Days Since Last Donation", min_value=0, max_value=365, value=100, key="d_days_inp")
            with col_d4:
                st.write("")
                st.write("")
                reg_donor_btn = st.button("➕ Register Donor", type="primary", use_container_width=True, key="btn_reg_donor")

            if reg_donor_btn:
                updated_donors, donor_id = add_donor_to_registry(
                    donors_df,
                    name=new_donor_name,
                    blood_group=new_donor_bg,
                    days_since_last_donation=new_donor_days,
                )
                st.session_state["donor_registry"] = updated_donors
                st.session_state["data_modified"] = True
                st.session_state["last_change_event"] = f"Registered donor {donor_id} ({new_donor_name}, {new_donor_bg})"
                st.success(f"✅ Donor {new_donor_name} registered successfully under {donor_id}! Eligibility updated.")
                st.rerun()

    # ==========================================
    # TAB 8: MULTI-GROUP BENCHMARK & MODEL COMPARISON
    # ==========================================
    with tab_benchmark:
        st.subheader("📑 Multi-Group Comparative Benchmark & Model Evaluation (Review 0 Slide 8 & 12)")
        st.markdown(
            "Rigorous benchmark comparing all candidate models (Weighted Ensemble, XGBoost / Fallback, Gradient Boosting, "
            "Random Forest, Ridge Regression, Linear Regression, and 7-day Seasonal Naive baseline) across all 8 blood groups "
            "on chronological Train / Validation / Held-Out Test splits."
        )

        all_group_summary = get_cached_all_group_benchmark(demand_df)
        if all_group_summary.empty:
            st.info("Insufficient daily records (< 30 rows per group) to compute multi-group ML holdout benchmark.")
        else:
            st.dataframe(all_group_summary, use_container_width=True, hide_index=True)

        st.markdown("---")
        st.markdown(f"#### 🧪 Training vs Held-Out Test Scorecard for Active Blood Group ({selected_blood_group})")
        st.dataframe(metrics_df, use_container_width=True, hide_index=True)
        st.caption(
            "**Train MAE/RMSE/R²:** In-sample fit on chronological training split • "
            "**MAE / RMSE / MAPE / R² Score:** Evaluated strictly on unseen chronological held-out test split."
        )


if __name__ == "__main__":
    run_dashboard()
