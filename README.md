# 🩸 BloodGrid AI — Intelligent Blood Bank & Emergency Coordination

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://venkateshmr29-coder-blood-bank-ai-app-98ipak.streamlit.app)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end Machine Learning, Mathematical Optimization, and Discrete-Event Simulation platform for blood bank demand intelligence and emergency coordination, developed for the Department of Computer Science & Engineering (Data Science), **Vemana Institute of Technology** (Academic Year 2026–27).

**PREDICT → OPTIMIZE → SIMULATE**

**Project Team:**
- **Venkatesh M.R** (`1VI24CD045`)
- **Tejas S** (`1VI24CD043`)
- **Karthik S** (`1VI24CD018`)

> **Academic Notice:** Designed for academic demonstration and research simulation. Not intended for clinical patient-care decisions. All recommendations require qualified blood-bank personnel approval.

---

## 🌐 Live Cloud Deployment

The application is deployed on Streamlit Community Cloud:
👉 **[https://venkateshmr29-coder-blood-bank-ai-app-98ipak.streamlit.app](https://venkateshmr29-coder-blood-bank-ai-app-98ipak.streamlit.app)**

---

## 📌 System Workflow: PREDICT → OPTIMIZE → SIMULATE

1. **PREDICT (AI Demand Intelligence & Forecasting):**
   - Validates and ingests multi-facility Hugging Face demand datasets (`electricsheepafrica/blood-bank-supply-management`), synthetic benchmark series, or custom uploaded CSVs (`date`, `blood_group`, `demand_units`).
   - Uses strict leak-free lag/calendar feature engineering and chronological **Train / Validation / Held-Out Test** splitting (65% / 15% / 20%).
   - Benchmarks **XGBoost** (with transparent `GradientBoostingRegressor` fallback if OpenMP is unavailable locally), **Gradient Boosting**, **Random Forest**, **Ridge Regression**, **Linear Regression**, **Weighted Ensemble (AI Stacking)** (weights learned strictly on the validation split), and a **7-Day Seasonal Naive** baseline.
   - Generates centralized 1–30 day forecasts (supporting 7-, 14-, and 30-day horizons) across all 8 blood groups (`A+`, `A-`, `B+`, `B-`, `AB+`, `AB-`, `O+`, `O-`), confidence intervals, rolling Z-score demand anomalies, and 4-tier shortage risk classifications (**Low Risk**, **Medium Risk**, **High Risk**, **Critical Risk**).
2. **OPTIMIZE (Safety Stock, ROP & Google OR-Tools Redistribution):**
   - Computes probabilistic Safety Stock ($SS = Z \cdot \sigma_D \cdot \sqrt{L}$) and Reorder Point ($ROP = \bar{D} \cdot L + SS$).
   - Uses **Google OR-Tools (CBC MILP)** to compute constraint-respecting inter-hospital transfers across components (`PRBC`, `Whole Blood`, `Platelets`, `FFP`), accounting for ABO/Rh compatibility, minimum safety reserves, remaining batch shelf life & expiry dates, road distance, transit time, and vehicle capacities—with administrator Approve/Reject controls, inventory synchronization, and SQLite audit logging.
3. **SIMULATE (SimPy Blood Network Digital Twin & MCI Triage):**
   - Runs a discrete-event **SimPy** digital twin comparing **Baseline**, **Forecast-Based**, and **Optimized Redistribution** across 6 configurable emergency scenarios (Accident/Trauma Surge, Multi-Hospital Simultaneous Shortage, Transportation Disruption, Reduced Blood Availability, Uneven Inventory Distribution, and Multi-Group Broad Surge).
   - Tracks demand generated, available stock, fulfilled/unfulfilled units, shortage duration, biological expiry losses, and executed OR-Tools transfers.

---

## 🏗️ System Architecture

```text
blood_bank_ai_mini_project/
├── app.py                              # Main Streamlit entry point
├── requirements.txt                    # Python dependencies
├── packages.txt                        # System runtime dependencies (libgomp1 for XGBoost)
├── blood_bank_ai/
│   ├── __init__.py
│   ├── pipeline.py                     # Centralized cross-module data, forecast & risk pipeline
│   ├── dashboard.py                    # 15-Tab interactive Streamlit UI
│   ├── advanced_views.py               # Views for Demand Intelligence, OR-Tools Redistribution, SimPy Digital Twin
│   ├── data.py                         # CSV/HF ingestion, validation reports, live editing helpers
│   ├── forecasting.py                  # Leak-free features, Train/Val/Test split, ML & Weighted Ensemble
│   ├── demand_intelligence.py          # 7/14/30-day shortage prediction & 4-tier risk explanation
│   ├── redistribution.py               # Google OR-Tools MILP optimizer & constraint-checked transfer execution
│   ├── digital_twin.py                 # SimPy discrete-event 3-strategy emergency simulation
│   ├── inventory.py                    # Safety Stock (SS), Reorder Point (ROP), and assumptions
│   ├── compatibility.py                # 8x8 ABO/Rh D & plasma compatibility + emergency fallback
│   ├── network.py                      # Regional 3-tier HF facility comparison & transfer helpers
│   ├── disaster.py                     # Mass-Casualty Incident (MCI) triage simulator
│   ├── spoilage.py                     # Component shelf-life cohorts & FEFO dispatch planner
│   ├── copilot.py                      # Offline clinical operational decision assistant
│   ├── report.py                       # Consolidated Markdown clinical audit report generator
│   └── db.py                           # SQLite persistence for transfer decisions, runs & audit logs
├── data/                               # HF facility datasets + synthetic benchmark CSVs
├── tests/                              # Unit, integration, edge-case & Streamlit AppTest suite
└── .streamlit/config.toml              # Streamlit server configuration
```

---

## 📊 15 Dashboard Modules

1. **⚡ Live Data Studio & Instant AI Output:** 1-click multi-group intake, single-record insert, CSV batch paste, interactive spreadsheet editor, stock adjuster, and what-if sandbox synchronized in real time.
2. **🩺 Executive Dashboard & Audit Report:** Unified stock, forecast demand, projected net balance (`Available Stock - Forecast Demand`), facility preparedness score (0–100), and downloadable Markdown audit report.
3. **🧠 AI Demand Intelligence:** 7-, 14-, and 30-day forecasts across all 8 blood groups, shortage warning cards, confidence intervals, feature drivers, demand anomalies, and chronological validation benchmarks.
4. **🚚 Smart Inventory Redistribution:** Google OR-Tools MILP inter-hospital transfer optimizer with ABO/Rh compatibility, batch expiry & shelf-life filtering, reserve protection, Approve/Reject workflow, and SQLite audit log.
5. **🧬 Blood Network Digital Twin:** SimPy discrete-event emergency scenario simulator comparing Baseline vs Forecast-Based vs Optimized Redistribution with configurable surge, stock, disruption, duration, and target blood groups.
6. **🤖 AI Clinical Decision Copilot:** Offline clinical operational assistant for stockout triage, O− conservation protocols, donor mobilization SMS templates, and shift briefings.
7. **🔮 AI Demand Forecasting & Anomalies:** Historical moving averages, chronological held-out test backtesting, forward forecasts with confidence intervals, XAI feature importances, and Z-score anomaly detection.
8. **🌐 Inter-Hospital Network Rebalancing:** Cross-facility comparison across National Blood Centre, District Hospital, and Rural Hospital tiers.
9. **🚨 Disaster Surge & MCI Simulator:** Mass-casualty stress testing with universal donor depletion tracking and emergency checklists.
10. **⏳ FEFO & Component Spoilage Planner:** Batch age cohort breakdown, 3-day outdating risk matrix, and FEFO dispatch simulator.
11. **📊 Exploratory Data Analysis (EDA):** Blood-group demand distributions, day-of-week seasonality, and longitudinal monthly trends.
12. **📦 Safety Stock & ROP Planner:** Probabilistic $SS$ and $ROP$ calculations with documented formulas, assumptions, and non-clinical planning notice.
13. **🩸 Emergency Allocation Matrix:** $8 \times 8$ ABO/Rh D compatibility matrix and emergency cross-match simulator.
14. **🏥 Hospital Requests & Donor Operations:** Clinical request tracking with inventory deduction and synthetic demonstration donor registry (90-day cooldown).
15. **📑 Multi-Group Benchmark:** Train vs Held-Out Test comparative scorecard across all 8 blood groups and candidate models.

---

## 📈 Sample Evaluation Results (Hugging Face District Hospital — `A+`)

Evaluated strictly on chronological **Train (940 rows: 2021-01-15 → 2023-08-12) / Validation (217 rows: 2023-08-13 → 2024-03-16) / Held-Out Test (290 rows: 2024-03-17 → 2024-12-31)** splits:

| Model | Train MAE | Train $R^2$ | Test MAE | Test RMSE | Test MAPE (%) | Test $R^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **7-day seasonal naive** | 10.838 | 0.614 | 11.559 | 14.935 | 13.70% | 0.191 |
| **Linear Regression** | 8.034 | 0.803 | 9.039 | 11.335 | 10.53% | 0.534 |
| **Ridge Regression** | 8.034 | 0.803 | 9.039 | 11.335 | 10.53% | 0.534 |
| **Random Forest** | 3.981 | 0.945 | 9.489 | 11.949 | 10.86% | 0.482 |
| **Gradient Boosting** | 7.477 | 0.830 | 9.112 | 11.477 | 10.47% | 0.522 |
| **XGBoost (or GB Fallback)** | 6.803 | 0.862 | 8.874 | 11.313 | 10.20% | 0.536 |
| **Weighted Ensemble (AI Stacking)** | 6.387 | 0.874 | 8.886 | **11.257** | 10.23% | **0.541** |

*(Note: When running on macOS without an OpenMP runtime (`libomp.dylib`), XGBoost transparently falls back to `GradientBoostingRegressor` and reports `XGBoost (GB Fallback)`; on Linux/Streamlit Cloud with `libgomp1`, native `xgboost.XGBRegressor` executes.)*

---

## 🚀 Quickstart & Testing

### 1. Set Up Virtual Environment
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Run the Full Test Suite
```bash
python -m unittest discover -s tests -v
```

### 3. Launch the Streamlit Application Locally
```bash
streamlit run app.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 📄 License
This project is open-source and available under the [MIT License](LICENSE).
