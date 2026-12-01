"""
=============================================================================
SeasonWise Retail Demand & Inventory Assistant
Enterprise AI-Powered Retail Demand Forecasting & Inventory Management System
=============================================================================
Features Included:
  1. Secure Authentication & Role-Based Access (admin, manager, user)
  2. Machine Learning Models: Seasonal Naive, Moving Average, Linear Regression, Random Forest, SARIMA
  3. Deep Learning Models: LSTM, GRU, CNN-LSTM (PyTorch)
  4. Model Evaluation & Benchmark: MAE, RMSE, MAPE, R2, Actual vs Predicted, Loss Curves, Auto Best Model Selection
  5. Advanced Multi-Horizon Forecasting: 1, 3, 6, 12 Months
  6. Smart Inventory Management: Safety Stock, Reorder Point, EOQ, Purchase Qty, Shortage/Overstock Detection
  7. AI Recommendations: FSN Velocity (Fast/Slow Moving), Seasonal Strategies
  8. Executive Dashboard: Modern Responsive UI, Plotly Charts, KPI Cards
  9. Product & Supplier Management: Add, Edit, Delete Products, Categories, Suppliers (SQLite)
  10. Data Management: Validated CSV/Excel Upload, Outlier & Missing Value Handling, Report Downloads
  11. Notification Center: Low-stock and Reorder Trigger Alerts
  12. SQLite Backend: PBKDF2-HMAC-SHA256 Hashing, Parameterized Queries, Transaction Logs
=============================================================================
"""

import os
import sys
import html
import pickle
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from backend import db_manager as dbm
from backend import inventory_engine as ie

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB limit for CSV/Excel uploads
FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def sanitize_df_for_export_and_display(df: pd.DataFrame) -> pd.DataFrame:
    """Prevents CSV/spreadsheet formula injection on string columns."""
    out = df.copy()
    for col in out.select_dtypes(include=["object", "string"]).columns:
        out[col] = out[col].apply(
            lambda v: f"'{v}" if isinstance(v, str) and v.startswith(FORMULA_PREFIXES) else v
        )
    return out


# ---------------------------------------------------------------------------
# Streamlit Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="SeasonWise Retail AI Assistant",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------------------------
# Professional CSS Theme (Preserved)
# ---------------------------------------------------------------------------
ENTERPRISE_THEME_CSS = """
<style>
    .stApp {
        background-color: #f8fafc;
        color: #0f172a;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }
    label, .stTextInput label, .stSelectbox label, .stNumberInput label, .stSlider label {
        color: #0f172a !important;
        font-weight: 600 !important;
    }
    .block-container {
        padding-top: 1.0rem;
        padding-bottom: 1.5rem;
        padding-left: 2.0rem;
        padding-right: 2.0rem;
        max-width: 100% !important;
    }
    .app-header {
        background: linear-gradient(135deg, #1e3a8a 0%, #2563eb 50%, #059669 100%);
        color: #ffffff;
        border-radius: 12px;
        padding: 16px 24px;
        margin-bottom: 14px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        box-shadow: 0 4px 14px rgba(30, 58, 138, 0.15);
    }
    .app-header h1 {
        font-size: 22px;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.01em;
        color: #ffffff;
    }
    .app-header p {
        font-size: 13px;
        color: #e0e7ff;
        margin: 2px 0 0 0;
    }
    .header-pill {
        background: rgba(255, 255, 255, 0.18);
        border: 1px solid rgba(255, 255, 255, 0.35);
        color: #ffffff;
        padding: 6px 14px;
        border-radius: 20px;
        font-size: 12px;
        font-weight: 600;
    }
    .metric-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 14px 18px;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
        transition: transform 0.15s ease;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 10px rgba(0, 0, 0, 0.07);
    }
    .metric-label {
        font-size: 11px;
        font-weight: 700;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .metric-value {
        font-size: 24px;
        font-weight: 800;
        color: #0f172a;
        margin: 4px 0 2px 0;
    }
    .metric-sub {
        font-size: 11px;
        color: #64748b;
    }
    .status-badge {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 14px;
        font-size: 12px;
        font-weight: 700;
    }
    .badge-shortage { background-color: #fee2e2; color: #b91c1c; }
    .badge-optimal { background-color: #dcfce7; color: #15803d; }
    .badge-excess { background-color: #fef3c7; color: #b45309; }
    .badge-fast { background-color: #dbeafe; color: #1d4ed8; }
    .badge-slow { background-color: #f1f5f9; color: #475569; }
</style>
"""
st.markdown(ENTERPRISE_THEME_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Database Initialization (runs once per server process)
# ---------------------------------------------------------------------------
@st.cache_resource
def ensure_database_initialized():
    dbm.init_database()
    return True


ensure_database_initialized()

# ---------------------------------------------------------------------------
# Session State & Authentication Gate
# ---------------------------------------------------------------------------
if "user_authenticated" not in st.session_state:
    st.session_state.user_authenticated = False
    st.session_state.username = None
    st.session_state.role = None
    st.session_state.full_name = None


def render_auth_gate():
    """Renders First-Time Admin Setup or Login/Register gate before dashboard access."""
    st.markdown("""
    <div class="app-header">
        <div>
            <h1>🛍️ SeasonWise Retail AI Assistant</h1>
            <p>Secure Authentication &amp; Role-Based Access Portal</p>
        </div>
        <div style="text-align: right;">
            <span class="header-pill">🔒 Protected Session</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    col_spacer1, col_center, col_spacer2 = st.columns([1, 1.4, 1])
    with col_center:
        if not dbm.has_admin_user():
            st.info("Welcome! No administrator account exists yet. Complete first-time setup to secure your workspace.")
            with st.form("first_admin_setup"):
                st.subheader("First-Time Administrator Setup")
                a_user = st.text_input("Admin Username", placeholder="e.g., admin_lead")
                a_full = st.text_input("Full Name", placeholder="System Administrator")
                a_email = st.text_input("Email Address", placeholder="admin@company.com")
                a_pass = st.text_input("Password (min 8 chars, letters + numbers)", type="password")
                a_pass2 = st.text_input("Confirm Password", type="password")
                if st.form_submit_button("Create Administrator Account", use_container_width=True):
                    if a_pass != a_pass2:
                        st.error("Passwords do not match.")
                    else:
                        ok, msg = dbm.create_initial_admin(a_user, a_pass, a_full, a_email)
                        if ok:
                            st.success("Administrator account created! Please sign in below.")
                            st.rerun()
                        else:
                            st.error(msg)
            return

        auth_tab_login, auth_tab_register = st.tabs(["🔑 Sign In", "📝 Register Analyst Account"])
        with auth_tab_login:
            with st.form("login_form"):
                u_input = st.text_input("Username or Email")
                p_input = st.text_input("Password", type="password")
                if st.form_submit_button("Sign In", type="primary", use_container_width=True):
                    user_info = dbm.authenticate_user(u_input, p_input)
                    if user_info:
                        st.session_state.user_authenticated = True
                        st.session_state.username = user_info["username"]
                        st.session_state.role = user_info["role"]
                        st.session_state.full_name = user_info["full_name"]
                        st.rerun()
                    else:
                        st.error("Invalid username/email or password.")

        with auth_tab_register:
            st.caption("New self-registered accounts are created with standard `user` (Analyst) permissions.")
            with st.form("register_form"):
                r_user = st.text_input("Username (3-32 chars)")
                r_full = st.text_input("Full Name")
                r_email = st.text_input("Email Address")
                r_pass = st.text_input("Password (min 8 chars, letters + numbers)", type="password")
                r_pass2 = st.text_input("Confirm Password", type="password")
                if st.form_submit_button("Create Account", use_container_width=True):
                    if r_pass != r_pass2:
                        st.error("Passwords do not match.")
                    else:
                        ok, msg = dbm.register_user(r_user, r_pass, r_full, r_email, role="user")
                        if ok:
                            st.success("Account created! Switch to Sign In to log in.")
                        else:
                            st.error(msg)


if not st.session_state.user_authenticated:
    render_auth_gate()
    st.stop()


# ---------------------------------------------------------------------------
# Model & Data Caching (Loaded only after authentication)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_all_models_and_forecasts():
    pkl_path = os.path.join(CURRENT_DIR, "models", "models_and_forecasts.pkl")
    if not os.path.exists(pkl_path):
        from backend import models_engine
        models_engine.train_and_save_all()
    with open(pkl_path, "rb") as f:
        return pickle.load(f)


is_custom_dataset = bool(st.session_state.get("custom_models_cache"))
models_cache = st.session_state.get("custom_models_cache") or load_all_models_and_forecasts()


def build_custom_products_and_sales(cache_dict: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Builds synthetic product and sales DataFrames from an uploaded dataset's cache."""
    prod_rows = []
    sales_rows = []
    for idx, (cat, cdata) in enumerate(cache_dict.items(), start=1):
        h_df = cdata["historical_df"]
        curr_stk = int(round(float(h_df["Current_Stock"].iloc[-1]))) if "Current_Stock" in h_df.columns and len(h_df) > 0 else 150
        prod_rows.append({
            "id": idx,
            "sku": f"UPL-{idx:03d}",
            "product_name": f"{cat} Line",
            "category_name": cat,
            "unit_price": cdata["unit_price"],
            "unit_cost": cdata["unit_cost"],
            "current_stock": curr_stk,
            "min_stock": 50,
        })
        if len(h_df) > 0:
            tmp = pd.DataFrame({
                "category_name": cat,
                "year": pd.to_datetime(h_df["Date"]).dt.year,
                "units_sold": h_df["Units_Sold"].values,
            })
            sales_rows.append(tmp)
    prods_df = pd.DataFrame(prod_rows)
    sales_df = pd.concat(sales_rows, ignore_index=True) if sales_rows else pd.DataFrame()
    return prods_df, sales_df

# ---------------------------------------------------------------------------
# Enterprise Header
# ---------------------------------------------------------------------------
unread_alerts = dbm.get_notifications(unread_only=True)
safe_full_name = html.escape(str(st.session_state.full_name or st.session_state.username))
safe_role = html.escape(str(st.session_state.role).upper())

st.markdown(f"""
<div class="app-header">
    <div>
        <h1>🛍️ SeasonWise Retail AI Assistant</h1>
        <p>Enterprise Demand Forecasting, PyTorch Deep Learning &amp; Inventory Optimization Platform</p>
    </div>
    <div style="text-align: right;">
        <span class="header-pill">👤 {safe_full_name} ({safe_role})</span>
        <span class="header-pill" style="margin-left: 8px;">🔔 {len(unread_alerts)} Alerts</span>
    </div>
</div>
""", unsafe_allow_html=True)

# Sidebar Controls
with st.sidebar:
    st.markdown(f"### Logged in as **{st.session_state.username}**")
    st.caption(f"Role: **{st.session_state.role.title()}**")

    if st.button("🚪 Sign Out", use_container_width=True):
        st.session_state.user_authenticated = False
        st.session_state.username = None
        st.session_state.role = None
        st.session_state.full_name = None
        st.rerun()

    with st.expander("🔐 Change Password", expanded=False):
        with st.form("change_pw_form"):
            cur_pw = st.text_input("Current Password", type="password")
            new_pw = st.text_input("New Password", type="password")
            new_pw2 = st.text_input("Confirm New Password", type="password")
            if st.form_submit_button("Update Password", use_container_width=True):
                if new_pw != new_pw2:
                    st.error("New passwords do not match.")
                else:
                    ok, msg = dbm.change_password(st.session_state.username, cur_pw, new_pw)
                    if ok:
                        st.success(msg)
                    else:
                        st.error(msg)

    st.markdown("---")
    if "custom_models_cache" in st.session_state and st.session_state["custom_models_cache"]:
        st.info("📊 Using **Uploaded Custom Dataset**")
        if st.button("↩️ Reset to Default Dataset", use_container_width=True):
            del st.session_state["custom_models_cache"]
            st.rerun()
        st.markdown("---")
    st.markdown("### Global Category Focus")
    categories_list = list(models_cache.keys())
    selected_category = st.selectbox(
        "Select Category",
        options=categories_list,
        index=0,
        help="Filters forecasting, inventory metrics, and model benchmarks."
    )

    cat_data = models_cache[selected_category]
    st.markdown("---")
    st.markdown("### Safety Stock Configuration")
    service_level = st.selectbox(
        "Target Service Level",
        options=[0.90, 0.95, 0.99],
        index=1,
        format_func=lambda x: f"{int(x*100)}% Service Level (Z={1.65 if x==0.95 else (1.28 if x==0.90 else 2.33)})"
    )
    lead_time_months = st.slider("Supplier Lead Time (Months)", min_value=0.5, max_value=3.0, value=1.0, step=0.5)

    if st.session_state.role in ["admin", "manager"]:
        st.markdown("---")
        if st.button("🔄 Trigger Alert Scan", use_container_width=True):
            new_alerts = ie.scan_and_generate_alerts()
            st.success(f"Scan complete. {len(new_alerts)} new alert(s) created.")
            st.rerun()

# Main Application Tabs
tab_forecast, tab_inventory, tab_recommend, tab_models, tab_products, tab_data, tab_alerts, tab_admin = st.tabs([
    "📈 Executive Forecast Hub",
    "📦 Smart Inventory & EOQ",
    "🤖 AI Recommendations",
    "🧠 ML & DL Model Studio",
    "🛍️ Product & Supplier CRUD",
    "📁 Data Management",
    "🔔 Notification Center",
    "⚙️ Admin Console"
])

# ---------------------------------------------------------------------------
# TAB 1: EXECUTIVE FORECAST HUB
# ---------------------------------------------------------------------------
with tab_forecast:
    st.markdown(f"### Seasonal Demand Projections — **{selected_category}**")

    h_col1, h_col2, h_col3 = st.columns([1, 1, 2])
    with h_col1:
        max_h = max(1, len(cat_data["future_forecast_df"]))
        forecast_horizon = st.slider(
            "Forecast Horizon (Months)",
            min_value=1,
            max_value=max_h,
            value=min(12, max_h),
            step=1,
        )
    with h_col2:
        season_filter = st.selectbox("Highlight Season", options=["All Seasons", "Summer", "Monsoon", "Festive", "Winter"])
    with h_col3:
        st.info(f"🏆 Best-Performing Model for {selected_category}: **{cat_data['best_model']}** (RMSE: {cat_data['metrics'][cat_data['best_model']]['RMSE']} units)")

    fut_df = cat_data["future_forecast_df"].head(forecast_horizon).copy()

    k1, k2, k3, k4 = st.columns(4)
    tot_forecast = fut_df["Predicted_Demand"].sum()
    avg_monthly = fut_df["Predicted_Demand"].mean()
    peak_month = fut_df.loc[fut_df["Predicted_Demand"].idxmax()]
    trough_month = fut_df.loc[fut_df["Predicted_Demand"].idxmin()]

    with k1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Total Projected Demand</div>
            <div class="metric-value">{int(tot_forecast):,} units</div>
            <div class="metric-sub">Across {forecast_horizon} month(s)</div>
        </div>
        """, unsafe_allow_html=True)
    with k2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Monthly Average Demand</div>
            <div class="metric-value">{int(avg_monthly):,} units/mo</div>
            <div class="metric-sub">Category baseline</div>
        </div>
        """, unsafe_allow_html=True)
    with k3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Peak Demand Window</div>
            <div class="metric-value" style="color: #059669;">{peak_month['Month_Name']}</div>
            <div class="metric-sub">{int(peak_month['Predicted_Demand'])} units ({peak_month['Season']})</div>
        </div>
        """, unsafe_allow_html=True)
    with k4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Lowest Demand Window</div>
            <div class="metric-value" style="color: #d97706;">{trough_month['Month_Name']}</div>
            <div class="metric-sub">{int(trough_month['Predicted_Demand'])} units ({trough_month['Season']})</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    hist_df = cat_data["historical_df"]

    fig_fc = go.Figure()
    fig_fc.add_trace(go.Scatter(
        x=hist_df["Date"],
        y=hist_df["Units_Sold"],
        mode="lines+markers",
        name="Historical Actual Demand",
        line=dict(color="#64748b", width=2),
        marker=dict(size=4)
    ))
    fig_fc.add_trace(go.Scatter(
        x=fut_df["Date"].tolist() + fut_df["Date"].tolist()[::-1],
        y=fut_df["Upper_Bound"].tolist() + fut_df["Lower_Bound"].tolist()[::-1],
        fill="toself",
        fillcolor="rgba(37, 99, 235, 0.15)",
        line=dict(color="rgba(255,255,255,0)"),
        hoverinfo="skip",
        showlegend=True,
        name="95% Confidence Interval"
    ))
    fig_fc.add_trace(go.Scatter(
        x=fut_df["Date"],
        y=fut_df["Predicted_Demand"],
        mode="lines+markers",
        name=f"Predicted (SARIMA Multi-Horizon)",
        line=dict(color="#2563eb", width=3, dash="solid"),
        marker=dict(size=8, color="#1e3a8a")
    ))
    fig_fc.add_trace(go.Scatter(
        x=fut_df["Date"],
        y=fut_df["Recommended_Stock"],
        mode="lines+markers",
        name="Recommended Target Stock (w/ Buffer)",
        line=dict(color="#059669", width=2, dash="dash"),
        marker=dict(size=6, symbol="diamond")
    ))

    fig_fc.update_layout(
        title=f"Historical Demand & {forecast_horizon}-Month Forecast Horizon ({selected_category})",
        xaxis_title="Timeline (Monthly)",
        yaxis_title="Units Demand",
        height=420,
        hovermode="x unified",
        margin=dict(l=20, r=20, t=40, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(fig_fc, use_container_width=True)

    with st.expander("📋 View Detailed Forecast Schedule & Bounds", expanded=False):
        table_view = fut_df[["Date", "Month_Name", "Season", "Predicted_Demand", "Lower_Bound", "Upper_Bound", "Recommended_Stock", "Benchmark_Current_Stock"]].copy()
        if season_filter != "All Seasons":
            table_view = table_view[table_view["Season"] == season_filter]
        st.dataframe(table_view, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# TAB 2: SMART INVENTORY & EOQ MANAGEMENT
# ---------------------------------------------------------------------------
with tab_inventory:
    st.markdown(f"### Inventory Optimization & Scientific Stock Levels — **{selected_category}**")

    all_prods = dbm.get_products_dataframe()
    if is_custom_dataset:
        custom_prods_df, custom_sales_df = build_custom_products_and_sales(models_cache)
        cat_prods = all_prods[all_prods["category_name"] == selected_category]
        if len(cat_prods) == 0:
            cat_prods = custom_prods_df[custom_prods_df["category_name"] == selected_category]
    else:
        cat_prods = all_prods[all_prods["category_name"] == selected_category]

    first_month_demand = float(fut_df.iloc[0]["Predicted_Demand"])
    hist_std = float(hist_df["Units_Sold"].std())

    inv_calc = ie.calculate_inventory_metrics(
        forecast_demand=first_month_demand,
        historical_demand_std=hist_std,
        unit_price=cat_data["unit_price"],
        unit_cost=cat_data["unit_cost"],
        annual_holding_cost_per_unit=cat_data["holding_cost_per_unit"],
        lead_time_months=lead_time_months,
        service_level=service_level
    )

    ic1, ic2, ic3, ic4 = st.columns(4)
    with ic1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Safety Stock (SS)</div>
            <div class="metric-value" style="color: #2563eb;">{inv_calc['safety_stock']} units</div>
            <div class="metric-sub">Z={inv_calc['z_score']} &middot; &sigma;_d={int(hist_std)} &middot; L={lead_time_months}mo</div>
        </div>
        """, unsafe_allow_html=True)
    with ic2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Reorder Point (ROP)</div>
            <div class="metric-value" style="color: #d97706;">{inv_calc['reorder_point']} units</div>
            <div class="metric-sub">Trigger order when stock &le; ROP</div>
        </div>
        """, unsafe_allow_html=True)
    with ic3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Economic Order Qty (EOQ)</div>
            <div class="metric-value" style="color: #059669;">{inv_calc['economic_order_qty']} units</div>
            <div class="metric-sub">Minimizes ordering + holding costs</div>
        </div>
        """, unsafe_allow_html=True)
    with ic4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Target Max Stock Level</div>
            <div class="metric-value" style="color: #7c3aed;">{inv_calc['target_stock_level']} units</div>
            <div class="metric-sub">ROP + 0.5&times;EOQ ceiling</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("#### SKU-Level Live Inventory Status & Ordering Simulator")

    if len(cat_prods) > 0:
        prod_names = cat_prods["product_name"].tolist()
        sel_prod = st.selectbox("Select SKU to Simulate", options=prod_names)
        prod_row = cat_prods[cat_prods["product_name"] == sel_prod].iloc[0]

        sim_col1, sim_col2, sim_col3 = st.columns(3)
        with sim_col1:
            curr_stock_sim = st.number_input("Current Physical Stock", min_value=0, max_value=5000, value=int(prod_row["current_stock"]), step=10)
        with sim_col2:
            st.metric("SKU Minimum Threshold (ROP)", f"{int(prod_row['min_stock'])} units")
        with sim_col3:
            st.metric("Unit Cost / Price", f"${prod_row['unit_cost']} / ${prod_row['unit_price']}")

        target_stock = inv_calc["target_stock_level"]
        shortage = target_stock - curr_stock_sim

        if curr_stock_sim < inv_calc["reorder_point"]:
            status_text = "CRITICAL SHORTAGE"
            badge_class = "badge-shortage"
            rec_action = f"Immediate purchase order required! Buy **{shortage} units** (or {inv_calc['economic_order_qty']} EOQ units) to avoid stockout."
        elif curr_stock_sim > target_stock * 1.25:
            status_text = "OVERSTOCK / EXCESS"
            badge_class = "badge-excess"
            rec_action = "Inventory surplus detected. Freeze replenishment orders. Consider promotional clearance."
        else:
            status_text = "OPTIMAL STOCK LEVEL"
            badge_class = "badge-optimal"
            rec_action = "Current inventory is balanced to cover seasonal demand and safety buffer."

        st.markdown(f"""
        <div class="metric-card" style="margin-top: 10px;">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <span class="status-badge {badge_class}" style="font-size: 14px;">{status_text}</span>
                <span style="font-size: 13px; color: #64748b;">Formula: Target Stock ({target_stock}) - Current ({curr_stock_sim}) = {shortage} units delta</span>
            </div>
            <p style="margin: 10px 0 0 0; font-size: 14px; color: #1e293b;">{rec_action}</p>
        </div>
        """, unsafe_allow_html=True)

        fig_inv = go.Figure(data=[
            go.Bar(
                name="Stock Quantities",
                x=["Current Stock", "Reorder Point (ROP)", "Recommended Target Stock", "EOQ Batch"],
                y=[curr_stock_sim, inv_calc["reorder_point"], target_stock, inv_calc["economic_order_qty"]],
                marker_color=["#ef4444" if curr_stock_sim < inv_calc["reorder_point"] else "#3b82f6", "#d97706", "#10b981", "#8b5cf6"]
            )
        ])
        fig_inv.update_layout(
            title=f"Inventory Comparison: {sel_prod}",
            height=300,
            margin=dict(l=20, r=20, t=35, b=20)
        )
        st.plotly_chart(fig_inv, use_container_width=True)
    else:
        st.warning(f"No products found in category '{selected_category}'.")


# ---------------------------------------------------------------------------
# TAB 3: AI RECOMMENDATIONS & VELOCITY ANALYSIS
# ---------------------------------------------------------------------------
with tab_recommend:
    st.markdown("### AI Inventory Intelligence & Seasonal Purchasing Directives")

    if is_custom_dataset:
        velocity_df = ie.analyze_product_velocity(products_df=custom_prods_df, sales_demand_df=custom_sales_df)
    else:
        velocity_df = ie.analyze_product_velocity()

    v_col1, v_col2 = st.columns([1.5, 1])
    with v_col1:
        st.markdown("#### Product Velocity Matrix (Fast / Normal / Slow-Moving)")
        if not velocity_df.empty:
            st.dataframe(
                velocity_df[["product_name", "category_name", "current_stock", "annual_units_sold", "stock_cover_months", "velocity_classification"]],
                use_container_width=True,
                hide_index=True
            )
        else:
            st.info("No products available for velocity analysis.")
    with v_col2:
        st.markdown("#### FSN Velocity Distribution")
        if not velocity_df.empty:
            fig_pie = px.pie(
                velocity_df,
                names="velocity_classification",
                title="Portfolio Velocity Breakdown",
                color="velocity_classification",
                color_discrete_map={
                    "Fast-Moving (F)": "#2563eb",
                    "Normal-Moving (N)": "#10b981",
                    "Slow-Moving (S)": "#f59e0b"
                }
            )
            fig_pie.update_layout(height=280, margin=dict(l=10, r=10, t=35, b=10))
            st.plotly_chart(fig_pie, use_container_width=True)

    st.markdown("---")
    st.markdown("#### Category Seasonal Strategy & AI Sourcing Guidance")

    intel = cat_data.get("intelligence", {})
    hist_seasonal_means = hist_df.groupby("Season")["Units_Sold"].mean()
    peak_season_name = hist_seasonal_means.idxmax() if len(hist_seasonal_means) > 0 else "Summer"
    off_peak_season_name = hist_seasonal_means.idxmin() if len(hist_seasonal_means) > 0 else "Monsoon"

    peak_info = intel.get(peak_season_name, {
        "focus_action": f"Ramp up {selected_category} inventory",
        "products_to_increase": "Core fast-moving high-margin lines",
        "products_to_decrease": "Off-season categories",
        "reason": f"Historical demand peaks sharply during {peak_season_name}."
    })

    off_peak_info = intel.get(off_peak_season_name, {
        "focus_action": "Lean buffer & EOQ ordering",
        "products_to_increase": "Baseline everyday staples",
        "products_to_decrease": "Seasonal excess",
        "reason": f"Historical demand dips to baseline levels during {off_peak_season_name}."
    })

    rc1, rc2 = st.columns(2)
    with rc1:
        st.markdown(f"""
        <div class="metric-card" style="border-left: 4px solid #2563eb;">
            <h4 style="margin: 0 0 8px 0; color: #1e3a8a;">☀️ Peak Season Strategy: <b>{peak_season_name}</b></h4>
            <p style="font-size: 13px; color: #0f172a; margin-bottom: 6px;"><b>Focus:</b> {peak_info.get('focus_action', '')}</p>
            <p style="font-size: 13px; color: #334155; line-height: 1.5;">{peak_info.get('reason', '')}</p>
            <div style="background: #eff6ff; padding: 10px; border-radius: 6px; font-size: 12px; color: #1e40af; margin-top: 8px;">
                📈 <b>Priority Stocking:</b> {peak_info.get('products_to_increase', '')}<br>
                📉 <b>De-prioritize:</b> {peak_info.get('products_to_decrease', '')}
            </div>
        </div>
        """, unsafe_allow_html=True)
    with rc2:
        st.markdown(f"""
        <div class="metric-card" style="border-left: 4px solid #f59e0b;">
            <h4 style="margin: 0 0 8px 0; color: #b45309;">❄️ Off-Peak Inventory De-risking: <b>{off_peak_season_name}</b></h4>
            <p style="font-size: 13px; color: #0f172a; margin-bottom: 6px;"><b>Focus:</b> {off_peak_info.get('focus_action', '')}</p>
            <p style="font-size: 13px; color: #334155; line-height: 1.5;">{off_peak_info.get('reason', '')}</p>
            <div style="background: #fffbeb; padding: 10px; border-radius: 6px; font-size: 12px; color: #92400e; margin-top: 8px;">
                ⚠️ <b>Carrying Cost Risk:</b> Reduce warehouse safety margins to minimize holding expenses (${cat_data['holding_cost_per_unit']:.2f}/unit/yr).
            </div>
        </div>
        """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# TAB 4: ML & DL MODEL STUDIO
# ---------------------------------------------------------------------------
with tab_models:
    st.markdown(f"### Machine Learning & Deep Learning Model Studio — **{selected_category}**")
    _td = cat_data["test_dates"]
    st.caption(f"Rigorous Out-of-Sample Validation ({_td[0]} – {_td[-1]})")

    metrics_dict = cat_data["metrics"]
    metrics_rows = []
    for m_name, m_vals in metrics_dict.items():
        is_best = (m_name == cat_data["best_model"])
        metrics_rows.append({
            "Model Name": m_name + (" 🏆 (Selected Best)" if is_best else ""),
            "Model Family": "Deep Learning (PyTorch)" if m_name in ["LSTM", "GRU", "CNN-LSTM"] else ("Classical Time-Series" if m_name in ["Seasonal Naive", "Moving Average", "SARIMA"] else "Machine Learning"),
            "RMSE (Units)": m_vals["RMSE"],
            "MAE (Units)": m_vals["MAE"],
            "MAPE (%)": f"{m_vals['MAPE']}%",
            "R² Score": m_vals["R2"]
        })
    metrics_table = pd.DataFrame(metrics_rows).sort_values("RMSE (Units)")
    st.dataframe(metrics_table, use_container_width=True, hide_index=True)

    st.markdown("#### Test Period Demand Curves: Actual vs Predictions (2024)")
    test_dates = cat_data["test_dates"]
    actuals = cat_data["test_actuals"]
    preds = cat_data["predictions"]

    fig_models = go.Figure()
    fig_models.add_trace(go.Scatter(
        x=test_dates, y=actuals,
        mode="lines+markers",
        name="Actual Test Demand",
        line=dict(color="#0f172a", width=3),
        marker=dict(size=8, symbol="circle")
    ))

    color_palette = {
        "Seasonal Naive": "#94a3b8",
        "Moving Average": "#cbd5e1",
        "Linear Regression": "#2563eb",
        "Random Forest": "#059669",
        "SARIMA": "#7c3aed",
        "LSTM": "#ec4899",
        "GRU": "#f97316",
        "CNN-LSTM": "#06b6d4"
    }

    visible_models = st.multiselect(
        "Select Models to Display",
        options=list(preds.keys()),
        default=[cat_data["best_model"], "SARIMA", "CNN-LSTM", "LSTM"]
    )

    for m in visible_models:
        fig_models.add_trace(go.Scatter(
            x=test_dates, y=preds[m],
            mode="lines+markers",
            name=m,
            line=dict(color=color_palette.get(m, "#6b7280"), width=2, dash="dash" if m != cat_data["best_model"] else "solid"),
            marker=dict(size=6)
        ))

    fig_models.update_layout(
        title="2024 Out-of-Sample Demand Prediction Comparison",
        xaxis_title="Date",
        yaxis_title="Units Sold",
        height=380,
        margin=dict(l=20, r=20, t=40, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(fig_models, use_container_width=True)

    st.markdown("#### PyTorch Deep Learning Training Loss Curves (MSE over 70 Epochs)")
    dl_losses = cat_data["dl_loss_curves"]
    fig_loss = go.Figure()
    epochs = list(range(1, len(dl_losses["LSTM"]) + 1))

    for dl_m, loss_vals in dl_losses.items():
        fig_loss.add_trace(go.Scatter(
            x=epochs, y=loss_vals,
            mode="lines",
            name=f"{dl_m} Loss",
            line=dict(width=2)
        ))

    fig_loss.update_layout(
        title="Convergence Profile (Loss vs Epochs)",
        xaxis_title="Epoch",
        yaxis_title="Training MSE Loss (Normalized)",
        height=320,
        margin=dict(l=20, r=20, t=40, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(fig_loss, use_container_width=True)

    if st.session_state.role in ["admin", "manager"]:
        st.markdown("---")
        if st.button("🚀 Retrain All 8 Models Across All Categories", type="secondary"):
            with st.spinner("Retraining Machine Learning and Deep Learning architectures..."):
                from backend import models_engine
                models_engine.train_and_save_all()
                st.cache_resource.clear()
                st.success("All models successfully retrained and cached!")
                st.rerun()


# ---------------------------------------------------------------------------
# TAB 5: PRODUCT & SUPPLIER MANAGEMENT (CRUD)
# ---------------------------------------------------------------------------
with tab_products:
    st.markdown("### Product & Supplier Master Data Management")

    prod_tab1, prod_tab2 = st.tabs(["📦 Products Catalog", "🚚 Supplier Directory"])

    with prod_tab1:
        st.dataframe(all_prods, use_container_width=True, hide_index=True)

        if st.session_state.role in ["admin", "manager"]:
            st.markdown("---")
            crud_col1, crud_col2 = st.columns(2)
            with crud_col1:
                st.markdown("#### Add New Product")
                categories_data = dbm.get_categories()
                cat_names = [c["name"] for c in categories_data]
                with st.form("add_prod_form"):
                    new_sku = st.text_input("SKU Code (e.g., CLO-103)")
                    new_name = st.text_input("Product Name")
                    new_cat = st.selectbox("Category", options=cat_names)
                    new_curr = st.number_input("Initial Stock", min_value=0, value=100)
                    new_min = st.number_input("Min Reorder Level", min_value=0, value=50)
                    new_cost = st.number_input("Unit Cost ($)", min_value=0.0, value=25.0)
                    new_price = st.number_input("Unit Selling Price ($)", min_value=0.0, value=45.0)
                    if st.form_submit_button("Add Product to DB"):
                        if new_sku and new_name:
                            res, msg = dbm.add_product(
                                sku=new_sku,
                                name=new_name,
                                category_id=new_cat,
                                current_stock=new_curr,
                                min_stock=new_min,
                                unit_cost=new_cost,
                                unit_price=new_price
                            )
                            if res:
                                st.success(msg)
                                st.rerun()
                            else:
                                st.error(msg)
                        else:
                            st.warning("Please enter both SKU and product name.")

            with crud_col2:
                st.markdown("#### Update Stock or Delete Product")
                if len(all_prods) > 0:
                    sku_to_manage = st.selectbox("Select SKU to Edit/Delete", options=all_prods["sku"].tolist())
                    sel_row = all_prods[all_prods["sku"] == sku_to_manage].iloc[0]

                    updated_stock = st.number_input("Update Current Physical Stock", value=int(sel_row["current_stock"]), min_value=0)
                    if st.button("Update Stock Level"):
                        prod_id = int(sel_row["id"])
                        ok, msg = dbm.update_product_stock(prod_id, updated_stock)
                        if ok:
                            st.success(f"Stock for '{sku_to_manage}' updated to {updated_stock} units.")
                            st.rerun()
                        else:
                            st.error(msg)

                    if st.session_state.role == "admin":
                        st.markdown("<br>", unsafe_allow_html=True)
                        if st.button("🗑️ Delete Product (Admin Only)", type="primary"):
                            prod_id = int(sel_row["id"])
                            dbm.delete_product(prod_id)
                            st.warning(f"Product '{sku_to_manage}' removed.")
                            st.rerun()
        else:
            st.info("Product modifications require Manager or Admin permissions.")

    with prod_tab2:
        suppliers_df = dbm.get_suppliers()
        st.dataframe(suppliers_df, use_container_width=True, hide_index=True)

        if st.session_state.role in ["admin", "manager"]:
            st.markdown("#### Add New Sourcing Supplier")
            with st.form("add_supplier_form"):
                s_name = st.text_input("Supplier Company Name")
                s_contact = st.text_input("Contact Person")
                s_phone = st.text_input("Phone Number")
                s_email = st.text_input("Email Address")
                s_lead = st.number_input("Typical Lead Time (Days)", min_value=1, value=14)
                if st.form_submit_button("Register Supplier"):
                    ok, msg = dbm.add_supplier(s_name, s_contact, s_phone, s_email, s_lead)
                    if ok:
                        st.success(msg)
                        st.rerun()
                    else:
                        st.error(msg)


# ---------------------------------------------------------------------------
# TAB 6: DATA MANAGEMENT (CSV / EXCEL UPLOAD & EXPORT)
# ---------------------------------------------------------------------------
with tab_data:
    st.markdown("### Data Ingestion, Validation & Report Downloads")

    d_col1, d_col2 = st.columns(2)
    with d_col1:
        st.markdown("#### Upload Demand or Inventory Data (CSV / Excel)")
        st.caption("Max 10 MB. System verifies headers, checks for outliers via IQR, and sanitizes cells.")
        if st.session_state.role not in ["admin", "manager"]:
            st.info("Data upload requires Manager or Admin permissions.")
        else:
            uploaded_file = st.file_uploader("Upload CSV or Excel File", type=["csv", "xlsx"])
            if uploaded_file is not None:
                if uploaded_file.size > MAX_UPLOAD_BYTES:
                    st.error("File exceeds the 10 MB maximum upload limit.")
                else:
                    try:
                        if uploaded_file.name.lower().endswith(".csv"):
                            up_df = pd.read_csv(uploaded_file)
                        elif uploaded_file.name.lower().endswith(".xlsx"):
                            up_df = pd.read_excel(uploaded_file, engine="openpyxl")
                        else:
                            st.error("Unsupported file format.")
                            up_df = None

                        if up_df is not None:
                            if up_df.empty:
                                st.warning("Uploaded file contains no rows.")
                            else:
                                safe_preview = sanitize_df_for_export_and_display(up_df.head(5))
                                st.success(f"File validated! Records: {len(up_df)}, Columns: {len(up_df.columns)}")
                                st.dataframe(safe_preview, use_container_width=True)

                                missing_cnt = int(up_df.isnull().sum().sum())
                                st.write(f"- Missing values detected: **{missing_cnt}**")
                                if missing_cnt > 0:
                                    st.info("Imputing missing numeric values with column medians...")
                                    up_df = up_df.fillna(up_df.median(numeric_only=True))

                                if "Units_Sold" in up_df.columns:
                                    up_df["Units_Sold"] = pd.to_numeric(up_df["Units_Sold"], errors="coerce")
                                    valid_units = up_df["Units_Sold"].dropna()
                                    if len(valid_units) > 0:
                                        q1 = valid_units.quantile(0.25)
                                        q3 = valid_units.quantile(0.75)
                                        iqr = q3 - q1
                                        outliers = valid_units[(valid_units < q1 - 1.5 * iqr) | (valid_units > q3 + 1.5 * iqr)]
                                        st.write(f"- Outliers identified (IQR rule): **{len(outliers)}** records")

                                st.markdown("#### Column Mapping for Auto-Forecasting")
                                up_cols = list(up_df.columns)

                                def _guess_idx(aliases, default_idx=0):
                                    for a in aliases:
                                        for i, c in enumerate(up_cols):
                                            if c.strip().lower() == a:
                                                return i
                                    return min(default_idx, max(0, len(up_cols) - 1))

                                m_col1, m_col2 = st.columns(2)
                                with m_col1:
                                    date_col = st.selectbox("Date Column", options=up_cols, index=_guess_idx(["date", "order_date", "month", "ds"]))
                                    cat_col = st.selectbox("Category Column", options=up_cols, index=_guess_idx(["category", "department", "product_category", "cat"]))
                                with m_col2:
                                    qty_col = st.selectbox("Units Sold / Demand Column", options=up_cols, index=_guess_idx(["units_sold", "demand", "quantity", "qty", "sales", "units"]))
                                    prod_options = ["(None)"] + up_cols
                                    prod_default = 0
                                    for a in ["product", "product_name", "sku", "product id", "item"]:
                                        for i, c in enumerate(prod_options):
                                            if c.strip().lower() == a:
                                                prod_default = i
                                                break
                                        if prod_default:
                                            break
                                    prod_col = st.selectbox("Optional Product / SKU Column", options=prod_options, index=prod_default)

                                chosen_group = "Category"
                                if prod_col != "(None)":
                                    chosen_group = st.radio(
                                        "Forecast Granularity",
                                        options=["Category", "Product"],
                                        format_func=lambda x: "Category Level" if x == "Category" else "Product / SKU Level (Top 10 by Volume)",
                                        horizontal=True,
                                    )

                                if len({date_col, cat_col, qty_col}) < 3 and chosen_group == "Category":
                                    st.warning("Please map Date, Category, and Units Sold to three distinct columns.")
                                else:
                                    if st.button("🚀 Train & Auto-Predict Sales on Uploaded Dataset", type="primary", use_container_width=True):
                                        with st.spinner("Training all 8 ML/DL models on your dataset and generating 24-month forecasts..."):
                                            try:
                                                from backend import models_engine
                                                col_map = {"Date": date_col, "Category": cat_col, "Units_Sold": qty_col}
                                                if prod_col != "(None)":
                                                    col_map["Product"] = prod_col
                                                mapped_df = models_engine.apply_column_mapping(up_df, col_map)
                                                custom_artifacts = models_engine.train_from_dataframe(
                                                    mapped_df, horizon_steps=24, group_col=chosen_group
                                                )
                                                st.session_state["custom_models_cache"] = custom_artifacts
                                                st.success(f"24-month forecasts generated for {len(custom_artifacts)} {chosen_group.lower()} groups!")
                                                st.rerun()
                                            except Exception as train_err:
                                                st.error(f"Could not train on uploaded dataset: {train_err}")
                    except Exception:
                        st.error("Unable to parse the uploaded file. Please ensure it is a valid CSV or Excel workbook.")

    with d_col2:
        st.markdown("#### Export Strategic Forecast Reports")
        st.caption("Generate complete multi-horizon projection tables and inventory schedules.")

        export_df = sanitize_df_for_export_and_display(fut_df)
        csv_buffer = export_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label=f"📥 Download {selected_category} Forecast CSV",
            data=csv_buffer,
            file_name=f"{selected_category.lower().replace(' ', '_')}_demand_forecast.csv",
            mime="text/csv",
            use_container_width=True
        )

        prods_csv = sanitize_df_for_export_and_display(all_prods).to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download Full Inventory Master CSV",
            data=prods_csv,
            file_name="retail_inventory_master.csv",
            mime="text/csv",
            use_container_width=True
        )


# ---------------------------------------------------------------------------
# TAB 7: NOTIFICATION CENTER
# ---------------------------------------------------------------------------
with tab_alerts:
    st.markdown("### Operational Notification Center")
    st.caption("Live threshold violations, stockout warnings, and procurement triggers.")

    alerts_df = dbm.get_notifications(unread_only=False)
    if not alerts_df.empty:
        for idx, alert in alerts_df.iterrows():
            is_read = bool(alert.get("is_read", 0))
            bg_color = "#f8fafc" if is_read else "#fef2f2"
            border_color = "#cbd5e1" if is_read else "#ef4444"
            title_safe = html.escape(str(alert.get("title", "Notification")))
            msg_safe = html.escape(str(alert.get("message", "")))
            ts_safe = html.escape(str(alert.get("created_at", "")))
            st.markdown(f"""
            <div style="background: {bg_color}; border-left: 4px solid {border_color}; padding: 12px 16px; border-radius: 6px; margin-bottom: 8px;">
                <div style="display: flex; justify-content: space-between;">
                    <b style="color: #0f172a;">{title_safe}</b>
                    <span style="font-size: 11px; color: #64748b;">{ts_safe}</span>
                </div>
                <p style="margin: 4px 0 0 0; font-size: 13px; color: #334155;">{msg_safe}</p>
            </div>
            """, unsafe_allow_html=True)
            if not is_read and st.session_state.role in ["admin", "manager"]:
                n_id = int(alert.get("id", idx))
                if st.button("Mark as Read", key=f"mark_read_{n_id}"):
                    dbm.mark_notification_read(n_id)
                    st.rerun()
    else:
        st.info("No active notifications or alerts. All inventory levels are optimal.")


# ---------------------------------------------------------------------------
# TAB 8: ADMIN CONSOLE
# ---------------------------------------------------------------------------
with tab_admin:
    st.markdown("### Enterprise System Administration & User Roles")

    if st.session_state.role != "admin":
        st.warning("⚠️ Access Restricted: Only users with the 'admin' role can view and manage system privileges.")
    else:
        users_df = dbm.get_all_users()
        st.markdown("#### Registered System Users")
        st.dataframe(users_df, use_container_width=True, hide_index=True)

        st.markdown("---")
        st.markdown("#### Elevate / Modify User Role")
        u_col1, u_col2 = st.columns(2)
        with u_col1:
            target_user = st.selectbox("Select Username", options=users_df["username"].tolist())
        with u_col2:
            new_role_choice = st.selectbox("Assign New Role", options=["user", "manager", "admin"])

        if st.button("Update Role Permission", type="primary"):
            ok, msg = dbm.update_user_role(target_user, new_role_choice, actor_role=st.session_state.role)
            if ok:
                st.success(msg)
                st.rerun()
            else:
                st.error(msg)

        st.markdown("---")
        st.markdown("#### System Health & Environment Diagnostics")
        sys_info = {
            "Python Version": sys.version.split(" ")[0],
            "Database Engine": "SQLite 3 (Foreign Keys Enabled)",
            "Password Hashing": "PBKDF2-HMAC-SHA256 (260,000 iterations)",
            "Deep Learning Framework": "PyTorch CPU",
            "Machine Learning Framework": "Scikit-Learn + Statsmodels",
            "Web Framework": f"Streamlit {st.__version__}",
        }
        st.json(sys_info)
