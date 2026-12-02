"""
app.py
------
SeasonWise – Retail Demand Forecasting & Inventory Assistant.
Minimalist SaaS-style Streamlit application preserving all backend ML/DL,
inventory optimization, SQLite CRUD, and RBAC authentication capabilities.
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
from ui.theme import PALETTE, inject_saas_theme, apply_plotly_theme
from ui.components import render_page_header, render_kpi_card, status_badge_html

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB limit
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
# Page Configuration & Global Design System
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="SeasonWise · Retail Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_saas_theme()


# ---------------------------------------------------------------------------
# Database Initialization (once per server process)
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
    """Renders First-Time Admin Setup or Sign-In / Registration portal."""
    st.markdown("<br>", unsafe_allow_html=True)
    _, center_col, _ = st.columns([1, 1.3, 1])
    with center_col:
        st.markdown(
            """
            <div style="margin-bottom: 18px;">
                <h1 style="font-size: 28px; font-weight: 700; color: #172033; margin: 0;">
                    Season<span style="color: #258C83;">Wise</span>
                </h1>
                <p style="font-size: 13px; color: #758195; margin: 4px 0 0 0;">
                    Retail Intelligence · Secure Sign-In Portal
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if not dbm.has_admin_user():
            st.info("No administrator account exists yet. Complete first-time setup to secure your workspace.")
            with st.form("first_admin_setup"):
                st.subheader("First-Time Administrator Setup")
                a_user = st.text_input("Admin Username", placeholder="e.g., admin_lead")
                a_full = st.text_input("Full Name", placeholder="System Administrator")
                a_email = st.text_input("Email Address", placeholder="admin@company.com")
                a_pass = st.text_input("Password (min 8 chars, letters + numbers)", type="password")
                a_pass2 = st.text_input("Confirm Password", type="password")
                if st.form_submit_button("Create Administrator Account", type="primary", use_container_width=True):
                    if a_pass != a_pass2:
                        st.error("Passwords do not match.")
                    else:
                        ok, msg = dbm.create_initial_admin(a_user, a_pass, a_full, a_email)
                        if ok:
                            st.success("Administrator account created. Please sign in below.")
                            st.rerun()
                        else:
                            st.error(msg)
            return

        tab_login, tab_reg = st.tabs(["Sign In", "Register Analyst"])
        with tab_login:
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

        with tab_reg:
            st.caption("Self-registered accounts receive standard `user` (Analyst) permissions.")
            with st.form("register_form"):
                r_user = st.text_input("Username (3–32 chars)")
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
                            st.success("Account created. Switch to Sign In to continue.")
                        else:
                            st.error(msg)


if not st.session_state.user_authenticated:
    render_auth_gate()
    st.stop()


# ---------------------------------------------------------------------------
# Model & Data Helpers (Authenticated Only)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_all_models_and_forecasts():
    pkl_path = os.path.join(CURRENT_DIR, "models", "models_and_forecasts.pkl")
    if not os.path.exists(pkl_path):
        from backend import models_engine
        models_engine.train_and_save_all()
    with open(pkl_path, "rb") as f:
        return pickle.load(f)


def build_custom_products_and_sales(cache_dict: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Builds product and sales DataFrames from an uploaded custom dataset cache."""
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
            "holding_cost_annual": round(max(1.0, cdata["unit_cost"] * 0.20), 2),
            "lead_time_days": 7,
            "current_stock": curr_stk,
            "min_stock": 50,
        })
        if len(h_df) > 0:
            sales_rows.append(pd.DataFrame({
                "category_name": cat,
                "year": pd.to_datetime(h_df["Date"]).dt.year,
                "units_sold": h_df["Units_Sold"].values,
            }))
    prods_df = pd.DataFrame(prod_rows)
    sales_df = pd.concat(sales_rows, ignore_index=True) if sales_rows else pd.DataFrame()
    return prods_df, sales_df


is_custom_dataset = bool(st.session_state.get("custom_models_cache"))
models_cache = st.session_state.get("custom_models_cache") or load_all_models_and_forecasts()
unread_alerts = dbm.get_notifications(unread_only=True)
all_prods = dbm.get_products_dataframe()
custom_prods_df, custom_sales_df = build_custom_products_and_sales(models_cache) if is_custom_dataset else (pd.DataFrame(), pd.DataFrame())


# ---------------------------------------------------------------------------
# Dark Navy Sidebar: Brand, Single Navigation, Global Context & Profile
# ---------------------------------------------------------------------------
NAV_PAGES = [
    "📊  Dashboard",
    "📈  Demand Forecasting",
    "📦  Inventory Management",
    "🏷️  Products & Suppliers",
    "📉  Sales & AI Insights",
    "🧠  Model Studio",
    "📁  Data & Reports",
    f"🔔  Notifications ({len(unread_alerts)})",
    "⚙️  Admin Console",
]

with st.sidebar:
    st.markdown(
        """
        <div class="sw-brand">
            <p class="sw-brand-name">Season<span class="sw-brand-accent">Wise</span></p>
            <p class="sw-brand-sub">Retail Intelligence</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")

    active_nav = st.radio(
        "Navigation",
        options=NAV_PAGES,
        label_visibility="collapsed",
    )

    st.markdown("---")
    categories_list = list(models_cache.keys())
    selected_category = st.selectbox(
        "Active Category / SKU",
        options=categories_list,
        index=0,
    )
    cat_data = models_cache[selected_category]

    if is_custom_dataset:
        st.caption("Source: Uploaded Custom Dataset")
        if st.button("Reset to Default Dataset", use_container_width=True):
            del st.session_state["custom_models_cache"]
            st.rerun()

    st.markdown("---")
    safe_name = html.escape(str(st.session_state.full_name or st.session_state.username))
    st.markdown(f"**{safe_name}**")
    st.caption(f"Role: {str(st.session_state.role).title()}")

    col_pw, col_out = st.columns(2)
    with col_out:
        if st.button("Sign Out", use_container_width=True):
            st.session_state.user_authenticated = False
            st.session_state.username = None
            st.session_state.role = None
            st.session_state.full_name = None
            st.rerun()

    with st.expander("Change Password"):
        with st.form("sidebar_pw_form"):
            cur_pw = st.text_input("Current Password", type="password")
            new_pw = st.text_input("New Password", type="password")
            new_pw2 = st.text_input("Confirm Password", type="password")
            if st.form_submit_button("Update", use_container_width=True):
                if new_pw != new_pw2:
                    st.error("Passwords do not match.")
                else:
                    ok, msg = dbm.change_password(st.session_state.username, cur_pw, new_pw)
                    st.success(msg) if ok else st.error(msg)


# Shared baseline calculations for active category
hist_df = cat_data["historical_df"]
fut_12_df = cat_data["future_forecast_df"].head(12).copy()
first_month_demand = float(fut_12_df.iloc[0]["Predicted_Demand"]) if len(fut_12_df) > 0 else 0.0
hist_std = float(hist_df["Units_Sold"].std()) if len(hist_df) > 1 else 0.0
dataset_source_label = "Custom Dataset" if is_custom_dataset else "Built-in Retail Dataset"


# ===========================================================================
# PAGE 1: OVERVIEW DASHBOARD
# ===========================================================================
if active_nav == NAV_PAGES[0]:
    render_page_header(
        "Executive Dashboard",
        "Real-time demand outlook, category performance, and inventory health across your retail portfolio.",
        context_label=f"{selected_category} · {dataset_source_label}",
    )

    # Compute real portfolio inventory health counts
    active_prods = custom_prods_df if (is_custom_dataset and len(custom_prods_df) > 0) else all_prods
    healthy_cnt, low_cnt, crit_cnt = 0, 0, 0
    low_stock_items = []
    for _, prow in active_prods.iterrows():
        c_name = prow.get("category_name", "")
        if c_name in models_cache:
            f_dem = float(models_cache[c_name]["future_forecast_df"].iloc[0]["Predicted_Demand"])
            h_std = float(models_cache[c_name]["historical_df"]["Units_Sold"].std())
        else:
            f_dem, h_std = 200.0, 40.0
        m = ie.calculate_inventory_metrics(
            forecast_demand=f_dem,
            historical_demand_std=h_std,
            current_stock=int(prow.get("current_stock", 0)),
            unit_cost=float(prow.get("unit_cost", 25.0)),
            annual_holding_cost_per_unit=float(prow.get("holding_cost_annual", 10.0)),
            lead_time_days=int(prow.get("lead_time_days", 7)),
        )
        if "CRITICAL" in m["status"]:
            crit_cnt += 1
            low_stock_items.append((prow["product_name"], m["current_stock"], m["reorder_point"], m["status"]))
        elif "SHORTAGE" in m["status"] or "OVERSTOCK" in m["status"]:
            low_cnt += 1
            if "SHORTAGE" in m["status"]:
                low_stock_items.append((prow["product_name"], m["current_stock"], m["reorder_point"], m["status"]))
        else:
            healthy_cnt += 1

    total_hist_units = int(sum(d["historical_df"]["Units_Sold"].sum() for d in models_cache.values()))
    total_fc_12m = int(fut_12_df["Predicted_Demand"].sum())

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Active SKUs", f"{len(active_prods)}", f"Across {len(models_cache)} tracked groups")
    with k2:
        render_kpi_card("Historical Volume", f"{total_hist_units:,}", "Total units sold across dataset")
    with k3:
        render_kpi_card(
            f"12-Mo Forecast ({selected_category})",
            f"{total_fc_12m:,} units",
            f"Best model: {cat_data['best_model']} (RMSE {cat_data['metrics'][cat_data['best_model']]['RMSE']})",
            value_color=PALETTE["accent"],
        )
    with k4:
        health_color = PALETTE["danger"] if crit_cnt > 0 else (PALETTE["warning"] if low_cnt > 0 else PALETTE["success"])
        render_kpi_card(
            "Inventory Health",
            f"{healthy_cnt}/{len(active_prods)} Optimal",
            f"{crit_cnt} critical · {low_cnt} attention · {len(unread_alerts)} alerts",
            value_color=health_color,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    c_main, c_side = st.columns([1.65, 1])
    with c_main:
        fig_trend = go.Figure()
        fig_trend.add_trace(go.Scatter(
            x=hist_df["Date"], y=hist_df["Units_Sold"],
            mode="lines", name="Historical Demand",
            line=dict(color=PALETTE["slate_line"], width=2),
        ))
        fig_trend.add_trace(go.Scatter(
            x=fut_12_df["Date"].tolist() + fut_12_df["Date"].tolist()[::-1],
            y=fut_12_df["Upper_Bound"].tolist() + fut_12_df["Lower_Bound"].tolist()[::-1],
            fill="toself", fillcolor="rgba(37, 140, 131, 0.12)",
            line=dict(color="rgba(255,255,255,0)"), hoverinfo="skip", name="95% Confidence Band",
        ))
        fig_trend.add_trace(go.Scatter(
            x=fut_12_df["Date"], y=fut_12_df["Predicted_Demand"],
            mode="lines+markers", name="Projected Demand",
            line=dict(color=PALETTE["accent"], width=2.5),
            marker=dict(size=6, color=PALETTE["accent"]),
        ))
        apply_plotly_theme(fig_trend, title=f"Demand Trend & 12-Month Outlook — {selected_category}", height=360)
        fig_trend.update_yaxes(title_text="Units")
        st.plotly_chart(fig_trend, use_container_width=True)

    with c_side:
        cat_totals = pd.DataFrame([
            {"Category": c, "Units": int(d["historical_df"]["Units_Sold"].sum())}
            for c, d in models_cache.items()
        ]).sort_values("Units", ascending=True)
        fig_cat = go.Figure(go.Bar(
            x=cat_totals["Units"], y=cat_totals["Category"], orientation="h",
            marker_color=[PALETTE["accent"] if c == selected_category else "#CBD5E1" for c in cat_totals["Category"]],
        ))
        apply_plotly_theme(fig_cat, title="Historical Volume by Category", height=360)
        fig_cat.update_layout(showlegend=False, hovermode="y unified")
        fig_cat.update_xaxes(title_text="Total Units")
        st.plotly_chart(fig_cat, use_container_width=True)

    # Bottom row: Inventory Health & Alerts + Key Seasonal Insights
    b_left, b_right = st.columns(2)
    with b_left:
        st.markdown('<p class="sw-section-title">Low-Stock &amp; Replenishment Alerts</p>', unsafe_allow_html=True)
        if low_stock_items:
            for pname, cstk, rop, st_label in low_stock_items[:5]:
                st.markdown(
                    f"""
                    <div class="sw-panel" style="padding: 12px 16px; margin-bottom: 8px; display: flex; justify-content: space-between; align-items: center;">
                        <div>
                            <strong style="color: #172033; font-size: 14px;">{html.escape(str(pname))}</strong>
                            <div style="font-size: 12px; color: #758195;">Stock: {cstk} units &middot; Reorder Point: {rop} units</div>
                        </div>
                        {status_badge_html(st_label)}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.success("All monitored products are currently within optimal stock thresholds.")

    with b_right:
        st.markdown('<p class="sw-section-title">Key Seasonal Insights</p>', unsafe_allow_html=True)
        seasonal_means = hist_df.groupby("Season")["Units_Sold"].mean()
        peak_s = seasonal_means.idxmax() if len(seasonal_means) > 0 else "Summer"
        low_s = seasonal_means.idxmin() if len(seasonal_means) > 0 else "Winter"
        peak_m = fut_12_df.loc[fut_12_df["Predicted_Demand"].idxmax()]
        st.markdown(
            f"""
            <div class="sw-panel">
                <div style="margin-bottom: 10px;">
                    <span class="sw-badge sw-badge-success">Peak Season: {html.escape(str(peak_s))}</span>
                    <span class="sw-badge sw-badge-neutral" style="margin-left: 6px;">Off-Peak: {html.escape(str(low_s))}</span>
                </div>
                <p style="font-size: 14px; color: #172033; margin: 0 0 8px 0;">
                    Highest projected month for <strong>{html.escape(selected_category)}</strong> is
                    <strong>{html.escape(str(peak_m['Month_Name']))}</strong> ({int(peak_m['Predicted_Demand']):,} units).
                </p>
                <p style="font-size: 13px; color: #758195; margin: 0;">
                    Selected benchmark model <strong>{html.escape(cat_data['best_model'])}</strong> achieved
                    MAPE of <strong>{cat_data['metrics'][cat_data['best_model']]['MAPE']}%</strong> on out-of-sample validation.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ===========================================================================
# PAGE 2: DEMAND FORECASTING
# ===========================================================================
elif active_nav == NAV_PAGES[1]:
    render_page_header(
        "Demand Forecasting",
        "Multi-horizon seasonal demand projections, confidence bounds, and out-of-sample model comparison.",
        context_label=f"Best Model: {cat_data['best_model']}",
    )

    c1, c2, c3 = st.columns([1.4, 1, 1.2])
    with c1:
        max_h = max(1, len(cat_data["future_forecast_df"]))
        forecast_horizon = st.slider("Forecast Horizon (Months)", min_value=1, max_value=max_h, value=min(12, max_h))
    with c2:
        season_filter = st.selectbox("Filter Schedule by Season", options=["All Seasons", "Summer", "Monsoon", "Festive", "Winter"])
    with c3:
        avail_models = list(cat_data["predictions"].keys())
        comp_model = st.selectbox("Benchmark Overlay Model", options=avail_models, index=avail_models.index(cat_data["best_model"]))

    fut_df = cat_data["future_forecast_df"].head(forecast_horizon).copy()
    tot_fc = int(fut_df["Predicted_Demand"].sum())
    avg_fc = int(round(fut_df["Predicted_Demand"].mean()))
    pk = fut_df.loc[fut_df["Predicted_Demand"].idxmax()]
    tr = fut_df.loc[fut_df["Predicted_Demand"].idxmin()]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Projected Total", f"{tot_fc:,} units", f"Over next {forecast_horizon} month(s)", value_color=PALETTE["accent"])
    with k2:
        render_kpi_card("Monthly Average", f"{avg_fc:,} units/mo", "Mean projected demand")
    with k3:
        render_kpi_card("Peak Window", str(pk["Month_Name"]), f"{int(pk['Predicted_Demand']):,} units ({pk['Season']})", value_color=PALETTE["success"])
    with k4:
        render_kpi_card("Lowest Window", str(tr["Month_Name"]), f"{int(tr['Predicted_Demand']):,} units ({tr['Season']})", value_color=PALETTE["warning"])

    st.markdown("<br>", unsafe_allow_html=True)

    fig_fc = go.Figure()
    fig_fc.add_trace(go.Scatter(
        x=hist_df["Date"], y=hist_df["Units_Sold"],
        mode="lines+markers", name="Historical Actual",
        line=dict(color=PALETTE["slate_line"], width=2), marker=dict(size=4),
    ))
    fig_fc.add_trace(go.Scatter(
        x=fut_df["Date"].tolist() + fut_df["Date"].tolist()[::-1],
        y=fut_df["Upper_Bound"].tolist() + fut_df["Lower_Bound"].tolist()[::-1],
        fill="toself", fillcolor="rgba(37, 140, 131, 0.12)",
        line=dict(color="rgba(255,255,255,0)"), hoverinfo="skip", name="95% Confidence Interval",
    ))
    fig_fc.add_trace(go.Scatter(
        x=fut_df["Date"], y=fut_df["Predicted_Demand"],
        mode="lines+markers", name="SARIMA Multi-Horizon Forecast",
        line=dict(color=PALETTE["accent"], width=2.8), marker=dict(size=7, color=PALETTE["accent"]),
    ))
    fig_fc.add_trace(go.Scatter(
        x=fut_df["Date"], y=fut_df["Recommended_Stock"],
        mode="lines", name="Recommended Target Stock",
        line=dict(color=PALETTE["success"], width=2, dash="dash"),
    ))
    apply_plotly_theme(fig_fc, title=f"Historical Demand & {forecast_horizon}-Month Projection ({selected_category})", height=400)
    fig_fc.update_yaxes(title_text="Units")
    st.plotly_chart(fig_fc, use_container_width=True)

    # Actual vs Selected Benchmark Model (Test Period)
    m_stats = cat_data["metrics"][comp_model]
    st.markdown(
        f'<p class="sw-section-title">Out-of-Sample Validation — {html.escape(comp_model)} '
        f'(RMSE: {m_stats["RMSE"]} · MAE: {m_stats["MAE"]} · R²: {m_stats["R2"]})</p>',
        unsafe_allow_html=True,
    )
    fig_val = go.Figure()
    fig_val.add_trace(go.Scatter(
        x=cat_data["test_dates"], y=cat_data["test_actuals"],
        mode="lines+markers", name="Actual Test Demand",
        line=dict(color=PALETTE["text_primary"], width=2.5), marker=dict(size=7),
    ))
    fig_val.add_trace(go.Scatter(
        x=cat_data["test_dates"], y=cat_data["predictions"][comp_model],
        mode="lines+markers", name=f"Predicted ({comp_model})",
        line=dict(color=PALETTE["accent"], width=2.5, dash="dash"), marker=dict(size=7),
    ))
    apply_plotly_theme(fig_val, height=320)
    fig_val.update_yaxes(title_text="Units Sold")
    st.plotly_chart(fig_val, use_container_width=True)

    with st.expander("Detailed Forecast Schedule", expanded=False):
        table_view = fut_df[["Date", "Month_Name", "Season", "Predicted_Demand", "Lower_Bound", "Upper_Bound", "Recommended_Stock"]].copy()
        if season_filter != "All Seasons":
            table_view = table_view[table_view["Season"] == season_filter]
        st.dataframe(table_view, use_container_width=True, hide_index=True)


# ===========================================================================
# PAGE 3: INVENTORY MANAGEMENT
# ===========================================================================
elif active_nav == NAV_PAGES[2]:
    render_page_header(
        "Inventory Management",
        "Scientific Safety Stock, Reorder Points, EOQ lot sizing, and live SKU shortage detection.",
        context_label=selected_category,
    )

    ctrl1, ctrl2 = st.columns(2)
    with ctrl1:
        service_level = st.selectbox(
            "Target Service Level",
            options=[0.90, 0.95, 0.99],
            index=1,
            format_func=lambda x: f"{int(x*100)}% Service Level (Z={1.65 if x==0.95 else (1.28 if x==0.90 else 2.33)})",
        )
    with ctrl2:
        lead_time_months = st.slider("Supplier Lead Time (Months)", min_value=0.5, max_value=3.0, value=1.0, step=0.5)

    inv_calc = ie.calculate_inventory_metrics(
        forecast_demand=first_month_demand,
        historical_demand_std=hist_std,
        unit_price=cat_data["unit_price"],
        unit_cost=cat_data["unit_cost"],
        annual_holding_cost_per_unit=cat_data["holding_cost_per_unit"],
        lead_time_months=lead_time_months,
        service_level=service_level,
    )

    ic1, ic2, ic3, ic4 = st.columns(4)
    with ic1:
        render_kpi_card("Safety Stock (SS)", f"{inv_calc['safety_stock']} units", f"Z={inv_calc['z_score']} · σ={int(hist_std)} · L={lead_time_months}mo", value_color=PALETTE["accent"])
    with ic2:
        render_kpi_card("Reorder Point (ROP)", f"{inv_calc['reorder_point']} units", "Trigger order at or below ROP", value_color=PALETTE["warning"])
    with ic3:
        render_kpi_card("Economic Order Qty", f"{inv_calc['eoq']} units", "Optimal EOQ replenishment lot", value_color=PALETTE["success"])
    with ic4:
        render_kpi_card("Target Max Stock", f"{inv_calc['target_stock_level']} units", "ROP + 0.5×EOQ ceiling")

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<p class="sw-section-title">Portfolio Inventory Status</p>', unsafe_allow_html=True)

    search_inv = st.text_input("Search inventory by SKU, product, or category", placeholder="e.g., FNB-001 or Clothing")
    inv_source = custom_prods_df if (is_custom_dataset and len(custom_prods_df) > 0) else all_prods
    inv_rows = []
    for _, prow in inv_source.iterrows():
        c_name = prow.get("category_name", "")
        f_dem = float(models_cache[c_name]["future_forecast_df"].iloc[0]["Predicted_Demand"]) if c_name in models_cache else 200.0
        h_std = float(models_cache[c_name]["historical_df"]["Units_Sold"].std()) if c_name in models_cache else 40.0
        m = ie.calculate_inventory_metrics(
            forecast_demand=f_dem,
            historical_demand_std=h_std,
            current_stock=int(prow.get("current_stock", 0)),
            unit_cost=float(prow.get("unit_cost", 25.0)),
            annual_holding_cost_per_unit=float(prow.get("holding_cost_annual", 10.0)),
            lead_time_days=int(prow.get("lead_time_days", 7)),
            service_level=service_level,
        )
        inv_rows.append({
            "SKU": prow["sku"],
            "Product": prow["product_name"],
            "Category": c_name,
            "Current Stock": m["current_stock"],
            "Reorder Point": m["reorder_point"],
            "Safety Stock": m["safety_stock"],
            "Lead Time (d)": m["lead_time_days"],
            "Status": m["status"],
            "Suggested Order": m["suggested_order"],
        })
    inv_table = pd.DataFrame(inv_rows)
    if search_inv.strip() and not inv_table.empty:
        q = search_inv.strip().lower()
        inv_table = inv_table[
            inv_table["SKU"].str.lower().str.contains(q)
            | inv_table["Product"].str.lower().str.contains(q)
            | inv_table["Category"].str.lower().str.contains(q)
        ]
    st.dataframe(inv_table, use_container_width=True, hide_index=True)

    # SKU Simulator
    cat_prods = all_prods[all_prods["category_name"] == selected_category]
    if is_custom_dataset and len(cat_prods) == 0:
        cat_prods = custom_prods_df[custom_prods_df["category_name"] == selected_category]

    if len(cat_prods) > 0:
        st.markdown('<p class="sw-section-title">SKU Replenishment Simulator</p>', unsafe_allow_html=True)
        sel_prod = st.selectbox("Select SKU", options=cat_prods["product_name"].tolist())
        prod_row = cat_prods[cat_prods["product_name"] == sel_prod].iloc[0]

        s1, s2, s3 = st.columns(3)
        with s1:
            curr_sim = st.number_input("Simulated Physical Stock", min_value=0, max_value=10000, value=int(prod_row["current_stock"]), step=10)
        with s2:
            st.metric("Configured Min Stock", f"{int(prod_row['min_stock'])} units")
        with s3:
            st.metric("Unit Cost / Selling Price", f"${prod_row['unit_cost']} / ${prod_row['unit_price']}")

        sim_res = ie.calculate_inventory_metrics(
            forecast_demand=first_month_demand,
            historical_demand_std=hist_std,
            current_stock=curr_sim,
            unit_cost=float(prod_row["unit_cost"]),
            annual_holding_cost_per_unit=cat_data["holding_cost_per_unit"],
            lead_time_months=lead_time_months,
            service_level=service_level,
        )
        st.markdown(
            f"""
            <div class="sw-panel" style="margin: 10px 0 16px 0;">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    {status_badge_html(sim_res["status"])}
                    <span style="font-size: 13px; color: #758195;">Recommended Order: <strong>{sim_res['suggested_order']} units</strong></span>
                </div>
                <p style="margin: 10px 0 0 0; font-size: 14px; color: #172033;">{html.escape(sim_res["status_msg"])}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        bar_color = PALETTE["danger"] if curr_sim < sim_res["reorder_point"] else PALETTE["accent"]
        fig_inv = go.Figure(go.Bar(
            x=["Current Stock", "Safety Stock", "Reorder Point", "Target Max", "EOQ Batch"],
            y=[curr_sim, sim_res["safety_stock"], sim_res["reorder_point"], sim_res["target_stock_level"], sim_res["eoq"]],
            marker_color=[bar_color, PALETTE["slate_line"], PALETTE["warning"], PALETTE["success"], "#94A3B8"],
        ))
        apply_plotly_theme(fig_inv, title=f"Inventory Thresholds — {sel_prod}", height=300)
        fig_inv.update_layout(showlegend=False)
        st.plotly_chart(fig_inv, use_container_width=True)


# ===========================================================================
# PAGE 4: PRODUCTS & SUPPLIERS
# ===========================================================================
elif active_nav == NAV_PAGES[3]:
    render_page_header(
        "Products & Suppliers",
        "Manage master SKU catalog, stock adjustments, and supplier lead times.",
        context_label=f"{len(all_prods)} SKUs in SQLite",
    )

    p_tab, s_tab = st.tabs(["Product Catalog", "Supplier Directory"])

    with p_tab:
        f1, f2 = st.columns([2, 1])
        with f1:
            p_search = st.text_input("Search products by SKU or name", placeholder="Filter catalog...")
        with f2:
            cat_opts = ["All Categories"] + [c["name"] for c in dbm.get_categories()]
            p_cat_filter = st.selectbox("Filter by Category", options=cat_opts)

        filtered_prods = all_prods.copy()
        if p_cat_filter != "All Categories":
            filtered_prods = filtered_prods[filtered_prods["category_name"] == p_cat_filter]
        if p_search.strip():
            q = p_search.strip().lower()
            filtered_prods = filtered_prods[
                filtered_prods["sku"].str.lower().str.contains(q)
                | filtered_prods["product_name"].str.lower().str.contains(q)
            ]
        st.dataframe(filtered_prods, use_container_width=True, hide_index=True)

        if st.session_state.role in ["admin", "manager"]:
            st.markdown("<br>", unsafe_allow_html=True)
            c_add, c_edit = st.columns(2)
            with c_add:
                st.markdown('<p class="sw-section-title">Add New Product</p>', unsafe_allow_html=True)
                cat_names = [c["name"] for c in dbm.get_categories()]
                with st.form("add_prod_form"):
                    new_sku = st.text_input("SKU Code (e.g., CLO-103)")
                    new_name = st.text_input("Product Name")
                    new_cat = st.selectbox("Category", options=cat_names)
                    new_curr = st.number_input("Initial Stock", min_value=0, value=100)
                    new_min = st.number_input("Min Reorder Level", min_value=0, value=50)
                    new_cost = st.number_input("Unit Cost ($)", min_value=0.0, value=25.0)
                    new_price = st.number_input("Unit Selling Price ($)", min_value=0.0, value=45.0)
                    if st.form_submit_button("Add Product", type="primary", use_container_width=True):
                        res, msg = dbm.add_product(
                            sku=new_sku, name=new_name, category_id=new_cat,
                            current_stock=new_curr, min_stock=new_min,
                            unit_cost=new_cost, unit_price=new_price,
                        )
                        st.success(msg) if res else st.error(msg)
                        if res:
                            st.rerun()

            with c_edit:
                st.markdown('<p class="sw-section-title">Update Stock or Remove SKU</p>', unsafe_allow_html=True)
                if len(all_prods) > 0:
                    sku_sel = st.selectbox("Select SKU", options=all_prods["sku"].tolist())
                    sel_row = all_prods[all_prods["sku"] == sku_sel].iloc[0]
                    upd_stk = st.number_input("Physical Stock Level", value=int(sel_row["current_stock"]), min_value=0)
                    if st.button("Save Stock Level", use_container_width=True):
                        ok, msg = dbm.update_product_stock(int(sel_row["id"]), upd_stk)
                        if ok:
                            st.success(f"Updated '{sku_sel}' to {upd_stk} units.")
                            st.rerun()
                        else:
                            st.error(msg)

                    if st.session_state.role == "admin":
                        st.markdown("---")
                        confirm_del = st.checkbox(f"Confirm permanent deletion of {sku_sel}")
                        if st.button("Delete Product (Admin)", disabled=not confirm_del, use_container_width=True):
                            dbm.delete_product(int(sel_row["id"]))
                            st.warning(f"Product '{sku_sel}' deleted.")
                            st.rerun()
        else:
            st.info("Product modifications require Manager or Admin permissions.")

    with s_tab:
        suppliers_df = dbm.get_suppliers()
        st.dataframe(suppliers_df, use_container_width=True, hide_index=True)

        if st.session_state.role in ["admin", "manager"]:
            st.markdown('<p class="sw-section-title">Register New Supplier</p>', unsafe_allow_html=True)
            with st.form("add_supplier_form"):
                s_name = st.text_input("Supplier Company Name")
                s_contact = st.text_input("Contact Person")
                s_phone = st.text_input("Phone Number")
                s_email = st.text_input("Email Address")
                s_lead = st.number_input("Typical Lead Time (Days)", min_value=1, value=14)
                if st.form_submit_button("Register Supplier", type="primary"):
                    ok, msg = dbm.add_supplier(s_name, s_contact, s_phone, s_email, s_lead)
                    st.success(msg) if ok else st.error(msg)
                    if ok:
                        st.rerun()


# ===========================================================================
# PAGE 5: SALES & AI INSIGHTS
# ===========================================================================
elif active_nav == NAV_PAGES[4]:
    render_page_header(
        "Sales Analysis & AI Insights",
        "Seasonal demand patterns, category comparisons, and FSN inventory velocity.",
        context_label=selected_category,
    )

    s_left, s_right = st.columns([1.3, 1])
    with s_left:
        seas_df = hist_df.groupby("Season", as_index=False)["Units_Sold"].mean().sort_values("Units_Sold", ascending=False)
        fig_seas = go.Figure(go.Bar(
            x=seas_df["Season"], y=seas_df["Units_Sold"],
            marker_color=[PALETTE["accent"] if i == 0 else "#94A3B8" for i in range(len(seas_df))],
        ))
        apply_plotly_theme(fig_seas, title=f"Average Monthly Demand by Season — {selected_category}", height=320)
        fig_seas.update_layout(showlegend=False)
        fig_seas.update_yaxes(title_text="Avg Units / Month")
        st.plotly_chart(fig_seas, use_container_width=True)

    with s_right:
        if is_custom_dataset:
            velocity_df = ie.analyze_product_velocity(products_df=custom_prods_df, sales_demand_df=custom_sales_df)
        else:
            velocity_df = ie.analyze_product_velocity()

        if not velocity_df.empty:
            fig_pie = px.pie(
                velocity_df,
                names="velocity_classification",
                title="FSN Velocity Distribution",
                color="velocity_classification",
                color_discrete_map={
                    "Fast-Moving (F)": PALETTE["accent"],
                    "Normal-Moving (N)": "#64748B",
                    "Slow-Moving (S)": PALETTE["warning"],
                },
                hole=0.45,
            )
            apply_plotly_theme(fig_pie, title="FSN Velocity Distribution", height=320)
            fig_pie.update_layout(hovermode="closest")
            st.plotly_chart(fig_pie, use_container_width=True)

    if not velocity_df.empty:
        st.markdown('<p class="sw-section-title">Product Velocity Matrix (FSN)</p>', unsafe_allow_html=True)
        st.dataframe(
            velocity_df[["product_name", "category_name", "current_stock", "annual_units_sold", "stock_cover_months", "velocity_classification", "Action Recommendation"]],
            use_container_width=True,
            hide_index=True,
        )

    st.markdown('<p class="sw-section-title">Seasonal Sourcing Directives</p>', unsafe_allow_html=True)
    intel = cat_data.get("intelligence", {})
    hist_seasonal_means = hist_df.groupby("Season")["Units_Sold"].mean()
    peak_season_name = hist_seasonal_means.idxmax() if len(hist_seasonal_means) > 0 else "Summer"
    off_peak_season_name = hist_seasonal_means.idxmin() if len(hist_seasonal_means) > 0 else "Monsoon"

    peak_info = intel.get(peak_season_name, {
        "focus_action": f"Ramp up {selected_category} inventory",
        "products_to_increase": "Core fast-moving high-margin lines",
        "products_to_decrease": "Off-season categories",
        "reason": f"Historical demand peaks sharply during {peak_season_name}.",
    })
    off_peak_info = intel.get(off_peak_season_name, {
        "focus_action": "Lean buffer & EOQ ordering",
        "products_to_increase": "Baseline everyday staples",
        "products_to_decrease": "Seasonal excess",
        "reason": f"Historical demand dips to baseline levels during {off_peak_season_name}.",
    })

    rc1, rc2 = st.columns(2)
    with rc1:
        st.markdown(
            f"""
            <div class="sw-panel" style="border-left: 4px solid #258C83;">
                <h4 style="margin: 0 0 8px 0; color: #172033;">Peak Season: {html.escape(peak_season_name)}</h4>
                <p style="font-size: 13.5px; color: #172033; margin-bottom: 6px;"><strong>Focus:</strong> {html.escape(peak_info.get('focus_action', ''))}</p>
                <p style="font-size: 13px; color: #758195; line-height: 1.5;">{html.escape(peak_info.get('reason', ''))}</p>
                <p style="font-size: 12.5px; color: #23866F; margin: 8px 0 0 0;"><strong>Prioritize:</strong> {html.escape(peak_info.get('products_to_increase', ''))}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with rc2:
        st.markdown(
            f"""
            <div class="sw-panel" style="border-left: 4px solid #D99A35;">
                <h4 style="margin: 0 0 8px 0; color: #172033;">Off-Peak: {html.escape(off_peak_season_name)}</h4>
                <p style="font-size: 13.5px; color: #172033; margin-bottom: 6px;"><strong>Focus:</strong> {html.escape(off_peak_info.get('focus_action', ''))}</p>
                <p style="font-size: 13px; color: #758195; line-height: 1.5;">{html.escape(off_peak_info.get('reason', ''))}</p>
                <p style="font-size: 12.5px; color: #B47818; margin: 8px 0 0 0;"><strong>Carrying Cost:</strong> ${cat_data['holding_cost_per_unit']:.2f}/unit/yr — maintain lean buffers.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ===========================================================================
# PAGE 6: ML & DL MODEL STUDIO
# ===========================================================================
elif active_nav == NAV_PAGES[5]:
    _td = cat_data["test_dates"]
    render_page_header(
        "ML & DL Model Studio",
        f"Chronological out-of-sample benchmarking ({_td[0]} – {_td[-1]}) across 8 classical, ML, and PyTorch models.",
        context_label=f"Winner: {cat_data['best_model']}",
    )

    metrics_dict = cat_data["metrics"]
    metrics_rows = []
    for m_name, m_vals in metrics_dict.items():
        is_best = m_name == cat_data["best_model"]
        family = (
            "Deep Learning (PyTorch)" if m_name in ["LSTM", "GRU", "CNN-LSTM"]
            else ("Classical Time-Series" if m_name in ["Seasonal Naive", "Moving Average", "SARIMA"] else "Machine Learning")
        )
        metrics_rows.append({
            "Model": m_name + (" (Best)" if is_best else ""),
            "Family": family,
            "RMSE": m_vals["RMSE"],
            "MAE": m_vals["MAE"],
            "MAPE (%)": m_vals["MAPE"],
            "R²": m_vals["R2"],
        })
    st.dataframe(pd.DataFrame(metrics_rows).sort_values("RMSE"), use_container_width=True, hide_index=True)

    st.markdown("<br>", unsafe_allow_html=True)
    preds = cat_data["predictions"]
    visible_models = st.multiselect(
        "Compare Models on Validation Split",
        options=list(preds.keys()),
        default=[cat_data["best_model"], "SARIMA", "Random Forest"],
    )

    palette_map = {
        "Seasonal Naive": "#94A3B8",
        "Moving Average": "#CBD5E1",
        "Linear Regression": PALETTE["accent"],
        "Random Forest": "#23866F",
        "SARIMA": "#3B82F6",
        "LSTM": "#D99A35",
        "GRU": "#64748B",
        "CNN-LSTM": "#0F766E",
    }

    fig_models = go.Figure()
    fig_models.add_trace(go.Scatter(
        x=cat_data["test_dates"], y=cat_data["test_actuals"],
        mode="lines+markers", name="Actual Demand",
        line=dict(color=PALETTE["text_primary"], width=2.8), marker=dict(size=7),
    ))
    for m in visible_models:
        fig_models.add_trace(go.Scatter(
            x=cat_data["test_dates"], y=preds[m],
            mode="lines+markers", name=m,
            line=dict(color=palette_map.get(m, "#64748B"), width=2, dash="solid" if m == cat_data["best_model"] else "dash"),
            marker=dict(size=5),
        ))
    apply_plotly_theme(fig_models, title=f"Actual vs. Predicted Validation Curves ({selected_category})", height=360)
    fig_models.update_yaxes(title_text="Units Sold")
    st.plotly_chart(fig_models, use_container_width=True)

    dl_losses = cat_data["dl_loss_curves"]
    fig_loss = go.Figure()
    epochs = list(range(1, len(dl_losses["LSTM"]) + 1))
    for dl_m, loss_vals in dl_losses.items():
        fig_loss.add_trace(go.Scatter(
            x=epochs, y=loss_vals, mode="lines", name=f"{dl_m}",
            line=dict(color=palette_map.get(dl_m, PALETTE["accent"]), width=2),
        ))
    apply_plotly_theme(fig_loss, title="PyTorch Training Convergence (MSE Loss)", height=300)
    fig_loss.update_xaxes(title_text="Epoch")
    fig_loss.update_yaxes(title_text="Normalized MSE")
    st.plotly_chart(fig_loss, use_container_width=True)

    if st.session_state.role in ["admin", "manager"]:
        if st.button("Retrain All 8 Models on Default Dataset", type="primary"):
            with st.spinner("Retraining ML and PyTorch models..."):
                from backend import models_engine
                models_engine.train_and_save_all()
                st.cache_resource.clear()
                st.success("All models retrained and cached.")
                st.rerun()


# ===========================================================================
# PAGE 7: DATA & REPORTS
# ===========================================================================
elif active_nav == NAV_PAGES[6]:
    render_page_header(
        "Data Ingestion & Reports",
        "Upload custom retail CSV/Excel datasets for automated forecasting and export strategic schedules.",
        context_label=dataset_source_label,
    )

    d_col1, d_col2 = st.columns([1.25, 1])
    with d_col1:
        st.markdown('<p class="sw-section-title">Upload Custom Dataset (CSV / Excel)</p>', unsafe_allow_html=True)
        st.caption("Max 10 MB. Supports custom column mapping, IQR outlier scan, and automatic 24-month forecasting.")
        if st.session_state.role not in ["admin", "manager"]:
            st.info("Dataset upload requires Manager or Admin permissions.")
        else:
            uploaded_file = st.file_uploader("Select CSV or Excel file", type=["csv", "xlsx"])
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
                            up_df = None
                            st.error("Unsupported file format.")

                        if up_df is not None and not up_df.empty:
                            st.success(f"Validated {len(up_df):,} rows and {len(up_df.columns)} columns.")
                            st.dataframe(sanitize_df_for_export_and_display(up_df.head(5)), use_container_width=True)

                            missing_cnt = int(up_df.isnull().sum().sum())
                            st.caption(f"Missing values detected: {missing_cnt}")
                            if missing_cnt > 0:
                                up_df = up_df.fillna(up_df.median(numeric_only=True))

                            up_cols = list(up_df.columns)

                            def _guess_idx(aliases, default_idx=0):
                                for a in aliases:
                                    for i, c in enumerate(up_cols):
                                        if c.strip().lower() == a:
                                            return i
                                return min(default_idx, max(0, len(up_cols) - 1))

                            m1, m2 = st.columns(2)
                            with m1:
                                date_col = st.selectbox("Date Column", options=up_cols, index=_guess_idx(["date", "order_date", "month", "ds"]))
                                cat_col = st.selectbox("Category Column", options=up_cols, index=_guess_idx(["category", "department", "product_category", "cat"]))
                            with m2:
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
                                    format_func=lambda x: "Category Level" if x == "Category" else "Product / SKU Level (Top 10)",
                                    horizontal=True,
                                )

                            if len({date_col, cat_col, qty_col}) < 3 and chosen_group == "Category":
                                st.warning("Map Date, Category, and Units Sold to three distinct columns.")
                            elif st.button("Train & Auto-Predict Sales", type="primary", use_container_width=True):
                                with st.spinner("Training 8 ML/DL models and generating 24-month forecasts..."):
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
                                        st.success(f"Generated forecasts for {len(custom_artifacts)} {chosen_group.lower()} groups.")
                                        st.rerun()
                                    except Exception as train_err:
                                        st.error(f"Could not train on uploaded dataset: {train_err}")
                        elif up_df is not None:
                            st.warning("Uploaded file contains no rows.")
                    except Exception:
                        st.error("Unable to parse the uploaded file. Please ensure it is a valid CSV or Excel workbook.")

    with d_col2:
        st.markdown('<p class="sw-section-title">Export Forecast &amp; Inventory Reports</p>', unsafe_allow_html=True)
        st.markdown('<div class="sw-panel">', unsafe_allow_html=True)
        st.write(f"**Active Group:** {selected_category}")
        st.write(f"**Forecast Horizon:** {len(cat_data['future_forecast_df'])} months")

        export_df = sanitize_df_for_export_and_display(cat_data["future_forecast_df"])
        st.download_button(
            label=f"Download {selected_category} Forecast CSV",
            data=export_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{selected_category.lower().replace(' ', '_')}_demand_forecast.csv",
            mime="text/csv",
            use_container_width=True,
        )
        st.markdown("<br>", unsafe_allow_html=True)
        prods_csv = sanitize_df_for_export_and_display(all_prods).to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Inventory Master CSV",
            data=prods_csv,
            file_name="retail_inventory_master.csv",
            mime="text/csv",
            use_container_width=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)


# ===========================================================================
# PAGE 8: NOTIFICATIONS
# ===========================================================================
elif active_nav == NAV_PAGES[7]:
    render_page_header(
        "Notification Center",
        "Stockout warnings, overstock alerts, and automated replenishment triggers.",
        context_label=f"{len(unread_alerts)} Unread",
    )

    if st.session_state.role in ["admin", "manager"]:
        if st.button("Run Inventory Alert Scan", type="primary"):
            new_alerts = ie.scan_and_generate_alerts()
            st.success(f"Scan complete. {len(new_alerts)} new alert(s) created.")
            st.rerun()
        st.markdown("<br>", unsafe_allow_html=True)

    alerts_df = dbm.get_notifications(unread_only=False)
    if not alerts_df.empty:
        for idx, alert in alerts_df.iterrows():
            is_read = bool(alert.get("is_read", 0))
            sev = str(alert.get("severity", "warning")).upper()
            border_col = PALETTE["border"] if is_read else (PALETTE["danger"] if sev == "CRITICAL" else PALETTE["warning"])
            st.markdown(
                f"""
                <div class="sw-panel" style="border-left: 4px solid {border_col}; margin-bottom: 10px; opacity: {'0.72' if is_read else '1'};">
                    <div style="display: flex; justify-content: space-between; align-items: center;">
                        <strong style="color: #172033; font-size: 14px;">{html.escape(str(alert.get('title', 'Alert')))}</strong>
                        <span style="font-size: 12px; color: #758195;">{html.escape(str(alert.get('created_at', '')))}</span>
                    </div>
                    <p style="margin: 6px 0 0 0; font-size: 13.5px; color: #475569;">{html.escape(str(alert.get('message', '')))}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if not is_read and st.session_state.role in ["admin", "manager"]:
                n_id = int(alert.get("id", idx))
                if st.button("Mark as Read", key=f"mark_read_{n_id}"):
                    dbm.mark_notification_read(n_id)
                    st.rerun()
    else:
        st.info("No active notifications. All inventory levels are balanced.")


# ===========================================================================
# PAGE 9: ADMIN CONSOLE
# ===========================================================================
elif active_nav == NAV_PAGES[8]:
    render_page_header(
        "Admin Console",
        "User directory, role-based access control, and runtime environment diagnostics.",
        context_label=f"Role: {str(st.session_state.role).upper()}",
    )

    if st.session_state.role != "admin":
        st.warning("Access Restricted: Only administrators can manage user roles and view system diagnostics.")
    else:
        users_df = dbm.get_all_users()
        st.markdown('<p class="sw-section-title">Registered Users</p>', unsafe_allow_html=True)
        st.dataframe(users_df, use_container_width=True, hide_index=True)

        st.markdown('<p class="sw-section-title">Modify User Role</p>', unsafe_allow_html=True)
        u1, u2 = st.columns(2)
        with u1:
            target_user = st.selectbox("Select Username", options=users_df["username"].tolist())
        with u2:
            new_role_choice = st.selectbox("Assign Role", options=["user", "manager", "admin"])

        if st.button("Update Role Permission", type="primary"):
            ok, msg = dbm.update_user_role(target_user, new_role_choice, actor_role=st.session_state.role)
            st.success(msg) if ok else st.error(msg)
            if ok:
                st.rerun()

        st.markdown('<p class="sw-section-title">System Diagnostics</p>', unsafe_allow_html=True)
        sys_info = {
            "Python Version": sys.version.split(" ")[0],
            "Database Engine": "SQLite 3 (Foreign Keys Enabled)",
            "Password Hashing": "PBKDF2-HMAC-SHA256 (260,000 iterations)",
            "Deep Learning Framework": "PyTorch CPU",
            "Machine Learning Framework": "Scikit-Learn + Statsmodels",
            "Web Framework": f"Streamlit {st.__version__}",
        }
        st.json(sys_info)
