"""
backend/inventory_engine.py
---------------------------
Smart Inventory Optimization & Operations Engine for SeasonWise Retail AI.
Implements:
  - Safety Stock (SS) calculation using demand variance and lead time
  - Reorder Point (ROP) = (Monthly Demand * Lead Time Months) + Safety Stock
  - Economic Order Quantity (EOQ) = sqrt(2 * D * S / H)
  - Suggested Purchase Order and Target Stock Level
  - Inventory Velocity Analysis (Fast-Moving, Normal-Moving, Slow-Moving)
  - Shortage and Overstock alert generation
"""

import math
import numpy as np
import pandas as pd

try:
    from backend.db_manager import get_products_dataframe, create_notification, get_db_connection
except ImportError:
    from db_manager import get_products_dataframe, create_notification, get_db_connection


def _safe_float(value, default: float) -> float:
    """Converts value to finite float or returns default."""
    if value is None:
        return default
    try:
        f = float(value)
        return default if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return default


def _safe_int(value, default: int) -> int:
    """Converts value to int or returns default."""
    f = _safe_float(value, float(default))
    return int(round(f))


def calculate_inventory_metrics(
    forecast_demand: float = None,
    annual_demand: float = None,
    current_stock: int = 0,
    unit_price: float = None,
    unit_cost: float = 25.0,
    annual_holding_cost_per_unit: float = None,
    ordering_cost: float = 45.0,
    lead_time_days: int = None,
    lead_time_months: float = None,
    service_level: float = None,
    service_level_z: float = None,
    historical_demand_std: float = None,
    daily_demand_std: float = None,
):
    """
    Computes standard operations research inventory formulas:
      - Daily Demand (d) = Annual Demand / 365
      - Safety Stock (SS) = Z * sigma_d * sqrt(Lead Time)
      - Reorder Point (ROP) = (Lead Time Demand) + SS
      - Economic Order Quantity (EOQ) = sqrt(2 * D * S / H)
      - Inventory Health Status: CRITICAL SHORTAGE, SHORTAGE, OPTIMAL, OVERSTOCK
    """
    # 1. Resolve Lead Time (clamped to valid positive values)
    if lead_time_days is not None:
        lt_days = max(1, _safe_int(lead_time_days, 7))
        lt_months = lt_days / 30.0
    elif lead_time_months is not None:
        lt_months = max(0.05, _safe_float(lead_time_months, 7.0 / 30.0))
        lt_days = max(1, int(round(lt_months * 30.0)))
    else:
        lt_days = 7
        lt_months = 7.0 / 30.0

    # 2. Resolve Service Level & Z-Score
    resolved_service_level = _safe_float(service_level, 0.95)
    if service_level_z is not None:
        z_score = max(0.0, _safe_float(service_level_z, 1.65))
    elif service_level is not None:
        if resolved_service_level >= 0.98:
            z_score = 2.33
        elif resolved_service_level >= 0.94:
            z_score = 1.65
        else:
            z_score = 1.28
    else:
        z_score = 1.65

    # 3. Resolve Demand (Monthly vs Annual, handling zero/negative safely)
    if forecast_demand is not None:
        monthly_demand = max(0.0, _safe_float(forecast_demand, 0.0))
        annual_demand_val = monthly_demand * 12.0
    elif annual_demand is not None:
        annual_demand_val = max(0.0, _safe_float(annual_demand, 0.0))
        monthly_demand = annual_demand_val / 12.0
    else:
        monthly_demand = 300.0
        annual_demand_val = 3600.0

    daily_demand = annual_demand_val / 365.0

    # 4. Resolve Unit Cost, Price, Ordering Cost & Holding Cost
    unit_cost_val = _safe_float(unit_cost, 25.0)
    if unit_cost_val <= 0:
        unit_cost_val = 25.0

    unit_price_val = _safe_float(unit_price, unit_cost_val * 1.5)
    if unit_price_val <= 0:
        unit_price_val = unit_cost_val * 1.5

    ordering_cost_val = max(0.0, _safe_float(ordering_cost, 45.0))

    holding_cost_val = _safe_float(annual_holding_cost_per_unit, 0.0)
    if holding_cost_val <= 0:
        holding_cost_val = max(1.0, unit_cost_val * 0.20)

    # 5. Safety Stock, ROP, EOQ, Target Level
    if annual_demand_val == 0.0:
        safety_stock = 0
        reorder_point = 0
        eoq = 0
        target_stock_level = 0
    else:
        hist_std_val = _safe_float(historical_demand_std, 0.0)
        daily_std_val = _safe_float(daily_demand_std, 0.0)

        if hist_std_val > 0:
            safety_stock = int(round(z_score * hist_std_val * np.sqrt(lt_months)))
        elif daily_std_val > 0:
            safety_stock = int(round(z_score * daily_std_val * np.sqrt(lt_days)))
        else:
            default_month_std = monthly_demand * 0.25
            safety_stock = int(round(z_score * default_month_std * np.sqrt(lt_months)))

        safety_stock = max(5, safety_stock)
        lead_time_demand = monthly_demand * lt_months
        reorder_point = int(round(lead_time_demand + safety_stock))

        if ordering_cost_val > 0:
            eoq = int(round(np.sqrt((2.0 * annual_demand_val * ordering_cost_val) / holding_cost_val)))
            eoq = max(10, eoq)
        else:
            eoq = max(10, int(round(monthly_demand)))

        target_stock_level = max(
            reorder_point + int(round(eoq * 0.5)),
            int(round(monthly_demand * 1.25)),
        )

    recommended_target = target_stock_level

    # 6. Stockout & Order Calculations
    current_stock_val = max(0, _safe_int(current_stock, 0))
    if annual_demand_val == 0.0:
        if current_stock_val > 0:
            suggested_order = 0
            status = "OVERSTOCK"
            severity = "warning"
            status_msg = f"Zero forecasted demand with {current_stock_val} units in stock. Halt replenishment."
        else:
            suggested_order = 0
            status = "OPTIMAL"
            severity = "info"
            status_msg = "Zero forecasted demand and zero stock."
    elif current_stock_val < reorder_point:
        suggested_order = max(eoq, target_stock_level - current_stock_val)
        status = "CRITICAL SHORTAGE" if current_stock_val < safety_stock else "SHORTAGE"
        severity = "critical" if current_stock_val < safety_stock else "warning"
        status_msg = (
            f"Stock ({current_stock_val} units) is below Reorder Point ({reorder_point}). "
            f"Order {suggested_order} units immediately."
        )
    elif current_stock_val > int(round(target_stock_level * 1.25)):
        suggested_order = 0
        status = "OVERSTOCK"
        severity = "warning"
        status_msg = (
            f"Stock ({current_stock_val} units) exceeds target level ({target_stock_level}). "
            "Halt replenishment orders."
        )
    else:
        suggested_order = 0
        status = "OPTIMAL"
        severity = "info"
        status_msg = "Current stock level is well-balanced to satisfy upcoming seasonal demand."

    stockout_risk_units = max(0, reorder_point - current_stock_val)
    excess_units = max(0, current_stock_val - target_stock_level)
    capital_required = suggested_order * unit_cost_val
    holding_capital_tied = excess_units * unit_cost_val

    return {
        "annual_demand": int(round(annual_demand_val)),
        "monthly_demand": int(round(monthly_demand)),
        "daily_demand": round(daily_demand, 2),
        "lead_time_days": lt_days,
        "lead_time_months": round(lt_months, 2),
        "safety_stock": safety_stock,
        "reorder_point": reorder_point,
        "eoq": eoq,
        "economic_order_qty": eoq,
        "target_stock_level": target_stock_level,
        "recommended_target": recommended_target,
        "current_stock": current_stock_val,
        "suggested_order": suggested_order,
        "status": status,
        "severity": severity,
        "status_msg": status_msg,
        "stockout_risk_units": stockout_risk_units,
        "excess_units": excess_units,
        "capital_required": round(capital_required, 2),
        "holding_capital_tied": round(holding_capital_tied, 2),
        "z_score": round(z_score, 2),
        "service_level": resolved_service_level,
    }


def _compute_annualized_category_demand(sales_demand_df: pd.DataFrame) -> dict[str, float]:
    """Computes annualized (12-month average) demand per category from multi-year history."""
    if sales_demand_df is None or len(sales_demand_df) == 0:
        return {}
    df = sales_demand_df.copy()
    df["units_sold"] = pd.to_numeric(df["units_sold"], errors="coerce").fillna(0.0)
    if "year" in df.columns and df["year"].nunique() > 0:
        annual_by_cat_year = df.groupby(["category_name", "year"])["units_sold"].sum()
        return annual_by_cat_year.groupby("category_name").mean().to_dict()
    return df.groupby("category_name")["units_sold"].sum().to_dict()


def analyze_product_velocity(products_df=None, sales_demand_df=None):
    """
    Classifies products into Fast-Moving, Normal-Moving, and Slow-Moving (FSN).
    Uses annualized category demand so multi-year history is not summed as 1 year.
    """
    if products_df is None:
        products_df = get_products_dataframe()
    if sales_demand_df is None:
        conn = get_db_connection()
        try:
            sales_demand_df = pd.read_sql_query("SELECT * FROM sales_demand", conn)
        finally:
            conn.close()

    if products_df is None or len(products_df) == 0:
        return pd.DataFrame()

    cat_annual_sales = _compute_annualized_category_demand(sales_demand_df)
    velocity_results = []

    for _, row in products_df.iterrows():
        p_id = row.get("id", row.get("product_id", 0))
        p_sku = row.get("sku", "")
        p_name = row.get("product_name", row.get("name", "Product"))
        cat_name = row.get("category_name", "General")
        stock = max(0, _safe_int(row.get("current_stock", 0), 0))

        annual_units = round(float(cat_annual_sales.get(cat_name, 1200.0)), 1)
        monthly_units = max(1.0, annual_units / 12.0)
        stock_cover_months = round(stock / monthly_units, 1)

        avg_inv = max(10, stock)
        turnover_ratio = round(annual_units / avg_inv, 2)

        if turnover_ratio >= 10.0 or stock_cover_months <= 1.5:
            velocity_class = "Fast-Moving (F)"
            velocity_status = "Fast-Moving"
            color = "#059669"
            recom = "High turnover; maintain continuous buffer and prioritize supplier delivery slots."
        elif turnover_ratio >= 4.0 or stock_cover_months <= 4.0:
            velocity_class = "Normal-Moving (N)"
            velocity_status = "Moderate-Moving"
            color = "#2563eb"
            recom = "Regular steady sales; reorder using EOQ batches."
        else:
            velocity_class = "Slow-Moving (S)"
            velocity_status = "Slow-Moving"
            color = "#dc2626"
            recom = "Low turnover rate; reduce purchase order size and run clearance promotions."

        velocity_results.append({
            "product_id": p_id,
            "sku": p_sku,
            "product_name": p_name,
            "category_name": cat_name,
            "current_stock": stock,
            "annual_units_sold": int(round(annual_units)),
            "stock_cover_months": stock_cover_months,
            "turnover_ratio": turnover_ratio,
            "velocity_classification": velocity_class,
            "Velocity Status": velocity_status,
            "Color": color,
            "Action Recommendation": recom,
        })

    return pd.DataFrame(velocity_results)


def scan_and_generate_alerts(products_df=None, sales_demand_df=None):
    """Scans all products and creates alert entries in SQLite for any shortage or overstock."""
    if products_df is None:
        products_df = get_products_dataframe()
    if sales_demand_df is None:
        conn = get_db_connection()
        try:
            sales_demand_df = pd.read_sql_query("SELECT * FROM sales_demand", conn)
        finally:
            conn.close()

    if products_df is None or len(products_df) == 0:
        return []

    alerts_generated = 0
    cat_annual_sales = _compute_annualized_category_demand(sales_demand_df)

    for _, row in products_df.iterrows():
        cat_name = row.get("category_name", "")
        p_name = row.get("product_name", row.get("name", "Product"))
        ann_demand = float(cat_annual_sales.get(cat_name, 1500.0))
        metrics = calculate_inventory_metrics(
            annual_demand=ann_demand,
            current_stock=_safe_int(row.get("current_stock", 0), 0),
            unit_cost=_safe_float(row.get("unit_cost", 25.0), 25.0),
            annual_holding_cost_per_unit=_safe_float(row.get("holding_cost_annual", 10.0), 10.0),
            lead_time_days=_safe_int(row.get("lead_time_days", 7), 7),
        )
        if "SHORTAGE" in metrics["status"]:
            create_notification(
                alert_type="LOW_STOCK",
                title=f"Stock Shortage Alert: {p_name}",
                message=(
                    f"Current stock ({metrics['current_stock']}) is below Reorder Point "
                    f"({metrics['reorder_point']}). Recommended purchase: +{metrics['suggested_order']} units."
                ),
                severity=metrics["severity"],
            )
            alerts_generated += 1
        elif metrics["status"] == "OVERSTOCK":
            create_notification(
                alert_type="OVERSTOCK",
                title=f"Excess Stock Warning: {p_name}",
                message=(
                    f"Current stock ({metrics['current_stock']}) exceeds target "
                    f"({metrics['recommended_target']}) by {metrics['excess_units']} units."
                ),
                severity="warning",
            )
            alerts_generated += 1

    return list(range(alerts_generated)) if alerts_generated > 0 else []
