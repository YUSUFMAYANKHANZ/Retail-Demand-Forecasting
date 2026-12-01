"""Unit tests for backend/inventory_engine.py."""

import os
import sys
import pandas as pd
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from backend import inventory_engine as ie


def test_inventory_metrics_standard_formulas():
    res = ie.calculate_inventory_metrics(
        forecast_demand=300,
        current_stock=100,
        unit_cost=20.0,
        annual_holding_cost_per_unit=4.0,
        ordering_cost=50.0,
        lead_time_months=1.0,
        service_level=0.95,
        historical_demand_std=50.0,
    )
    assert res["annual_demand"] == 3600
    assert res["monthly_demand"] == 300
    assert res["safety_stock"] == int(round(1.65 * 50.0 * 1.0))
    assert res["reorder_point"] == 300 + res["safety_stock"]
    assert res["eoq"] == int(round((2 * 3600 * 50.0 / 4.0) ** 0.5))
    assert "SHORTAGE" in res["status"]


def test_zero_and_invalid_inputs_handled_safely():
    res_zero = ie.calculate_inventory_metrics(forecast_demand=0, current_stock=0)
    assert res_zero["annual_demand"] == 0
    assert res_zero["safety_stock"] == 0
    assert res_zero["reorder_point"] == 0
    assert res_zero["eoq"] == 0
    assert res_zero["status"] == "OPTIMAL"

    res_neg = ie.calculate_inventory_metrics(
        forecast_demand=-50,
        current_stock=-10,
        lead_time_days=-5,
        unit_cost=-20,
    )
    assert res_neg["annual_demand"] == 0
    assert res_neg["current_stock"] == 0
    assert res_neg["lead_time_days"] == 1


def test_fsn_velocity_uses_annualized_demand_not_multiyear_sum():
    products = pd.DataFrame([
        {"id": 1, "sku": "FNB-001", "product_name": "Drinks", "category_name": "Food & Beverages", "current_stock": 350}
    ])
    # 2 years of sales, 1200 units each year -> annualized should be 1200, NOT 2400
    sales = pd.DataFrame([
        {"category_name": "Food & Beverages", "year": 2023, "units_sold": 1200},
        {"category_name": "Food & Beverages", "year": 2024, "units_sold": 1200},
    ])
    vel = ie.analyze_product_velocity(products_df=products, sales_demand_df=sales)
    assert len(vel) == 1
    assert vel.iloc[0]["annual_units_sold"] == 1200
