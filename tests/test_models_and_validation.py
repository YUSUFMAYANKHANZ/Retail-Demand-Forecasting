"""Unit tests for backend/models_engine.py and app input sanitization."""

import os
import sys
import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from backend import models_engine as me


def test_compute_metrics_handles_zero_actuals():
    m = me.compute_metrics([0, 0, 0], [10, 20, 30])
    assert m["MAPE"] == 0.0
    assert m["MAE"] == 20.0


def test_dl_training_and_prediction_shape_without_leakage():
    y_train = np.linspace(100, 200, 36)
    y_test = np.linspace(205, 240, 12)
    preds, losses = me.train_dl_model(me.LSTMForecaster, y_train, y_test, window_size=6, epochs=5)
    assert len(preds) == 12
    assert len(losses) == 5
    assert np.all(preds >= 0)


def test_recursive_ml_forecast_does_not_require_y_test():
    dates = pd.date_range("2021-01-01", periods=36, freq="MS")
    train_df = pd.DataFrame({
        "Date": dates,
        "Units_Sold": np.linspace(100, 150, 36),
        "Season": [me.MONTH_TO_SEASON[d.month] for d in dates],
    })
    X_train = me.build_ml_train_features(train_df)
    from sklearn.linear_model import LinearRegression
    lr = LinearRegression().fit(X_train, train_df["Units_Sold"].values)
    test_dates = pd.date_range("2024-01-01", periods=12, freq="MS")
    preds = me.recursive_ml_forecast(lr, train_df["Units_Sold"].values, test_dates, start_time_idx=len(train_df))
    assert len(preds) == 12
    assert np.all(preds >= 0)


def test_train_from_custom_minimal_dataframe():
    dates = pd.date_range("2023-01-01", periods=30, freq="MS")
    custom_df = pd.DataFrame({
        "Date": dates.strftime("%Y-%m-%d"),
        "Category": ["Beverages"] * 30,
        "Units_Sold": [200 + (i % 12) * 15 for i in range(30)],
    })
    artifacts = me.train_from_dataframe(custom_df, output_pkl=None)
    assert "Beverages" in artifacts
    assert artifacts["Beverages"]["best_model"] in artifacts["Beverages"]["metrics"]
    assert len(artifacts["Beverages"]["future_forecast_df"]) == 24
    assert artifacts["Beverages"]["future_forecast_df"]["Date"].iloc[0] == "2025-07-01"


def test_column_mapping_and_sku_level_forecasting():
    dates = pd.date_range("2023-01-01", periods=24, freq="MS")
    raw_df = pd.DataFrame({
        "order_date": list(dates.strftime("%Y-%m-%d")) * 2,
        "dept": ["Grocery"] * 48,
        "sku": ["SKU-A"] * 24 + ["SKU-B"] * 24,
        "qty": [100 + i * 2 for i in range(24)] + [250 + i * 3 for i in range(24)],
    })
    mapped = me.apply_column_mapping(
        raw_df,
        {"Date": "order_date", "Category": "dept", "Units_Sold": "qty", "Product": "sku"},
    )
    artifacts = me.train_from_dataframe(mapped, horizon_steps=18, group_col="Product")
    assert set(artifacts.keys()) == {"SKU-A", "SKU-B"}
    assert len(artifacts["SKU-A"]["future_forecast_df"]) == 18
