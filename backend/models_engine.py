"""
backend/models_engine.py
------------------------
Comprehensive Machine Learning & Deep Learning Forecasting Engine
for SeasonWise Retail Demand & Inventory Assistant.

Models Implemented:
  1. Seasonal Naive (Baseline)
  2. Moving Average (Baseline)
  3. Linear Regression (ML)
  4. Random Forest Regressor (ML)
  5. SARIMA (Time Series)
  6. LSTM (Deep Learning - PyTorch)
  7. GRU (Deep Learning - PyTorch)
  8. CNN-LSTM Hybrid (Deep Learning - PyTorch)

Key Guarantees:
  - Strict chronological train/test split (Train: 2021-2023, Test: 2024)
  - Zero data leakage: scalers fit on training data only; recursive test lags
  - Genuine MAE, RMSE, MAPE, and R² evaluation
  - Multi-Horizon Forecasting: 1, 3, 6, and 12 Months
"""

import os
import pickle
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from statsmodels.tsa.statespace.sarimax import SARIMAX

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CSV_PATH = os.path.join(BASE_DIR, "data", "synthetic_retail_demand.csv")
DEFAULT_PKL_PATH = os.path.join(BASE_DIR, "models", "models_and_forecasts.pkl")

np.random.seed(42)
torch.manual_seed(42)

MONTH_TO_SEASON = {
    1: "Winter", 2: "Winter", 3: "Summer", 4: "Summer", 5: "Summer", 6: "Summer",
    7: "Monsoon", 8: "Monsoon", 9: "Monsoon", 10: "Festive", 11: "Winter", 12: "Winter"
}

RETAIL_INTELLIGENCE = {
    "Food & Beverages": {
        "Summer": {
            "focus_action": "Increase Stock Aggressively",
            "products_to_increase": "Ice cream, cold drinks, iced tea, packaged water, fruit juices",
            "products_to_decrease": "Instant soups, hot cocoa, bulk tea bags",
            "reason": "Summer heatwave drives a 50–65% surge in impulse cold refreshment sales."
        },
        "Monsoon": {
            "focus_action": "Moderate Balanced Stock",
            "products_to_increase": "Packaged teas, coffee beans, hot instant snacks, crispy wafers",
            "products_to_decrease": "Outdoor perishable sweets, unsealed moisture-sensitive dry fruits",
            "reason": "Rainy weather shifts customer preference to hot beverages and comfort snacks."
        },
        "Winter": {
            "focus_action": "Reduce Cold Products; Increase Hot Beverages",
            "products_to_increase": "Health drink mixes, hot teas, dark chocolate, packaged soups",
            "products_to_decrease": "Ice creams, bulk cold drink cases, popsicles",
            "reason": "Chilly weather suppresses cold drink demand; warm beverages and soups peak."
        },
        "All Seasons": {
            "focus_action": "Maintain Reliable Baseline Stock",
            "products_to_increase": "Staple dairy products, fruit juices, packaged water, bakery items",
            "products_to_decrease": "Excess slow-moving flavored syrups",
            "reason": "Year-round core grocery essentials require consistent replenishment cycles."
        }
    },
    "Clothing": {
        "Summer": {
            "focus_action": "Increase Light Cotton Wear",
            "products_to_increase": "Breathable cotton t-shirts, linen shirts, summer shorts, hats",
            "products_to_decrease": "Thermal wear, woolens, heavy denim jackets",
            "reason": "Shoppers seek lightweight, sweat-absorbent everyday casual attire."
        },
        "Monsoon": {
            "focus_action": "Stock Quick-Dry & Rain Wear",
            "products_to_increase": "Rain ponchos, water-resistant windbreakers, quick-dry synthetic wear",
            "products_to_decrease": "Delicate silks, heavy woolen fabrics prone to moisture damage",
            "reason": "Customers need weather-resistant apparel that dries rapidly indoors."
        },
        "Winter": {
            "focus_action": "Increase Sweaters & Winter Jackets",
            "products_to_increase": "Woolen sweaters, padded jackets, thermal innerwear, mufflers, gloves",
            "products_to_decrease": "Sleeveless tees, swim trunks, light linen wear",
            "reason": "Winter brings the highest gross margin period for woolens, thermal jackets, and coats."
        },
        "All Seasons": {
            "focus_action": "Maintain Core Wardrobe Essentials",
            "products_to_increase": "Jeans, formal shirts, innerwear, comfortable activewear",
            "products_to_decrease": "Outdated seasonal colors",
            "reason": "Baseline apparel sustains steady monthly turnover across all months."
        }
    },
    "Electronics": {
        "Summer": {
            "focus_action": "Stock Cooling Appliances Heavily",
            "products_to_increase": "Air conditioners, personal room coolers, mini-refrigerators, desk fans",
            "products_to_decrease": "Water geysers, room heaters",
            "reason": "High ambient temperatures create non-negotiable demand for cooling solutions."
        },
        "Monsoon": {
            "focus_action": "Promote Weatherproof & Indoor Gadgets",
            "products_to_increase": "Dehumidifiers, waterproof bluetooth speakers, surge-protected power strips",
            "products_to_decrease": "Outdoor speakers, non-water-resistant gadgets",
            "reason": "Power fluctuations and indoor leisure drive demand for protective and entertainment tech."
        },
        "Winter": {
            "focus_action": "Stock Heating Appliances",
            "products_to_increase": "Water geysers, radiant room heaters, electric kettles, heated blankets",
            "products_to_decrease": "Air coolers, large fan inventory",
            "reason": "Cold mornings and nights make water heaters and room warming appliances high priority."
        },
        "All Seasons": {
            "focus_action": "Maintain Tech & Entertainment Inventory",
            "products_to_increase": "Smartphones, chargers, power banks, 4K Smart TVs, laptop accessories",
            "products_to_decrease": "Older generation accessories",
            "reason": "Consumer electronics and mobile accessories maintain year-round high turnover."
        }
    },
    "Sports & Outdoor": {
        "Summer": {
            "focus_action": "Increase Outdoor & Fitness Equipment",
            "products_to_increase": "Swimming gear, badminton sets, hiking backpacks, hydration flasks",
            "products_to_decrease": "Heavy indoor gym accessories, thermal outdoor gear",
            "reason": "Summer vacations encourage family outdoor recreation, swimming, and sports training."
        },
        "Monsoon": {
            "focus_action": "Stock Umbrellas, Raincoats & Waterproof Gear",
            "products_to_increase": "Sturdy umbrellas, full-length raincoats, waterproof boot covers, dry bags",
            "products_to_decrease": "Leather sports shoes, open outdoor cricket sets",
            "reason": "Essential monsoon protection items see their annual single highest sales window."
        },
        "Winter": {
            "focus_action": "Transition to Fitness & Adventure Gear",
            "products_to_increase": "Jogging tracksuits, trail running shoes, insulated flasks, camping tents",
            "products_to_decrease": "Swimwear, water toys, raincoats",
            "reason": "Pleasant morning temperatures boost jogging and winter weekend camping trips."
        },
        "All Seasons": {
            "focus_action": "Sustain Everyday Fitness Gear",
            "products_to_increase": "Resistance bands, yoga mats, running socks, gym duffel bags",
            "products_to_decrease": "Niche single-season items",
            "reason": "Health and home workout products remain consistent through the calendar year."
        }
    },
    "Home & Kitchen": {
        "Summer": {
            "focus_action": "Stock Beverage & Cold Storage Kitchenware",
            "products_to_increase": "Water purifiers, glass pitchers, blender/smoothie makers, ice trays",
            "products_to_decrease": "Heavy cast-iron soup pots, fondue sets",
            "reason": "Hydration and cold beverage prep dominate household kitchen routines."
        },
        "Monsoon": {
            "focus_action": "Prioritize Moisture-Proof Storage",
            "products_to_increase": "Airtight storage jars, electric snack fryers, anti-microbial kitchen cloths",
            "products_to_decrease": "Wooden cutting boards, unsealed spice containers",
            "reason": "High humidity requires airtight sealing to prevent food spoilage and pest issues."
        },
        "Winter": {
            "focus_action": "Promote Baking & Hot Cooking Appliances",
            "products_to_increase": "Electric soup makers, slow cookers, insulated casseroles, hot tea kettles",
            "products_to_decrease": "Plastic drink dispensers, large ice makers",
            "reason": "Comfort dining and warm food retention are top consumer priorities."
        },
        "All Seasons": {
            "focus_action": "Maintain Essential Kitchen & Tableware",
            "products_to_increase": "Non-stick cookware, dining cutlery, food prep knives, cleaning tools",
            "products_to_decrease": "Slow-moving specialty cookers",
            "reason": "Basic culinary tools represent recurring replacement purchases throughout the year."
        }
    }
}


# ---------------------------------------------------------------------------
# PyTorch Deep Learning Architectures
# ---------------------------------------------------------------------------
class LSTMForecaster(nn.Module):
    """Multi-layer LSTM for sequential demand forecasting."""
    def __init__(self, input_dim=1, hidden_dim=32, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=num_layers, batch_first=True, dropout=0.1)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


class GRUForecaster(nn.Module):
    """Multi-layer GRU for recurrent sequence modeling."""
    def __init__(self, input_dim=1, hidden_dim=32, num_layers=2):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers=num_layers, batch_first=True, dropout=0.1)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        out, _ = self.gru(x)
        return self.fc(out[:, -1, :])


class CNNLSTMForecaster(nn.Module):
    """Hybrid 1D-CNN + LSTM network extracting local temporal features and sequential context."""
    def __init__(self, in_channels=1, cnn_out=16, lstm_hidden=32):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels=in_channels, out_channels=cnn_out, kernel_size=2, padding=1)
        self.relu = nn.ReLU()
        self.lstm = nn.LSTM(input_size=cnn_out, hidden_size=lstm_hidden, num_layers=1, batch_first=True)
        self.fc = nn.Linear(lstm_hidden, 1)

    def forward(self, x):
        x_conv = x.permute(0, 2, 1)
        c_out = self.relu(self.conv1(x_conv))
        l_in = c_out.permute(0, 2, 1)
        l_out, _ = self.lstm(l_in)
        return self.fc(l_out[:, -1, :])


# ---------------------------------------------------------------------------
# Evaluation Metrics
# ---------------------------------------------------------------------------
def compute_metrics(y_true, y_pred):
    """Calculates RMSE, MAE, MAPE (handling zero actuals safely), and R²."""
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    non_zero = y_true != 0
    if np.any(non_zero):
        mape = float(np.mean(np.abs((y_true[non_zero] - y_pred[non_zero]) / y_true[non_zero])) * 100.0)
    else:
        mape = 0.0
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) > 1 else 0.0
    return {
        "RMSE": round(rmse, 2),
        "MAE": round(mae, 2),
        "MAPE": round(mape, 2),
        "R2": round(r2, 4),
    }


# ---------------------------------------------------------------------------
# Sequence Preparation & Leak-Free DL Training
# ---------------------------------------------------------------------------
def create_sequences(series, window_size=6):
    """Creates rolling (X, y) sliding window sequences."""
    X, y = [], []
    for i in range(len(series) - window_size):
        X.append(series[i : i + window_size])
        y.append(series[i + window_size])
    return np.array(X), np.array(y)


def train_dl_model(model_cls, y_train, y_test, window_size=6, epochs=70, lr=0.01):
    """Trains a PyTorch DL model with MinMaxScaler fit ONLY on y_train (zero leakage)."""
    y_train_arr = np.asarray(y_train, dtype=float)
    scaler = MinMaxScaler(feature_range=(0, 1))
    train_scaled = scaler.fit_transform(y_train_arr.reshape(-1, 1)).flatten()

    X_train_seq, y_train_seq = create_sequences(train_scaled, window_size=window_size)
    if len(X_train_seq) == 0:
        return np.repeat(np.mean(y_train_arr), len(y_test)), [0.0]

    X_train_t = torch.tensor(X_train_seq, dtype=torch.float32).unsqueeze(-1)
    y_train_t = torch.tensor(y_train_seq, dtype=torch.float32).unsqueeze(-1)

    dataset = TensorDataset(X_train_t, y_train_t)
    loader = DataLoader(dataset, batch_size=4, shuffle=True)

    torch.manual_seed(42)
    model = model_cls()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.MSELoss()

    loss_history = []
    model.train()
    for _ in range(epochs):
        epoch_losses = []
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            pred = model(batch_x)
            loss = criterion(pred, batch_y)
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.item())
        loss_history.append(round(float(np.mean(epoch_losses)), 5))

    # Autoregressive multi-step forecasting over the test horizon
    model.eval()
    test_preds_scaled = []
    current_window = list(train_scaled[-window_size:])

    with torch.no_grad():
        for _ in range(len(y_test)):
            inp = torch.tensor([current_window], dtype=torch.float32).unsqueeze(-1)
            pred_scaled_val = model(inp).item()
            test_preds_scaled.append(pred_scaled_val)
            current_window.pop(0)
            current_window.append(pred_scaled_val)

    test_preds = scaler.inverse_transform(np.array(test_preds_scaled).reshape(-1, 1)).flatten()
    test_preds = np.maximum(test_preds, 0.0).round(1)
    return test_preds, loss_history


# ---------------------------------------------------------------------------
# Leak-Free ML Feature Builder & Recursive Test Forecaster
# ---------------------------------------------------------------------------
FEATURE_COLS = [
    "Time_Index", "Month_Sin", "Month_Cos", "Lag_1", "Lag_12",
    "Season_Summer", "Season_Monsoon", "Season_Winter", "Season_Festive"
]


def build_ml_train_features(train_df):
    """Builds trend, cyclical calendar features, and lag features strictly from training data."""
    df = train_df.copy().reset_index(drop=True)
    df["Time_Index"] = np.arange(len(df))
    df["Month"] = df["Date"].dt.month
    df["Month_Sin"] = np.sin(2 * np.pi * df["Month"] / 12)
    df["Month_Cos"] = np.cos(2 * np.pi * df["Month"] / 12)
    series_mean = float(df["Units_Sold"].mean()) if len(df) > 0 else 0.0
    df["Lag_1"] = df["Units_Sold"].shift(1).bfill().fillna(series_mean)
    df["Lag_12"] = df["Units_Sold"].shift(12).bfill().fillna(series_mean)
    for s in ["Summer", "Monsoon", "Winter", "Festive"]:
        df[f"Season_{s}"] = (df["Season"] == s).astype(int)
    return df[FEATURE_COLS].values


def recursive_ml_forecast(model, y_train, test_dates, start_time_idx, scaler=None):
    """Generates multi-step ML test predictions recursively without reading y_test."""
    history = list(np.asarray(y_train, dtype=float))
    preds = []
    for step, dt in enumerate(pd.to_datetime(test_dates)):
        m = int(dt.month)
        season = MONTH_TO_SEASON[m]
        lag_1 = history[-1]
        lag_12 = history[-12] if len(history) >= 12 else history[0]
        row = np.array([[
            start_time_idx + step,
            np.sin(2 * np.pi * m / 12),
            np.cos(2 * np.pi * m / 12),
            lag_1,
            lag_12,
            1 if season == "Summer" else 0,
            1 if season == "Monsoon" else 0,
            1 if season == "Winter" else 0,
            1 if season == "Festive" else 0,
        ]], dtype=float)
        if scaler is not None:
            row = scaler.transform(row)
        yhat = float(max(0.0, model.predict(row)[0]))
        preds.append(round(yhat, 1))
        history.append(yhat)
    return np.array(preds)


# ---------------------------------------------------------------------------
# Multi-Horizon Future Forecasting
# ---------------------------------------------------------------------------
def generate_multi_horizon_forecast(full_series, last_date=None, steps=12):
    """Generates forecasts across 1, 3, 6, and 12 month horizons with 95% confidence intervals."""
    full_series = np.asarray(full_series, dtype=float)
    try:
        model = SARIMAX(
            full_series,
            order=(1, 1, 1),
            seasonal_order=(1, 1, 0, 12),
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        fit = model.fit(disp=False, maxiter=200)
        fcst_res = fit.get_forecast(steps=steps)
        pred_mean = np.maximum(fcst_res.predicted_mean, 0).round().astype(int)
        conf_int = np.asarray(fcst_res.conf_int(alpha=0.05))
        lower = np.maximum(conf_int[:, 0], 0).round().astype(int)
        upper = np.maximum(conf_int[:, 1], 0).round().astype(int)
    except Exception:
        base = float(np.mean(full_series[-12:])) if len(full_series) > 0 else 100.0
        pred_mean = np.array([int(round(base))] * steps)
        lower = np.array([int(round(base * 0.85))] * steps)
        upper = np.array([int(round(base * 1.15))] * steps)

    if last_date is not None:
        start_dt = pd.to_datetime(last_date) + pd.DateOffset(months=1)
    else:
        start_dt = pd.Timestamp("2025-01-01")
    future_dates = pd.date_range(start=start_dt, periods=steps, freq="MS")

    rows = []
    for i, dt in enumerate(future_dates):
        m = dt.month
        rows.append({
            "Date": dt.strftime("%Y-%m-%d"),
            "Month_Number": m,
            "Month_Name": dt.strftime("%B"),
            "Season": MONTH_TO_SEASON[m],
            "Predicted_Demand": int(pred_mean[i]),
            "Lower_Bound": int(lower[i]),
            "Upper_Bound": int(upper[i]),
            "Recommended_Stock": int(round(pred_mean[i] * 1.10)),
            "Benchmark_Current_Stock": int(round(pred_mean[i] * 0.80)),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Dataset Normalization & Core Engine: Training & Benchmarking all 8 Models
# ---------------------------------------------------------------------------
def apply_column_mapping(raw_df: pd.DataFrame, column_map: dict[str, str]) -> pd.DataFrame:
    """Renames user-selected columns to standard SeasonWise schema names."""
    df = raw_df.copy()
    rename_dict = {
        src: dst
        for dst, src in column_map.items()
        if src and src in df.columns and src != dst
    }
    return df.rename(columns=rename_dict)


def prepare_forecasting_dataframe(
    raw_df: pd.DataFrame,
    group_col: str = "Category",
    top_n_groups: int = 10,
) -> pd.DataFrame:
    """
    Normalizes any uploaded or local retail DataFrame into monthly series grouped by
    `group_col` ('Category' or 'Product').
    """
    required = {"Date", group_col, "Units_Sold"}
    missing = required - set(raw_df.columns)
    if missing:
        raise ValueError(f"Missing required column(s): {', '.join(sorted(missing))}")

    df = raw_df.copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date", group_col]).copy()
    df[group_col] = df[group_col].astype(str).str.strip()
    df["Units_Sold"] = pd.to_numeric(df["Units_Sold"], errors="coerce")
    if df["Units_Sold"].isna().all():
        raise ValueError("Column 'Units_Sold' contains no valid numeric values.")
    df["Units_Sold"] = df["Units_Sold"].fillna(df["Units_Sold"].median()).clip(lower=0)

    if group_col == "Product":
        top_names = df.groupby(group_col)["Units_Sold"].sum().nlargest(top_n_groups).index.tolist()
        df = df[df[group_col].isin(top_names)].copy()

    # Resample/aggregate to Month-Start so daily/weekly datasets work automatically
    df["Date"] = df["Date"].dt.to_period("M").dt.to_timestamp()
    agg_dict = {"Units_Sold": "sum"}
    for col, default_val in [
        ("Unit_Price", 40.0),
        ("Unit_Cost", 25.0),
        ("Holding_Cost_Per_Unit", 2.0),
        ("Current_Stock", 150.0),
    ]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(default_val)
            agg_dict[col] = "mean"
        else:
            df[col] = default_val
            agg_dict[col] = "mean"

    monthly = df.groupby([group_col, "Date"], as_index=False).agg(agg_dict)
    monthly["Month"] = monthly["Date"].dt.month
    monthly["Month_Name"] = monthly["Date"].dt.strftime("%B")
    monthly["Season"] = monthly["Month"].map(MONTH_TO_SEASON)
    return monthly.sort_values([group_col, "Date"]).reset_index(drop=True)


def train_from_dataframe(
    raw_df: pd.DataFrame,
    output_pkl: str = None,
    horizon_steps: int = 24,
    group_col: str = "Category",
) -> dict:
    """Trains and benchmarks all 8 models chronologically on any normalized DataFrame."""
    df = prepare_forecasting_dataframe(raw_df, group_col=group_col)
    groups = sorted(df[group_col].unique().tolist())
    all_artifacts = {}

    for cat in groups:
        cat_df = df[df[group_col] == cat].copy().sort_values("Date").reset_index(drop=True)
        if len(cat_df) < 8:
            continue

        # Dynamic Chronological Split (last 12 months if >= 24 months, else last 20%)
        n_test = 12 if len(cat_df) >= 24 else max(2, int(round(len(cat_df) * 0.2)))
        train_df = cat_df.iloc[:-n_test].copy().reset_index(drop=True)
        test_df = cat_df.iloc[-n_test:].copy().reset_index(drop=True)

        y_train = train_df["Units_Sold"].values.astype(float)
        y_test = test_df["Units_Sold"].values.astype(float)
        n_test = len(y_test)

        predictions = {}
        metrics = {}
        dl_loss_curves = {}

        # 1. Seasonal Naive Baseline
        seasonal_naive_preds = y_train[-n_test:] if len(y_train) >= n_test else np.resize(y_train, n_test)
        predictions["Seasonal Naive"] = np.round(seasonal_naive_preds, 1)
        metrics["Seasonal Naive"] = compute_metrics(y_test, predictions["Seasonal Naive"])

        # 2. Moving Average Baseline (3-month recursive)
        hist_buffer = list(y_train)
        ma_preds = []
        for _ in range(n_test):
            val = float(np.mean(hist_buffer[-3:]))
            ma_preds.append(val)
            hist_buffer.append(val)
        predictions["Moving Average"] = np.round(np.array(ma_preds), 1)
        metrics["Moving Average"] = compute_metrics(y_test, predictions["Moving Average"])

        # ML Feature Setup (fit strictly on train_df, recursive forecast on test_df)
        X_train = build_ml_train_features(train_df)
        scaler_X = MinMaxScaler()
        X_train_scaled = scaler_X.fit_transform(X_train)

        # 3. Linear Regression
        lr = LinearRegression()
        lr.fit(X_train_scaled, y_train)
        predictions["Linear Regression"] = recursive_ml_forecast(
            lr, y_train, test_df["Date"], start_time_idx=len(train_df), scaler=scaler_X
        )
        metrics["Linear Regression"] = compute_metrics(y_test, predictions["Linear Regression"])

        # 4. Random Forest Regressor
        rf = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42)
        rf.fit(X_train, y_train)
        predictions["Random Forest"] = recursive_ml_forecast(
            rf, y_train, test_df["Date"], start_time_idx=len(train_df), scaler=None
        )
        metrics["Random Forest"] = compute_metrics(y_test, predictions["Random Forest"])

        # 5. SARIMA
        try:
            sarima = SARIMAX(
                y_train,
                order=(1, 1, 1),
                seasonal_order=(1, 1, 0, 12),
                enforce_stationarity=False,
                enforce_invertibility=False,
            ).fit(disp=False, maxiter=200)
            sarima_preds = np.round(np.maximum(sarima.forecast(steps=n_test), 0.0), 1)
        except Exception:
            sarima_preds = np.round(np.repeat(np.mean(y_train), n_test), 1)
        predictions["SARIMA"] = sarima_preds
        metrics["SARIMA"] = compute_metrics(y_test, sarima_preds)

        # 6. LSTM (Deep Learning)
        lstm_preds, lstm_loss = train_dl_model(LSTMForecaster, y_train, y_test, window_size=6, epochs=70)
        predictions["LSTM"] = lstm_preds
        metrics["LSTM"] = compute_metrics(y_test, lstm_preds)
        dl_loss_curves["LSTM"] = lstm_loss

        # 7. GRU (Deep Learning)
        gru_preds, gru_loss = train_dl_model(GRUForecaster, y_train, y_test, window_size=6, epochs=70)
        predictions["GRU"] = gru_preds
        metrics["GRU"] = compute_metrics(y_test, gru_preds)
        dl_loss_curves["GRU"] = gru_loss

        # 8. CNN-LSTM Hybrid (Deep Learning)
        cnn_lstm_preds, cnn_loss = train_dl_model(CNNLSTMForecaster, y_train, y_test, window_size=6, epochs=70)
        predictions["CNN-LSTM"] = cnn_lstm_preds
        metrics["CNN-LSTM"] = compute_metrics(y_test, cnn_lstm_preds)
        dl_loss_curves["CNN-LSTM"] = cnn_loss

        best_model_name = min(metrics, key=lambda m: metrics[m]["RMSE"])
        future_forecast_df = generate_multi_horizon_forecast(
            cat_df["Units_Sold"].values, last_date=cat_df["Date"].max(), steps=horizon_steps
        )

        all_artifacts[cat] = {
            "category_name": cat,
            "unit_price": round(float(cat_df["Unit_Price"].iloc[-1]), 2),
            "unit_cost": round(float(cat_df["Unit_Cost"].iloc[-1]), 2),
            "holding_cost_per_unit": round(float(cat_df["Holding_Cost_Per_Unit"].iloc[-1]), 2),
            "historical_df": cat_df[["Date", "Month", "Month_Name", "Season", "Units_Sold", "Current_Stock"]],
            "test_actuals": y_test,
            "test_dates": test_df["Date"].dt.strftime("%b %Y").values,
            "predictions": predictions,
            "metrics": metrics,
            "dl_loss_curves": dl_loss_curves,
            "best_model": best_model_name,
            "future_forecast_df": future_forecast_df,
            "intelligence": RETAIL_INTELLIGENCE.get(cat, {}),
        }

    if not all_artifacts:
        raise ValueError("No category had at least 8 monthly data points for forecasting.")

    if output_pkl:
        os.makedirs(os.path.dirname(output_pkl), exist_ok=True)
        with open(output_pkl, "wb") as f:
            pickle.dump(all_artifacts, f)
    return all_artifacts


def train_and_benchmark_models(csv_path=DEFAULT_CSV_PATH, output_pkl=DEFAULT_PKL_PATH):
    """Loads a CSV dataset, trains and benchmarks all 8 models, and saves artifacts."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found at {csv_path}")
    raw_df = pd.read_csv(csv_path)
    return train_from_dataframe(raw_df, output_pkl=output_pkl)


def train_and_save_all():
    """Convenience entry point used by app.py to retrain and persist all models."""
    return train_and_benchmark_models()


if __name__ == "__main__":
    artifacts = train_and_benchmark_models()
    for cat, data in artifacts.items():
        print(f"\n[{cat}] Best Model: {data['best_model']} (RMSE={data['metrics'][data['best_model']]['RMSE']})")
        print(pd.DataFrame(data["metrics"]).T[["RMSE", "MAE", "MAPE", "R2"]].to_string())
