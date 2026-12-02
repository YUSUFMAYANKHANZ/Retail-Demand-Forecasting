# SeasonWise – Retail Demand Forecasting & Inventory Assistant

An end-to-end **Retail Demand Forecasting & Inventory Optimization** platform built with Python, Streamlit, Scikit-Learn, Statsmodels, PyTorch, and SQLite.

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://seasonwise-retail-forecasting.streamlit.app/)

**Live App:** [Open SeasonWise Live Dashboard](https://seasonwise-retail-forecasting.streamlit.app/)



## 1. Project Overview

**SeasonWise** helps retail planners forecast monthly category demand across seasonal cycles (**Summer**, **Monsoon**, **Festive**, **Winter**), benchmark 8 classical, ML, and deep learning forecasting models out-of-sample, and translate demand projections into actionable inventory replenishment parameters (**Safety Stock**, **Reorder Point**, **EOQ**, and **FSN velocity**).

---

## 2. Problem Statement

Retailers face recurring stockouts during peak seasonal surges (e.g., Summer beverages, Monsoon rainwear, Winter apparel) and excess holding costs during off-peak periods. Relying on static averages ignores seasonality, lead-time variability, and multi-horizon uncertainty.

---

## 3. Project Objectives

1. Benchmark classical time-series, machine learning, and PyTorch deep learning models under a strict chronological split with **zero data leakage**.
2. Automatically select the lowest-RMSE forecasting model per retail category.
3. Convert forecasts into scientific inventory policies (SS, ROP, EOQ, Target Stock).
4. Provide a secure, role-based Streamlit dashboard backed by SQLite.

---

## 4. Key Features

- **Role-Based Authentication & Security:** First-run admin setup (no hardcoded passwords), PBKDF2-HMAC-SHA256 password hashing (260,000 iterations), `admin` / `manager` / `user` RBAC, password change, and session isolation.
- **8 Forecasting Architectures:** Seasonal Naive, Moving Average (3-mo), Linear Regression, Random Forest, SARIMA, LSTM, GRU, and 1D-CNN + LSTM.
- **Multi-Horizon Forecasting:** 1, 3, 6, and 12-month projections with 95% confidence intervals.
- **Smart Inventory & EOQ Simulator:** Live Safety Stock, Reorder Point, EOQ, and shortage/overstock detection.
- **FSN Velocity & Seasonal Strategy:** Fast/Normal/Slow-moving classification using annualized demand.
- **Product, Supplier & Data Management:** Parameterized SQLite CRUD, validated CSV/Excel uploads (10 MB limit, formula-injection sanitization), and CSV exports.
- **Notification Center:** Automated low-stock and overstock alert scanning.

---

## 5. Technology Stack

- **Frontend & Charts:** Streamlit, Plotly Graph Objects, Plotly Express
- **Deep Learning:** PyTorch (CPU)
- **ML & Time-Series:** Scikit-Learn, Statsmodels
- **Data Processing:** Pandas, NumPy, OpenPyXL, Matplotlib, Seaborn
- **Database & Security:** SQLite 3 (`PRAGMA foreign_keys = ON`), `hashlib.pbkdf2_hmac`, `hmac`
- **Testing:** Pytest

---

## 6. System Architecture

```mermaid
flowchart TD
    A["Synthetic Dataset (data/synthetic_retail_demand.csv)"] --> B["ML & DL Engine (backend/models_engine.py)"]
    B --> C["Chronological Split: Train 2021-2023 | Test 2024"]
    C --> D["8 Models + Leak-Free Scaling & Recursive Lags"]
    D --> E["Best Model Selection (Min RMSE) -> models/models_and_forecasts.pkl"]
    E --> F["Streamlit Dashboard (app.py)"]
    F <--> G["Inventory Engine (backend/inventory_engine.py)"]
    F <--> H[("SQLite DB (auto-initialized on first run)")]
```

---

## 7. Dataset Description

- **File:** `data/synthetic_retail_demand.csv` (**Synthetic dataset**)
- **Coverage:** 48 consecutive months (`2021-01` to `2024-12`) across 5 retail categories:
  - `Food & Beverages`
  - `Clothing`
  - `Electronics`
  - `Sports & Outdoor`
  - `Home & Kitchen`
- **Seasons:** `Summer` (Mar–Jun), `Monsoon` (Jul–Sep), `Festive` (Oct), `Winter` (Nov–Feb).

---

## 8. Machine Learning Algorithms & Forecasting Methodology

1. **Chronological Split:** Training on `2021-01`–`2023-12` (36 months); out-of-sample testing on `2024-01`–`2024-12` (12 months).
2. **Zero Data Leakage:**
   - PyTorch `MinMaxScaler` is fit **only** on `y_train`.
   - ML regression models (`Linear Regression`, `Random Forest`) use cyclical calendar features (`sin`/`cos`), seasonal indicators, and **recursive** test-step lag predictions (`Lag_1`, `Lag_12`) without reading `y_test`.
3. **Evaluation Metrics:** RMSE, MAE, MAPE (safely handling zero actuals), and $R^2$.

---

## 9. Actual Model Evaluation Results (2024 Out-of-Sample Test Set)

Measured directly by running `python backend/models_engine.py`:

| Category | Best Model | RMSE (Units) | MAE (Units) | MAPE (%) | $R^2$ |
|---|---|---:|---:|---:|---:|
| **Clothing** | Linear Regression | 22.83 | 19.07 | 5.49% | 0.9676 |
| **Electronics** | Linear Regression | 9.18 | 6.27 | 2.49% | 0.9499 |
| **Food & Beverages** | Linear Regression | 16.42 | 11.43 | 2.46% | 0.9841 |
| **Home & Kitchen** | Linear Regression | 11.69 | 9.38 | 3.86% | 0.8966 |
| **Sports & Outdoor** | Linear Regression | 8.46 | 6.65 | 3.63% | 0.9722 |

*(Full 8-model comparison tables and DL epoch loss curves are rendered in the **ML & DL Model Studio** tab.)*

---

## 10. Inventory Optimization Formulas

- **Safety Stock ($SS$):** $SS = Z \times \sigma_d \times \sqrt{L}$
- **Reorder Point ($ROP$):** $ROP = (d_{\text{monthly}} \times L_{\text{months}}) + SS$
- **Economic Order Quantity ($EOQ$):** $EOQ = \sqrt{\frac{2DS}{H}}$
- **Target Stock Level:** $\max(ROP + 0.5 \times EOQ,\ 1.25 \times d_{\text{monthly}})$

---

## 11. Project Folder Structure

```text
season_project/
├── app.py                          # Streamlit dashboard & auth gate
├── backend/
│   ├── __init__.py
│   ├── db_manager.py               # SQLite schema, PBKDF2 auth & RBAC CRUD
│   ├── inventory_engine.py         # SS, ROP, EOQ, FSN velocity & alerts
│   └── models_engine.py            # Leak-free 8-model ML/DL training & forecasting
├── data/
│   └── synthetic_retail_demand.csv # Synthetic monthly retail dataset
├── models/
│   └── models_and_forecasts.pkl    # Pre-trained benchmark & forecast artifacts
├── scripts/
│   ├── generate_dataset.py         # Synthetic dataset generator
│   └── preprocess_eda.py           # Preprocessing, ADF test & EDA plot generator
├── notebooks/
│   └── machine_learning.ipynb      # Exploratory analysis & modeling notebook
├── eda_plots/                      # Generated EDA & comparison plots
├── tests/                          # Pytest unit & integration tests
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## 12. Installation & Execution Instructions

### 1. Create and Activate a Virtual Environment
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. (Optional) Retrain Models
```bash
python backend/models_engine.py
```

### 4. Run Automated Tests
```bash
pytest tests -v
```

### 5. Launch the Application
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser. On first launch, complete the **First-Time Administrator Setup** screen to create your admin account (or set `SEASONWISE_ADMIN_USERNAME` and `SEASONWISE_ADMIN_PASSWORD` environment variables beforehand).

---

## 13. Screenshots

Pre-generated EDA and model comparison visualizations are included in `eda_plots/`:
- `eda_plots/trend_seasonality_decomposition.png`
- `eda_plots/seasonal_demand_boxplots.png`
- `eda_plots/correlation_heatmap.png`
- `eda_plots/acf_pacf_plots.png`
- `eda_plots/actual_vs_predicted_all_models.png`

---

## 14. Security Information

- No default passwords or database files are stored in the repository.
- Passwords are hashed using **PBKDF2-HMAC-SHA256** (260,000 iterations) with a unique 16-byte cryptographic salt per user.
- All SQLite queries use parameterized placeholders (`?`) with `PRAGMA foreign_keys = ON`.
- CSV/Excel uploads enforce a 10 MB size limit and spreadsheet formula-injection sanitization.

---

## 15. Project Limitations & Future Improvements

- **Limitations:** Uses a 48-month synthetic monthly dataset; deep learning models (LSTM, GRU, CNN-LSTM) have limited training sequences (30 windows) compared to classical/linear models.
- **Future Improvements:** Support daily/weekly SKU-level granularity, automated hyperparameter tuning, and PostgreSQL backend support for multi-user deployments.

---

## 16. Author

Developed by **Yusuf** (`YUSUFMAYANKHANZ`). Licensed under the [MIT License](LICENSE).
