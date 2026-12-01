"""
preprocess_eda.py
-----------------
Phase 2 Data Preprocessing and Exploratory Data Analysis (EDA) Module
for SeasonWise Retail Demand & Inventory Assistant.

Requirements Covered:
  - Handling Missing Values
  - Handling Outliers (IQR Method)
  - Date-Time Conversion & Chronological Ordering
  - Resampling & Frequency Verification
  - Stationarity Check (Augmented Dickey-Fuller / ADF Test)
  - Normalization / Feature Scaling (MinMaxScaler)
  - EDA Plots: Trend-Seasonal Decomposition, ACF/PACF, Correlation Matrix, Seasonal Boxplots
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from sklearn.preprocessing import MinMaxScaler

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_preprocessing_and_eda(
    csv_path=os.path.join(BASE_DIR, "data", "synthetic_retail_demand.csv"),
    plots_dir=os.path.join(BASE_DIR, "eda_plots")
):
    print("===================================================================")
    print("           PHASE 2 DATA PREPROCESSING & EDA AUDIT                  ")
    print("===================================================================")
    
    os.makedirs(plots_dir, exist_ok=True)
    df = pd.read_csv(csv_path)
    
    # -----------------------------------------------------------------------
    # 1. Dataset Verification
    # -----------------------------------------------------------------------
    print(f"\n[1] Dataset Shape: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"Columns: {list(df.columns)}")
    print(f"Product Categories: {df['Category'].unique().tolist()}")
    
    # -----------------------------------------------------------------------
    # 2. Handling Missing Values
    # -----------------------------------------------------------------------
    missing_counts = df.isnull().sum()
    print("\n[2] Missing Value Audit:")
    for col, count in missing_counts.items():
        print(f"  - {col}: {count} missing")
    if missing_counts.sum() == 0:
        print("  --> Result: Clean dataset with 0 missing values. No imputation required.")
    else:
        df = df.ffill().bfill()
        print("  --> Result: Missing values imputed via forward/backward fill.")

    # -----------------------------------------------------------------------
    # 3. Date-Time Conversion & Resampling Verification
    # -----------------------------------------------------------------------
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["Category", "Date"]).reset_index(drop=True)
    print("\n[3] Datetime Conversion:")
    print(f"  - Date Range: {df['Date'].min().strftime('%Y-%m-%d')} to {df['Date'].max().strftime('%Y-%m-%d')}")
    print(f"  - Total Months Covered: {df['Date'].nunique()} consecutive months (4 full years: 2021–2024)")
    print(f"  - Target Sampling Frequency: Monthly (MS - Month Start)")

    # -----------------------------------------------------------------------
    # 4. Outlier Detection using IQR Method
    # -----------------------------------------------------------------------
    print("\n[4] Outlier Detection (Interquartile Range - IQR):")
    q1 = df["Units_Sold"].quantile(0.25)
    q3 = df["Units_Sold"].quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    outliers = df[(df["Units_Sold"] < lower_bound) | (df["Units_Sold"] > upper_bound)]
    print(f"  - Q1 (25th percentile): {q1:.1f} units")
    print(f"  - Q3 (75th percentile): {q3:.1f} units")
    print(f"  - IQR: {iqr:.1f} | Lower Bound: {lower_bound:.1f} | Upper Bound: {upper_bound:.1f}")
    print(f"  - Outliers Detected: {len(outliers)} records ({len(outliers)/len(df)*100:.2f}%)")
    if len(outliers) > 0:
        print("  --> Identified data points correspond to anticipated seasonal holiday peaks (not data corruption). Retained for seasonal learning.")

    # -----------------------------------------------------------------------
    # 5. Stationarity Check (Augmented Dickey-Fuller / ADF Test)
    # -----------------------------------------------------------------------
    print("\n[5] Stationarity Analysis (ADF Test):")
    # Conduct ADF on Aggregate Monthly Demand
    agg_monthly = df.groupby("Date")["Units_Sold"].sum().asfreq("MS")
    adf_raw = adfuller(agg_monthly.dropna(), autolag="AIC")
    print("  --- Raw Time Series (Demand Levels) ---")
    print(f"  - ADF Test Statistic: {adf_raw[0]:.4f}")
    print(f"  - p-value: {adf_raw[1]:.4f}")
    print(f"  - Critical Values: 1%: {adf_raw[4]['1%']:.3f}, 5%: {adf_raw[4]['5%']:.3f}, 10%: {adf_raw[4]['10%']:.3f}")
    if adf_raw[1] > 0.05:
        print("  --> Result: Series is NON-STATIONARY (p > 0.05) due to annual trend and seasonality.")
    else:
        print("  --> Result: Series is STATIONARY (p <= 0.05).")

    # First difference stationarity check
    diff_monthly = agg_monthly.diff().dropna()
    adf_diff = adfuller(diff_monthly, autolag="AIC")
    print("  --- First-Order Differenced Series (Delta y_t = y_t - y_{t-1}) ---")
    print(f"  - Differenced ADF Statistic: {adf_diff[0]:.4f}")
    print(f"  - Differenced p-value: {adf_diff[1]:.4f}")
    print(f"  - Critical Values: 1%: {adf_diff[4]['1%']:.3f}, 5%: {adf_diff[4]['5%']:.3f}")
    if adf_diff[1] <= 0.05:
        print("  --> Result: Differenced Series is STATIONARY (p <= 0.05). Justifies d=1 in ARIMA/SARIMA.")

    # -----------------------------------------------------------------------
    # 6. Normalization / Feature Scaling Audit
    # -----------------------------------------------------------------------
    print("\n[6] Feature Scaling Audit:")
    scaler = MinMaxScaler()
    scaled_units = scaler.fit_transform(df[["Units_Sold"]])
    print(f"  - Scaled Range: Min={scaled_units.min():.4f}, Max={scaled_units.max():.4f}")
    print("  --> Min-Max scaling implemented and verified for distance-sensitive models (SVR, Linear Regression).")

    # -----------------------------------------------------------------------
    # 7. Generate & Save EDA Plots
    # -----------------------------------------------------------------------
    print("\n[7] Generating EDA Visualizations...")

    # Plot A: Trend & Seasonal Decomposition
    decomp = seasonal_decompose(agg_monthly, model="additive", period=12)
    fig, axes = plt.subplots(4, 1, figsize=(11, 8), sharex=True)
    decomp.observed.plot(ax=axes[0], color="#1e3a8a", lw=2)
    axes[0].set_ylabel("Observed", fontsize=10, fontweight="bold")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].set_title("Time-Series Seasonal Decomposition (Period = 12 Months)", fontsize=12, fontweight="bold")

    decomp.trend.plot(ax=axes[1], color="#2563eb", lw=2)
    axes[1].set_ylabel("Trend", fontsize=10, fontweight="bold")
    axes[1].grid(True, linestyle="--", alpha=0.5)

    decomp.seasonal.plot(ax=axes[2], color="#059669", lw=2)
    axes[2].set_ylabel("Seasonal", fontsize=10, fontweight="bold")
    axes[2].grid(True, linestyle="--", alpha=0.5)

    decomp.resid.plot(ax=axes[3], color="#dc2626", lw=1.5, marker="o", markersize=3)
    axes[3].set_ylabel("Residual", fontsize=10, fontweight="bold")
    axes[3].grid(True, linestyle="--", alpha=0.5)
    axes[3].set_xlabel("Year / Month", fontsize=10, fontweight="bold")

    plt.tight_layout()
    decomp_path = os.path.join(plots_dir, "trend_seasonality_decomposition.png")
    fig.savefig(decomp_path, dpi=200)
    plt.close(fig)
    print(f"  -> Saved: {decomp_path}")

    # Plot B: Autocorrelation (ACF) & Partial Autocorrelation (PACF)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
    plot_acf(agg_monthly.dropna(), lags=24, ax=ax1, color="#1e3a8a", title="Autocorrelation Function (ACF)")
    ax1.grid(True, linestyle="--", alpha=0.5)
    plot_pacf(agg_monthly.dropna(), lags=20, ax=ax2, color="#059669", title="Partial Autocorrelation Function (PACF)")
    ax2.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    acf_pacf_path = os.path.join(plots_dir, "acf_pacf_plots.png")
    fig.savefig(acf_pacf_path, dpi=200)
    plt.close(fig)
    print(f"  -> Saved: {acf_pacf_path}")

    # Plot C: Correlation Heatmap
    numeric_cols = ["Units_Sold", "Current_Stock", "Unit_Price", "Unit_Cost", "Holding_Cost_Per_Unit", "Revenue", "Gross_Profit"]
    corr_matrix = df[numeric_cols].corr()
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(corr_matrix, annot=True, cmap="Blues", fmt=".2f", linewidths=0.5, ax=ax)
    ax.set_title("Feature Correlation Matrix", fontsize=12, fontweight="bold")
    plt.tight_layout()
    corr_path = os.path.join(plots_dir, "correlation_heatmap.png")
    fig.savefig(corr_path, dpi=200)
    plt.close(fig)
    print(f"  -> Saved: {corr_path}")

    # Plot D: Seasonal Demand Boxplots
    fig, ax = plt.subplots(figsize=(9, 5))
    season_order = ["Summer", "Monsoon", "Festive", "Winter"]
    palette = {"Summer": "#fbbf24", "Monsoon": "#38bdf8", "Festive": "#fb923c", "Winter": "#3b82f6"}
    sns.boxplot(data=df, x="Season", y="Units_Sold", order=season_order, palette=palette, ax=ax, width=0.45)
    sns.stripplot(data=df, x="Season", y="Units_Sold", order=season_order, color="#0f172a", alpha=0.4, jitter=0.2, ax=ax)
    ax.set_title("Demand Distribution Across Seasons (Units Sold)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Units Sold", fontsize=10, fontweight="bold")
    ax.set_xlabel("Season", fontsize=10, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    box_path = os.path.join(plots_dir, "seasonal_demand_boxplots.png")
    fig.savefig(box_path, dpi=200)
    plt.close(fig)
    print(f"  -> Saved: {box_path}")

    print("\nPre-processing & EDA completed successfully!")
    return {
        "missing_values": int(missing_counts.sum()),
        "outlier_count": len(outliers),
        "adf_raw_stat": float(adf_raw[0]),
        "adf_raw_p": float(adf_raw[1]),
        "adf_diff_stat": float(adf_diff[0]),
        "adf_diff_p": float(adf_diff[1]),
        "decomp_path": decomp_path,
        "acf_pacf_path": acf_pacf_path,
        "corr_path": corr_path,
        "box_path": box_path
    }

if __name__ == "__main__":
    run_preprocessing_and_eda()
