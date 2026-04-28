"""
src/sales_forecasting.py
─────────────────────────
Time-Series Sales Forecasting

Techniques (pure NumPy + Pandas — no external ML libraries):
─────────────────────────────────────────────────────────────
1. Daily & weekly revenue aggregation with .resample()
2. Rolling mean (7d, 30d) for trend smoothing
3. Exponential Weighted Moving Average (EWMA) for adaptive smoothing
4. Trend decomposition:  observed = trend + seasonality + residual
5. Simple linear trend projection for 90-day forecast
6. Year-over-Year comparison

These are precisely the techniques used by data analysts at
e-commerce companies (Amazon, Shopify, etc.) every week.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from pathlib import Path


# ── Aggregation helpers ───────────────────────────────────────────────────────

def daily_revenue(df: pd.DataFrame) -> pd.Series:
    return df.resample("D", on="date")["revenue"].sum()


def weekly_revenue(df: pd.DataFrame) -> pd.Series:
    return df.resample("W-MON", on="date")["revenue"].sum()


def monthly_revenue(df: pd.DataFrame) -> pd.Series:
    return df.resample("ME", on="date")["revenue"].sum()


# ── Smoothing ─────────────────────────────────────────────────────────────────

def rolling_stats(series: pd.Series,
                  windows: list[int] = [7, 30]) -> pd.DataFrame:
    """Compute rolling mean and std for multiple windows."""
    result = pd.DataFrame({"observed": series})
    for w in windows:
        result[f"rolling_{w}d_mean"] = series.rolling(w, min_periods=1).mean()
        result[f"rolling_{w}d_std"]  = series.rolling(w, min_periods=1).std()
    result["ewma_14d"] = series.ewm(span=14, adjust=False).mean()
    return result


# ── Trend decomposition ───────────────────────────────────────────────────────

def decompose_trend(monthly: pd.Series) -> pd.DataFrame:
    """
    Additive decomposition using centred moving average.
    trend     = centred MA(12)
    seasonal  = avg residual per month of year
    residual  = observed - trend - seasonal
    """
    df = pd.DataFrame({"observed": monthly.values}, index=monthly.index)

    # Trend: centred 12-month MA
    df["trend"] = (
        df["observed"]
        .rolling(window=12, center=True, min_periods=6)
        .mean()
    )

    # Seasonality: mean deviation from trend per calendar month
    df["detrended"] = df["observed"] - df["trend"]
    df["month"]     = df.index.month

    seasonal_avg = df.groupby("month")["detrended"].transform("mean")
    df["seasonal"] = seasonal_avg
    df["residual"] = df["observed"] - df["trend"].fillna(df["observed"].mean()) - df["seasonal"]

    df.drop(columns="month", inplace=True)
    return df


# ── Linear forecast ───────────────────────────────────────────────────────────

def linear_forecast(daily: pd.Series,
                    forecast_days: int = 90) -> pd.DataFrame:
    """
    Fit a linear trend on the 30-day MA, then extrapolate.

    y = β0 + β1 * t  (t in days since start)
    β solved via NumPy least-squares (np.linalg.lstsq)
    """
    # Use 30-day MA to reduce noise
    smoothed = daily.rolling(30, min_periods=1).mean().dropna()

    t = np.arange(len(smoothed)).astype(float)
    y = smoothed.values

    # Design matrix
    A = np.column_stack([np.ones_like(t), t])
    coeffs, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    β0, β1 = coeffs

    # Forecast period
    last_date  = smoothed.index[-1]
    future_t   = np.arange(len(smoothed), len(smoothed) + forecast_days)
    future_dates = pd.date_range(
        start=last_date + pd.Timedelta(days=1),
        periods=forecast_days,
        freq="D"
    )
    forecast_vals = β0 + β1 * future_t

    # Add uncertainty cone ±1 std of residuals
    residuals    = y - (β0 + β1 * t)
    residual_std = residuals.std()

    forecast_df = pd.DataFrame({
        "date":          future_dates,
        "forecast":      np.round(forecast_vals, 2),
        "upper_bound":   np.round(forecast_vals + 1.96 * residual_std, 2),
        "lower_bound":   np.round(np.maximum(forecast_vals - 1.96 * residual_std, 0), 2),
    }).set_index("date")

    return forecast_df, (β0, β1)


# ── Year-over-Year ────────────────────────────────────────────────────────────

def yoy_growth(monthly: pd.Series) -> pd.DataFrame:
    """Month-over-same-month-last-year growth rate."""
    df = monthly.to_frame(name="revenue")
    df["year"]          = df.index.year
    df["month"]         = df.index.month
    df["prev_year_rev"] = df.groupby("month")["revenue"].shift(1)
    df["yoy_growth_pct"]= ((df["revenue"] / df["prev_year_rev"] - 1) * 100).round(2)
    return df


# ── Visualisations ────────────────────────────────────────────────────────────

def plot_revenue_trend(daily: pd.Series, forecast_df: pd.DataFrame,
                       output_dir: Path) -> None:
    """Revenue trend + 90-day forecast with confidence interval."""
    stats = rolling_stats(daily)

    fig, ax = plt.subplots(figsize=(18, 7))

    # Raw daily
    ax.fill_between(stats.index, stats["observed"],
                    alpha=0.15, color="#3498db", label="Daily Revenue")
    # 30-day MA
    ax.plot(stats.index, stats["rolling_30d_mean"],
            color="#2980b9", linewidth=2, label="30-day Moving Avg")
    # 7-day MA
    ax.plot(stats.index, stats["rolling_7d_mean"],
            color="#27ae60", linewidth=1.2, alpha=0.7, label="7-day Moving Avg")

    # Forecast
    ax.plot(forecast_df.index, forecast_df["forecast"],
            color="#e74c3c", linewidth=2.5, linestyle="--", label="90-day Forecast")
    ax.fill_between(forecast_df.index,
                    forecast_df["lower_bound"],
                    forecast_df["upper_bound"],
                    alpha=0.2, color="#e74c3c", label="95% Confidence Interval")

    # Vertical line separating history from forecast
    ax.axvline(daily.index[-1], color="#7f8c8d", linestyle=":", linewidth=1.5)
    ax.text(daily.index[-1], ax.get_ylim()[1] * 0.95,
            " Forecast →", color="#7f8c8d", fontsize=10)

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    plt.xticks(rotation=30, ha="right")

    ax.set_xlabel("Date")
    ax.set_ylabel("Daily Revenue ($)")
    ax.set_title("Revenue Trend & 90-Day Linear Forecast",
                 fontsize=15, fontweight="bold")
    ax.legend(loc="upper left", fontsize=9, framealpha=0.9)
    ax.grid(True, alpha=0.3)
    ax.yaxis.set_major_formatter(
        plt.FuncFormatter(lambda x, _: f"${x:,.0f}")
    )

    plt.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_dir / "revenue_trend.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("   📊  Saved: outputs/revenue_trend.png")


def plot_decomposition(decomp: pd.DataFrame, output_dir: Path) -> None:
    """4-panel decomposition chart."""
    fig, axes = plt.subplots(4, 1, figsize=(16, 14), sharex=True)
    fig.suptitle("Monthly Revenue Decomposition\n(Trend · Seasonality · Residual)",
                 fontsize=14, fontweight="bold")

    components = [
        ("observed", "#3498db", "Observed Revenue"),
        ("trend",    "#e74c3c", "Trend"),
        ("seasonal", "#f39c12", "Seasonality"),
        ("residual", "#95a5a6", "Residual"),
    ]

    # Normalise index to timestamps for plotting
    plot_index = (decomp.index.to_timestamp()
                  if hasattr(decomp.index, "to_timestamp")
                  else decomp.index)

    for ax, (col, color, title) in zip(axes, components):
        ax.plot(plot_index, decomp[col],
                color=color, linewidth=1.8, marker="o", markersize=3)
        ax.fill_between(plot_index, decomp[col],
                        alpha=0.15, color=color)
        ax.set_ylabel(title, fontsize=10)
        ax.grid(True, alpha=0.25)
        ax.axhline(0, color="#bdc3c7", linewidth=0.8, linestyle="--")

    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.xticks(rotation=30, ha="right")

    plt.tight_layout()
    plt.savefig(output_dir / "revenue_decomposition.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("   📊  Saved: outputs/revenue_decomposition.png")


def plot_yoy(yoy: pd.DataFrame, output_dir: Path) -> None:
    """Year-over-year growth bar chart."""
    yoy_plot = yoy.dropna(subset=["yoy_growth_pct"]).copy()
    colors = ["#2ecc71" if v >= 0 else "#e74c3c" for v in yoy_plot["yoy_growth_pct"]]

    fig, ax = plt.subplots(figsize=(16, 5))
    ax.bar(range(len(yoy_plot)), yoy_plot["yoy_growth_pct"], color=colors, edgecolor="white")
    ax.axhline(0, color="black", linewidth=1)
    ax.set_xticks(range(len(yoy_plot)))
    ax.set_xticklabels(
        [str(i) for i in yoy_plot.index],
        rotation=45, ha="right", fontsize=8
    )
    ax.set_ylabel("YoY Growth (%)")
    ax.set_title("Year-over-Year Revenue Growth by Month", fontsize=13, fontweight="bold")
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(output_dir / "yoy_growth.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("   📊  Saved: outputs/yoy_growth.png")


def run(df: pd.DataFrame, output_dir: Path = Path("outputs")) -> None:
    """Full forecasting pipeline — called by main.py."""
    print("\n📈  Running Sales Forecasting & Trend Analysis...")

    daily   = daily_revenue(df)
    monthly = monthly_revenue(df)

    # Forecast
    forecast_df, (β0, β1) = linear_forecast(daily, forecast_days=90)
    trend_direction = "↑ Upward" if β1 > 0 else "↓ Downward"
    print(f"   Trend direction    : {trend_direction}  (β₁ = {β1:.2f} $/day)")
    print(f"   90-day forecast    : ${forecast_df['forecast'].sum():,.0f} total")
    print(f"   Avg daily revenue  : ${daily.mean():,.2f}")

    # Decomposition & YoY
    decomp = decompose_trend(monthly)
    yoy    = yoy_growth(monthly)

    avg_yoy = yoy["yoy_growth_pct"].dropna().mean()
    print(f"   Avg YoY growth     : {avg_yoy:+.1f}%")

    # Charts
    plot_revenue_trend(daily, forecast_df, output_dir)
    plot_decomposition(decomp, output_dir)
    plot_yoy(yoy, output_dir)

    # Save forecast CSV
    forecast_df.reset_index().to_csv(output_dir / "revenue_forecast.csv", index=False)
    print("   💾  Saved: outputs/revenue_forecast.csv")
