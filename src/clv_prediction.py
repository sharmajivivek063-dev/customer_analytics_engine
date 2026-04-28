"""
src/clv_prediction.py
──────────────────────
Customer Lifetime Value (CLV) Estimation

Two approaches implemented side-by-side:

1. Historic CLV  (simple, interpretable)
   CLV = avg_order_value × purchase_frequency × customer_lifespan

2. Predictive CLV (BG/NBD-style approximation using NumPy)
   Projects future expected purchases over a 12-month horizon
   using each customer's recency/frequency patterns.

This is the metric CFOs and growth teams actually track.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


# ── Constants ─────────────────────────────────────────────────────────────────
FORECAST_MONTHS = 12
DISCOUNT_RATE   = 0.10     # Annual, for NPV calculation
AVG_MARGIN      = 0.35     # Assumed gross margin


def historic_clv(cx: pd.DataFrame) -> pd.DataFrame:
    """
    Historic CLV per customer (uses enriched customer table).

    Formula
    ───────
    historic_clv = total_revenue  (observed)
    annualised_clv = (total_revenue / max(lifespan_days, 30)) * 365
    """
    cx = cx.copy()

    # Avoid division by zero for brand-new customers
    lifespan = np.maximum(cx["customer_lifespan_days"].fillna(0), 30)

    cx["historic_clv"]    = cx["total_revenue"].round(2)
    cx["annualised_clv"]  = (cx["total_revenue"] / lifespan * 365).round(2)

    return cx


def predictive_clv(rfm: pd.DataFrame,
                   forecast_months: int = FORECAST_MONTHS,
                   margin: float        = AVG_MARGIN,
                   discount_rate: float = DISCOUNT_RATE) -> pd.DataFrame:
    """
    Simplified predictive CLV using a recency-weighted frequency model.

    Intuition (BG/NBD approximation):
      - Customers who bought recently AND frequently are likely to buy again.
      - Customers who haven't bought in a long time are likely churned.
      - Expected purchases ≈ frequency × recency_decay_factor / period_length

    recency_decay = exp(-λ × recency_in_months)
    where λ is calibrated so 6-month inactive customers have ~50% probability
    of being "alive" (λ ≈ 0.116).

    Returns
    ───────
    rfm with added columns:
      predicted_purchases_12m, predicted_revenue_12m,
      predicted_clv_12m (margin-adjusted, NPV-discounted)
    """
    rfm = rfm.copy()

    # Convert recency from days → months
    recency_months = rfm["recency"] / 30.0

    # Calibrated decay constant (λ): 50% alive at 6 months
    λ = np.log(2) / 6.0

    # P(alive) — probability customer is still active
    p_alive = np.exp(-λ * recency_months)

    # Expected purchase rate per month = frequency / observation_period
    # Observation period estimated as (recency + frequency * avg_inter_purchase_gap)
    avg_gap_months = np.where(
        rfm["frequency"] > 1,
        recency_months / (rfm["frequency"] - 1),
        recency_months,
    )
    avg_gap_months = np.clip(avg_gap_months, 0.5, 24)   # sanity bounds

    expected_monthly_purchases = p_alive / np.maximum(avg_gap_months, 0.5)

    # Expected purchases over forecast horizon
    rfm["predicted_purchases_12m"] = np.round(
        expected_monthly_purchases * forecast_months, 2
    )

    # Expected revenue = predicted purchases × avg order value
    rfm["predicted_revenue_12m"] = np.round(
        rfm["predicted_purchases_12m"] * rfm["monetary"] / rfm["frequency"], 2
    )

    # CLV = margin-adjusted NPV of future revenue stream
    # Simplified NPV: PV = FV / (1 + r)^(T/2)  [assume cash flows mid-period]
    half_period = forecast_months / 24.0   # in years
    npv_factor  = 1 / (1 + discount_rate) ** half_period

    rfm["predicted_clv_12m"] = np.round(
        rfm["predicted_revenue_12m"] * margin * npv_factor, 2
    )

    return rfm


def clv_deciles(rfm: pd.DataFrame) -> pd.DataFrame:
    """Break CLV into deciles to show value concentration."""
    rfm_sorted = rfm.sort_values("predicted_clv_12m", ascending=False).copy()
    rfm_sorted["clv_decile"] = pd.qcut(
        rfm_sorted["predicted_clv_12m"].rank(method="first"),
        q=10,
        labels=[f"D{i}" for i in range(10, 0, -1)]
    )
    decile_summary = (
        rfm_sorted.groupby("clv_decile")
                  .agg(
                      customers        = ("customer_id",        "count"),
                      total_clv        = ("predicted_clv_12m",  "sum"),
                      avg_clv          = ("predicted_clv_12m",  "mean"),
                  )
                  .reset_index()
    )
    decile_summary["cumulative_clv_pct"] = (
        decile_summary["total_clv"].cumsum()
        / decile_summary["total_clv"].sum() * 100
    ).round(1)
    return decile_summary


# ── Visualisations ────────────────────────────────────────────────────────────

def plot_clv_distribution(rfm: pd.DataFrame, output_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Customer Lifetime Value Distribution", fontsize=15, fontweight="bold")

    # Histogram of predicted CLV
    ax = axes[0]
    clv_vals = rfm["predicted_clv_12m"].clip(upper=rfm["predicted_clv_12m"].quantile(0.99))
    ax.hist(clv_vals, bins=60, color="#3498db", edgecolor="white", alpha=0.85)
    ax.axvline(clv_vals.mean(),   color="#e74c3c", linestyle="--", linewidth=2,
               label=f"Mean: ${clv_vals.mean():.0f}")
    ax.axvline(clv_vals.median(), color="#f39c12", linestyle="--", linewidth=2,
               label=f"Median: ${clv_vals.median():.0f}")
    ax.set_xlabel("Predicted CLV (12-month, $)")
    ax.set_ylabel("Number of Customers")
    ax.set_title("CLV Distribution")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Decile waterfall
    ax = axes[1]
    dec = clv_deciles(rfm)
    colors = sns.color_palette("Blues_r", len(dec))
    bars = ax.bar(dec["clv_decile"], dec["total_clv"] / 1000, color=colors, edgecolor="white")
    ax.set_xlabel("CLV Decile (D1 = Top 10%)")
    ax.set_ylabel("Total Predicted CLV ($k)")
    ax.set_title("CLV by Customer Decile\n(Pareto Curve)")
    for bar, pct in zip(bars, dec["cumulative_clv_pct"]):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f"{pct:.0f}%", ha="center", fontsize=8, color="#2c3e50")
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_dir / "clv_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("   📊  Saved: outputs/clv_distribution.png")


def run(rfm: pd.DataFrame, cx: pd.DataFrame,
        output_dir: Path = Path("outputs")) -> pd.DataFrame:
    """Full CLV pipeline — called by main.py."""
    print("\n💰  Running CLV Prediction (12-month horizon)...")

    rfm = predictive_clv(rfm)

    total_predicted = rfm["predicted_clv_12m"].sum()
    top10_pct = (
        rfm.nlargest(int(len(rfm) * 0.10), "predicted_clv_12m")["predicted_clv_12m"].sum()
        / total_predicted * 100
    )

    print(f"   Total predicted CLV (12m)  : ${total_predicted:,.0f}")
    print(f"   Top 10% customers drive    : {top10_pct:.1f}% of future value")
    print(f"   Avg predicted CLV per cust : ${rfm['predicted_clv_12m'].mean():.2f}")

    plot_clv_distribution(rfm, output_dir)
    rfm.to_csv(output_dir / "clv_scores.csv", index=False)
    print("   💾  Saved: outputs/clv_scores.csv")
    return rfm
