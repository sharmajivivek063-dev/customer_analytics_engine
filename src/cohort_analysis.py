"""
src/cohort_analysis.py
───────────────────────
Monthly Cohort Retention Analysis

Methodology
───────────
1. Assign every customer a cohort = month of their FIRST purchase
2. For each cohort, track how many customers return in M+1, M+2, … M+N
3. Build a retention matrix: rows = cohort, cols = period offset (0, 1, 2, …)
4. Normalise by cohort size  →  retention rate (%)

Why it matters for recruiters
──────────────────────────────
Cohort analysis is the gold-standard technique for measuring product-market
fit and the effectiveness of retention campaigns. Any growth/product analyst
role will expect fluency with it.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


def build_cohort_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Construct the cohort retention matrix.

    Returns
    ───────
    counts     : absolute customer counts (cohort × period_offset)
    retention  : percentage retention     (cohort × period_offset)
    """
    # ── Step 1: assign cohort (first purchase month) ──────────────────────────
    cohort_map = (
        df.groupby("customer_id")["date"]
          .min()
          .dt.to_period("M")
          .rename("cohort")
    )
    df2 = df.join(cohort_map, on="customer_id")

    # ── Step 2: transaction period ────────────────────────────────────────────
    df2["tx_period"] = df2["date"].dt.to_period("M")

    # ── Step 3: period offset = months since cohort start ────────────────────
    df2["period_offset"] = (
        (df2["tx_period"] - df2["cohort"])
        .apply(lambda x: x.n)
    )

    # ── Step 4: unique customers per (cohort, offset) ─────────────────────────
    cohort_data = (
        df2.groupby(["cohort", "period_offset"])["customer_id"]
           .nunique()
           .reset_index(name="customers")
    )

    counts = cohort_data.pivot_table(
        index="cohort",
        columns="period_offset",
        values="customers",
    )

    # ── Step 5: retention rate ─────────────────────────────────────────────────
    cohort_sizes = counts.iloc[:, 0]           # period_offset == 0
    retention = counts.divide(cohort_sizes, axis=0).round(4) * 100

    return counts, retention


def plot_cohort_heatmap(retention: pd.DataFrame, output_dir: Path) -> None:
    """Classic cohort heatmap — annotated with retention %."""
    # Trim to first 13 months (0–12) to keep chart readable
    cols_to_show = [c for c in retention.columns if c <= 12]
    plot_data = retention[cols_to_show].copy()

    # Only show cohorts with at least 6 months of data
    plot_data = plot_data.dropna(thresh=6)

    fig, ax = plt.subplots(figsize=(18, max(6, len(plot_data) * 0.45)))

    mask = plot_data.isna()
    sns.heatmap(
        plot_data,
        mask=mask,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd_r",
        linewidths=0.5,
        linecolor="#f0f0f0",
        vmin=0,
        vmax=100,
        ax=ax,
        cbar_kws={"label": "Retention %", "shrink": 0.6},
        annot_kws={"size": 8},
    )

    ax.set_title(
        "Monthly Cohort Retention (%) — Each row = customers acquired in that month",
        fontsize=14, fontweight="bold", pad=20
    )
    ax.set_xlabel("Months Since First Purchase", fontsize=12)
    ax.set_ylabel("Acquisition Cohort", fontsize=12)
    ax.set_xticklabels([f"M+{c}" for c in cols_to_show], rotation=0, fontsize=9)
    ax.set_yticklabels(
        [str(idx) for idx in plot_data.index],
        rotation=0, fontsize=9
    )

    plt.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_dir / "cohort_retention.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("   📊  Saved: outputs/cohort_retention.png")


def plot_retention_curves(retention: pd.DataFrame, output_dir: Path) -> None:
    """Line chart: retention curves for each cohort."""
    cols = [c for c in retention.columns if c <= 12]
    fig, ax = plt.subplots(figsize=(14, 7))

    palette = sns.color_palette("coolwarm", len(retention))

    for idx, (cohort, row) in enumerate(retention[cols].iterrows()):
        values = row.dropna()
        if len(values) < 3:
            continue
        ax.plot(values.index, values.values,
                marker="o", markersize=4,
                alpha=0.7, linewidth=1.5,
                color=palette[idx],
                label=str(cohort))

    # Average retention line
    avg_retention = retention[cols].mean()
    ax.plot(avg_retention.index, avg_retention.values,
            color="black", linewidth=3, linestyle="--",
            marker="D", markersize=6, label="Average", zorder=5)

    ax.set_xlabel("Months Since First Purchase", fontsize=12)
    ax.set_ylabel("Retention Rate (%)", fontsize=12)
    ax.set_title("Cohort Retention Curves", fontsize=14, fontweight="bold")
    ax.set_xticks(cols)
    ax.set_xticklabels([f"M+{c}" for c in cols])
    ax.legend(loc="upper right", ncol=3, fontsize=8, framealpha=0.9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 105)

    plt.tight_layout()
    plt.savefig(output_dir / "cohort_curves.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("   📊  Saved: outputs/cohort_curves.png")


def run(df: pd.DataFrame, output_dir: Path = Path("outputs")) -> pd.DataFrame:
    """Full cohort pipeline — called by main.py."""
    print("\n🔁  Running Cohort Retention Analysis...")
    counts, retention = build_cohort_matrix(df)

    # Print M+1 and M+3 snapshot
    snap = retention[[0, 1, 3]].dropna().copy()
    snap.columns = ["M+0 (100%)", "M+1 Retention", "M+3 Retention"]
    print("\n   Retention Snapshot (first 5 cohorts):")
    print(snap.head(5).to_string())

    avg_m1 = retention[1].dropna().mean()
    avg_m3 = retention[3].dropna().mean() if 3 in retention.columns else float("nan")
    print(f"\n   Avg M+1 retention : {avg_m1:.1f}%")
    print(f"   Avg M+3 retention : {avg_m3:.1f}%")

    plot_cohort_heatmap(retention, output_dir)
    plot_retention_curves(retention, output_dir)

    retention.to_csv(output_dir / "cohort_retention.csv")
    print("   💾  Saved: outputs/cohort_retention.csv")
    return retention
