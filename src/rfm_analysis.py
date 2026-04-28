"""
src/rfm_analysis.py
────────────────────
RFM (Recency · Frequency · Monetary) Segmentation

Methodology
───────────
1. Compute R / F / M raw values per customer
2. Score each metric 1–5 using quintile binning (pd.qcut)
3. Concatenate scores → 3-digit RFM code (e.g. "555" = Champion)
4. Map codes to human-readable segments

Segments (standard RFM taxonomy)
──────────────────────────────────
  Champions          555, 554, 544, 545, 454, 455, 445
  Loyal Customers    543, 444, 435, 355, 354, 345, 344, 335
  Potential Loyalists 512, 511, 422, 421, 412, 411, 311
  New Customers      512, 511, 422, 421, 412, 411, 311
  At Risk            255, 254, 245, 244, 253, 252, 243, 242, 235, 234, 225, 224
  Lost               155, 154, 145, 144, 214, 215, 115, 114, 113
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


# ── Segment mapping: RFM combined score (R+F+M, 3–15) → label ─────────────────
def _segment_label(row: pd.Series) -> str:
    r, f, m = row["r_score"], row["f_score"], row["m_score"]
    total = r + f + m

    if r >= 4 and f >= 4 and m >= 4:
        return "Champions"
    elif r >= 3 and f >= 3 and m >= 3:
        return "Loyal Customers"
    elif r >= 4 and f <= 2:
        return "New Customers"
    elif r >= 3 and f <= 3:
        return "Potential Loyalists"
    elif r <= 2 and f >= 3 and m >= 3:
        return "At Risk"
    elif r <= 2 and f <= 2 and m >= 3:
        return "Cant Lose Them"
    elif r <= 2 and f <= 2 and m <= 2:
        return "Lost"
    else:
        return "Hibernating"


def compute_rfm(df: pd.DataFrame, snapshot_date: pd.Timestamp | None = None) -> pd.DataFrame:
    """
    Compute R, F, M values and scores for every customer.

    Parameters
    ──────────
    df            : clean transaction DataFrame (from preprocessing.run)
    snapshot_date : reference date for recency calculation
                    defaults to max(date) + 1 day

    Returns
    ───────
    rfm : DataFrame indexed by customer_id with columns
          [recency, frequency, monetary, r_score, f_score, m_score,
           rfm_code, rfm_segment, rfm_total_score]
    """
    if snapshot_date is None:
        snapshot_date = df["date"].max() + pd.Timedelta(days=1)

    # ── Raw RFM values ─────────────────────────────────────────────────────────
    rfm = (
        df.groupby("customer_id")
          .agg(
              recency   = ("date",           lambda x: (snapshot_date - x.max()).days),
              frequency = ("transaction_id", "count"),
              monetary  = ("revenue",        "sum"),
          )
          .reset_index()
    )

    # ── Quintile scoring (1=worst, 5=best) ────────────────────────────────────
    # Recency: LOWER is BETTER  → reverse labels
    rfm["r_score"] = pd.qcut(rfm["recency"],  q=5, labels=[5, 4, 3, 2, 1]).astype(int)
    rfm["f_score"] = pd.qcut(rfm["frequency"].rank(method="first"), q=5,
                              labels=[1, 2, 3, 4, 5]).astype(int)
    rfm["m_score"] = pd.qcut(rfm["monetary"],  q=5, labels=[1, 2, 3, 4, 5]).astype(int)

    # ── Composite code & segment ───────────────────────────────────────────────
    rfm["rfm_code"]        = (rfm["r_score"].astype(str)
                               + rfm["f_score"].astype(str)
                               + rfm["m_score"].astype(str))
    rfm["rfm_segment"]     = rfm.apply(_segment_label, axis=1)
    rfm["rfm_total_score"] = rfm[["r_score", "f_score", "m_score"]].sum(axis=1)

    return rfm


def segment_summary(rfm: pd.DataFrame) -> pd.DataFrame:
    """Aggregate stats per segment — ready for executive reporting."""
    summary = (
        rfm.groupby("rfm_segment")
           .agg(
               customers    = ("customer_id",    "count"),
               avg_recency  = ("recency",         "mean"),
               avg_frequency= ("frequency",       "mean"),
               avg_monetary = ("monetary",         "mean"),
               total_revenue= ("monetary",         "sum"),
           )
           .reset_index()
    )
    summary["pct_customers"] = (summary["customers"] / summary["customers"].sum() * 100).round(1)
    summary["pct_revenue"]   = (summary["total_revenue"] / summary["total_revenue"].sum() * 100).round(1)

    # Round floats
    for col in ["avg_recency", "avg_frequency", "avg_monetary", "total_revenue"]:
        summary[col] = summary[col].round(2)

    return summary.sort_values("total_revenue", ascending=False).reset_index(drop=True)


# ── Visualisations ────────────────────────────────────────────────────────────

def plot_rfm_segments(rfm: pd.DataFrame, output_dir: Path) -> None:
    """Bar chart: customer count and revenue share by segment."""
    summary = segment_summary(rfm)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("RFM Customer Segmentation", fontsize=16, fontweight="bold", y=1.02)

    palette = sns.color_palette("RdYlGn", len(summary))

    # Customer count
    ax = axes[0]
    bars = ax.barh(summary["rfm_segment"], summary["customers"], color=palette)
    ax.set_xlabel("Number of Customers")
    ax.set_title("Customers per Segment")
    for bar, val in zip(bars, summary["customers"]):
        ax.text(bar.get_width() + 10, bar.get_y() + bar.get_height() / 2,
                f"{val:,}", va="center", fontsize=9)
    ax.invert_yaxis()

    # Revenue share
    ax = axes[1]
    wedges, texts, autotexts = ax.pie(
        summary["pct_revenue"],
        labels=summary["rfm_segment"],
        autopct="%1.1f%%",
        colors=palette,
        startangle=140,
        pctdistance=0.8,
    )
    ax.set_title("Revenue Share by Segment")

    plt.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_dir / "rfm_segments.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("   📊  Saved: outputs/rfm_segments.png")


def plot_rfm_scatter(rfm: pd.DataFrame, output_dir: Path) -> None:
    """Scatter: Frequency vs Recency, bubble = Monetary."""
    fig, ax = plt.subplots(figsize=(12, 8))

    segment_colors = {
        "Champions":          "#2ecc71",
        "Loyal Customers":    "#27ae60",
        "Potential Loyalists":"#f39c12",
        "New Customers":      "#3498db",
        "At Risk":            "#e67e22",
        "Cant Lose Them":     "#e74c3c",
        "Hibernating":        "#95a5a6",
        "Lost":               "#7f8c8d",
    }

    for seg, group in rfm.groupby("rfm_segment"):
        ax.scatter(
            group["recency"], group["frequency"],
            s=np.sqrt(group["monetary"]) * 2,
            alpha=0.5,
            color=segment_colors.get(seg, "#bdc3c7"),
            label=seg,
            edgecolors="white",
            linewidths=0.4,
        )

    ax.set_xlabel("Recency (days since last purchase)", fontsize=12)
    ax.set_ylabel("Frequency (# orders)", fontsize=12)
    ax.set_title("RFM Scatter — Bubble size ∝ Monetary Value", fontsize=14, fontweight="bold")
    ax.legend(loc="upper right", framealpha=0.9, fontsize=9)
    ax.invert_xaxis()   # recent = right
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / "rfm_scatter.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("   📊  Saved: outputs/rfm_scatter.png")


def run(df: pd.DataFrame, output_dir: Path = Path("outputs")) -> pd.DataFrame:
    """Full RFM pipeline — called by main.py."""
    print("\n🏅  Running RFM Segmentation...")
    rfm = compute_rfm(df)
    summary = segment_summary(rfm)

    print("\n   Segment Summary:")
    print(summary[["rfm_segment", "customers", "pct_customers",
                    "avg_monetary", "pct_revenue"]].to_string(index=False))

    plot_rfm_segments(rfm, output_dir)
    plot_rfm_scatter(rfm, output_dir)

    rfm.to_csv(output_dir / "rfm_scores.csv", index=False)
    print("   💾  Saved: outputs/rfm_scores.csv")
    return rfm
