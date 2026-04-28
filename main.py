"""
main.py
────────
Customer Analytics Engine — Full Pipeline Orchestrator

Run: python main.py

Stages
──────
1. Data Loading & Preprocessing
2. RFM Segmentation
3. Cohort Retention Analysis
4. CLV Prediction (12-month)
5. Sales Forecasting & Trend Analysis
6. Product Affinity / Market Basket Analysis
7. Executive Summary Report
"""

import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")      # suppress matplotlib / pandas FutureWarnings

# ── Add project root to path ─────────────────────────────────────────────────
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from src import (
    preprocessing,
    rfm_analysis,
    cohort_analysis,
    clv_prediction,
    sales_forecasting,
    product_affinity,
)

OUTPUT_DIR = ROOT / "outputs"


def banner(text: str) -> None:
    width = 60
    print("\n" + "═" * width)
    print(f"  {text}")
    print("═" * width)


def executive_summary(df, rfm, retention, output_dir: Path) -> None:
    """Print a concise executive summary to stdout."""
    import numpy as np

    banner("📋  EXECUTIVE SUMMARY")

    # Revenue metrics
    total_rev  = df["revenue"].sum()
    avg_order  = df["revenue"].mean()
    total_tx   = len(df)
    unique_cust = df["customer_id"].nunique()

    print(f"""
  ┌─────────────────────────────────────────┐
  │          BUSINESS OVERVIEW              │
  ├─────────────────────────────────────────┤
  │  Total Revenue       : ${total_rev:>12,.2f}  │
  │  Total Transactions  : {total_tx:>14,}  │
  │  Unique Customers    : {unique_cust:>14,}  │
  │  Avg Order Value     : ${avg_order:>12.2f}  │
  └─────────────────────────────────────────┘""")

    # Segment highlights
    champions = rfm[rfm["rfm_segment"] == "Champions"]
    at_risk   = rfm[rfm["rfm_segment"] == "At Risk"]
    print(f"""
  ┌─────────────────────────────────────────┐
  │          CUSTOMER SEGMENTS              │
  ├─────────────────────────────────────────┤
  │  Champions       : {len(champions):>6,} customers           │
  │  At-Risk         : {len(at_risk):>6,} customers           │
  │  Avg Score (RFM) : {rfm['rfm_total_score'].mean():>6.1f} / 15.0           │
  └─────────────────────────────────────────┘""")

    # Retention
    avg_m1 = retention[1].dropna().mean() if 1 in retention.columns else float("nan")
    avg_m3 = retention[3].dropna().mean() if 3 in retention.columns else float("nan")
    print(f"""
  ┌─────────────────────────────────────────┐
  │          RETENTION                      │
  ├─────────────────────────────────────────┤
  │  M+1 Retention Rate  : {avg_m1:>6.1f}%             │
  │  M+3 Retention Rate  : {avg_m3:>6.1f}%             │
  └─────────────────────────────────────────┘""")

    print(f"""
  All outputs saved to: {output_dir}/
  Charts  : rfm_segments.png · rfm_scatter.png
            cohort_retention.png · cohort_curves.png
            clv_distribution.png · revenue_trend.png
            revenue_decomposition.png · yoy_growth.png
            product_affinity.png · top_bundles.png
  CSVs    : rfm_scores.csv · cohort_retention.csv
            clv_scores.csv · revenue_forecast.csv
            product_affinity.csv
""")


def main() -> None:
    start = time.time()

    banner("🧠  Customer Analytics Engine  v1.0")
    print("  Initialising full analytics pipeline...")

    OUTPUT_DIR.mkdir(exist_ok=True)

    # ── Stage 1: Load & Preprocess ────────────────────────────────────────────
    df, cx = preprocessing.run(data_dir=ROOT / "data")

    # ── Stage 2: RFM Segmentation ─────────────────────────────────────────────
    rfm = rfm_analysis.run(df, output_dir=OUTPUT_DIR)

    # ── Stage 3: Cohort Analysis ──────────────────────────────────────────────
    retention = cohort_analysis.run(df, output_dir=OUTPUT_DIR)

    # ── Stage 4: CLV Prediction ───────────────────────────────────────────────
    rfm = clv_prediction.run(rfm, cx, output_dir=OUTPUT_DIR)

    # ── Stage 5: Sales Forecasting ────────────────────────────────────────────
    sales_forecasting.run(df, output_dir=OUTPUT_DIR)

    # ── Stage 6: Product Affinity ─────────────────────────────────────────────
    product_affinity.run(df, output_dir=OUTPUT_DIR)

    # ── Summary ───────────────────────────────────────────────────────────────
    executive_summary(df, rfm, retention, OUTPUT_DIR)

    elapsed = time.time() - start
    print(f"  ✅  Pipeline complete in {elapsed:.1f}s\n")


if __name__ == "__main__":
    main()
