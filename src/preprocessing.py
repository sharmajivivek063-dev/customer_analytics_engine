"""
src/preprocessing.py
─────────────────────
Loads raw CSVs, validates schema, handles missing values,
and engineers features needed by downstream modules.

Key outputs
───────────
  df          : clean transaction DataFrame
  customers   : enriched customer DataFrame
"""

import numpy as np
import pandas as pd
from pathlib import Path


# ── Schema expectations ───────────────────────────────────────────────────────
TX_REQUIRED_COLS = [
    "transaction_id", "customer_id", "date",
    "product", "category", "quantity",
    "unit_price", "discount_pct", "revenue",
]
CX_REQUIRED_COLS = [
    "customer_id", "signup_date", "region", "channel", "age_group"
]


def load_and_validate(data_dir: str | Path = "data") -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load transactions.csv and customers.csv, validate schema,
    and return clean DataFrames.
    """
    data_dir = Path(data_dir)
    tx_path  = data_dir / "transactions.csv"
    cx_path  = data_dir / "customers.csv"

    if not tx_path.exists():
        raise FileNotFoundError(
            f"Transactions file not found at {tx_path}.\n"
            "Run:  python data/generate_data.py"
        )

    # ── Load ──────────────────────────────────────────────────────────────────
    df = pd.read_csv(tx_path, parse_dates=["date"])
    cx = pd.read_csv(cx_path, parse_dates=["signup_date"])

    # ── Schema validation ─────────────────────────────────────────────────────
    _check_cols(df, TX_REQUIRED_COLS, "transactions.csv")
    _check_cols(cx, CX_REQUIRED_COLS, "customers.csv")

    return df, cx


def _check_cols(df: pd.DataFrame, required: list[str], name: str) -> None:
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"{name} is missing columns: {missing}")


def clean_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop duplicates, handle nulls, clip outliers,
    and add derived time columns.
    """
    original_len = len(df)

    # Drop duplicate transaction IDs
    df = df.drop_duplicates(subset="transaction_id")

    # Drop rows with null customer or date
    df = df.dropna(subset=["customer_id", "date"])

    # Clip nonsensical values
    df["quantity"]    = df["quantity"].clip(lower=1, upper=100)
    df["unit_price"]  = df["unit_price"].clip(lower=0.01)
    df["discount_pct"]= df["discount_pct"].clip(lower=0, upper=100)
    df["revenue"]     = df["revenue"].clip(lower=0.01)

    # ── Derived time features ─────────────────────────────────────────────────
    df["year"]         = df["date"].dt.year
    df["month"]        = df["date"].dt.month
    df["quarter"]      = df["date"].dt.quarter
    df["day_of_week"]  = df["date"].dt.dayofweek          # 0=Mon
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
    df["month_period"] = df["date"].dt.to_period("M")

    # ── Recency anchor: last date in dataset = "today" ────────────────────────
    df["days_since_tx"] = (df["date"].max() - df["date"]).dt.days

    rows_dropped = original_len - len(df)
    if rows_dropped:
        print(f"   🧹  Dropped {rows_dropped:,} malformed rows during cleaning.")

    return df.reset_index(drop=True)


def enrich_customers(cx: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """
    Merge customer-level aggregates (total spend, orders, etc.)
    onto the customer master table.
    """
    agg = (
        df.groupby("customer_id")
          .agg(
              total_revenue   = ("revenue",        "sum"),
              total_orders    = ("transaction_id", "count"),
              avg_order_value = ("revenue",        "mean"),
              first_purchase  = ("date",           "min"),
              last_purchase   = ("date",           "max"),
              unique_products = ("product",        "nunique"),
          )
          .reset_index()
    )
    agg["customer_lifespan_days"] = (
        (agg["last_purchase"] - agg["first_purchase"]).dt.days
    )

    cx = cx.merge(agg, on="customer_id", how="left")
    cx["total_revenue"]   = cx["total_revenue"].fillna(0)
    cx["total_orders"]    = cx["total_orders"].fillna(0).astype(int)
    return cx


def run(data_dir: str | Path = "data") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convenience wrapper — called by main.py."""
    print("\n📦  Loading & cleaning data...")
    df, cx = load_and_validate(data_dir)
    df = clean_transactions(df)
    cx = enrich_customers(cx, df)
    print(f"   ✅  {len(df):,} clean transactions | {len(cx):,} customers")
    return df, cx
