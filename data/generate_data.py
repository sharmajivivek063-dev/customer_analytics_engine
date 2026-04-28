"""
generate_data.py
────────────────
Generates a realistic synthetic e-commerce transaction dataset.
Produces 100,000+ rows with controlled patterns:
  - Seasonality (Q4 holiday spike)
  - Repeat customers (power-law distribution)
  - Product categories with realistic price ranges
  - Geographic diversity

Run:  python data/generate_data.py
Output: data/transactions.csv
"""

import numpy as np
import pandas as pd
from pathlib import Path

# ── Reproducibility ──────────────────────────────────────────────────────────
RNG = np.random.default_rng(seed=42)

# ── Constants ─────────────────────────────────────────────────────────────────
N_CUSTOMERS   = 10_000
N_TRANSACTIONS = 100_000
START_DATE    = "2022-01-01"
END_DATE      = "2024-03-31"

PRODUCTS = {
    "Laptop":        (799, 2499),
    "Smartphone":    (299, 1199),
    "Headphones":    (49,  399),
    "Tablet":        (199, 899),
    "Smartwatch":    (99,  599),
    "Camera":        (299, 1999),
    "Speaker":       (29,  299),
    "Monitor":       (149, 899),
    "Keyboard":      (29,  199),
    "Mouse":         (19,  129),
    "USB Hub":       (15,   89),
    "Phone Case":    (9,    49),
    "Screen Guard":  (5,    29),
    "Charger":       (12,   79),
    "Cable Pack":    (8,    35),
}

CATEGORIES = {
    "Laptop":       "Computers",
    "Smartphone":   "Mobile",
    "Headphones":   "Audio",
    "Tablet":       "Computers",
    "Smartwatch":   "Wearables",
    "Camera":       "Photography",
    "Speaker":      "Audio",
    "Monitor":      "Computers",
    "Keyboard":     "Accessories",
    "Mouse":        "Accessories",
    "USB Hub":      "Accessories",
    "Phone Case":   "Mobile",
    "Screen Guard": "Mobile",
    "Charger":      "Accessories",
    "Cable Pack":   "Accessories",
}

REGIONS = ["North America", "Europe", "Asia-Pacific", "Latin America", "Middle East"]
REGION_WEIGHTS = [0.40, 0.28, 0.20, 0.08, 0.04]

CHANNELS = ["Organic Search", "Paid Ads", "Email", "Social Media", "Direct", "Referral"]
CHANNEL_WEIGHTS = [0.30, 0.22, 0.18, 0.15, 0.10, 0.05]


def _seasonal_weight(dates: pd.DatetimeIndex) -> np.ndarray:
    """Higher purchase probability in Q4 (Oct–Dec) and slight summer bump."""
    month = dates.month.values
    weight = np.ones(len(dates))
    weight[np.isin(month, [10, 11, 12])] = 2.5   # Holiday season
    weight[np.isin(month, [6, 7, 8])]    = 1.3   # Summer
    weight[np.isin(month, [1, 2])]       = 0.7   # Post-holiday dip
    return weight


def generate_customers() -> pd.DataFrame:
    """Create a customer master table."""
    customer_ids = [f"C{str(i).zfill(5)}" for i in range(1, N_CUSTOMERS + 1)]

    # Signup dates spread across the full period
    all_days = pd.date_range(START_DATE, END_DATE)
    signup_dates = RNG.choice(all_days, size=N_CUSTOMERS, replace=True)

    customers = pd.DataFrame({
        "customer_id":  customer_ids,
        "signup_date":  signup_dates,
        "region":       RNG.choice(REGIONS, size=N_CUSTOMERS, p=REGION_WEIGHTS),
        "channel":      RNG.choice(CHANNELS, size=N_CUSTOMERS, p=CHANNEL_WEIGHTS),
        "age_group":    RNG.choice(["18-24","25-34","35-44","45-54","55+"],
                                    size=N_CUSTOMERS,
                                    p=[0.15, 0.32, 0.28, 0.15, 0.10]),
    })
    return customers


def generate_transactions(customers: pd.DataFrame) -> pd.DataFrame:
    """
    Simulate 100k transactions.
    - Power-law: top 20% of customers generate ~60% of transactions
    - Seasonality applied via rejection sampling weight
    """
    product_list = list(PRODUCTS.keys())

    # Power-law customer frequency: Zipf distribution
    freq_weights = 1.0 / np.arange(1, N_CUSTOMERS + 1) ** 0.7
    freq_weights /= freq_weights.sum()

    chosen_customer_idx = RNG.choice(N_CUSTOMERS, size=N_TRANSACTIONS, p=freq_weights)
    customer_ids = customers["customer_id"].values[chosen_customer_idx]

    # Random dates weighted by seasonality
    all_days = pd.date_range(START_DATE, END_DATE)
    seasonal_w = _seasonal_weight(all_days)
    seasonal_w /= seasonal_w.sum()
    tx_dates = RNG.choice(all_days, size=N_TRANSACTIONS, p=seasonal_w)

    # Products: accessories are bought more often (higher weight)
    product_weights = np.array([
        0.04, 0.05, 0.07, 0.04, 0.04, 0.03,
        0.06, 0.04, 0.07, 0.08, 0.09, 0.09,
        0.10, 0.10, 0.10
    ])
    chosen_products = RNG.choice(product_list, size=N_TRANSACTIONS, p=product_weights)

    # Prices: uniform within product range + small noise
    prices = np.array([
        RNG.uniform(PRODUCTS[p][0], PRODUCTS[p][1])
        for p in chosen_products
    ])
    prices = np.round(prices, 2)

    # Quantity: mostly 1, occasionally 2-5
    qty = RNG.choice([1, 1, 1, 1, 2, 2, 3, 4, 5],
                      size=N_TRANSACTIONS,
                      p=[0.50, 0.18, 0.12, 0.08, 0.05, 0.03, 0.02, 0.01, 0.01])

    # Discount: 30% of orders have a discount
    discount_mask = RNG.random(N_TRANSACTIONS) < 0.30
    discount_pct  = np.where(discount_mask,
                              RNG.choice([5, 10, 15, 20, 25, 30],
                                          size=N_TRANSACTIONS,
                                          p=[0.25, 0.30, 0.20, 0.13, 0.08, 0.04]),
                              0)

    revenue = np.round(prices * qty * (1 - discount_pct / 100), 2)

    tx_ids = [f"T{str(i).zfill(7)}" for i in range(1, N_TRANSACTIONS + 1)]

    transactions = pd.DataFrame({
        "transaction_id": tx_ids,
        "customer_id":    customer_ids,
        "date":           pd.to_datetime(tx_dates),
        "product":        chosen_products,
        "category":       [CATEGORIES[p] for p in chosen_products],
        "quantity":       qty,
        "unit_price":     prices,
        "discount_pct":   discount_pct,
        "revenue":        revenue,
    })

    # Sort by date for realism
    transactions.sort_values("date", inplace=True)
    transactions.reset_index(drop=True, inplace=True)
    return transactions


def main():
    out_dir = Path(__file__).parent
    out_dir.mkdir(parents=True, exist_ok=True)

    print("⚙️  Generating customer master table...")
    customers = generate_customers()
    customers.to_csv(out_dir / "customers.csv", index=False)
    print(f"   ✅  {len(customers):,} customers  →  data/customers.csv")

    print("⚙️  Generating transaction log...")
    transactions = generate_transactions(customers)
    transactions.to_csv(out_dir / "transactions.csv", index=False)
    print(f"   ✅  {len(transactions):,} transactions  →  data/transactions.csv")

    print("\n📋 Quick sanity check:")
    print(f"   Date range : {transactions['date'].min().date()}  →  {transactions['date'].max().date()}")
    print(f"   Total revenue : ${transactions['revenue'].sum():,.2f}")
    print(f"   Unique customers : {transactions['customer_id'].nunique():,}")
    print(f"   Avg order value  : ${transactions['revenue'].mean():.2f}")
    print("\n✨  Data generation complete!")


if __name__ == "__main__":
    main()
