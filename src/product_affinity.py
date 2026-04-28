"""
src/product_affinity.py
────────────────────────
Product Co-Purchase (Market Basket) Analysis

Computes affinity metrics between product pairs:
  Support    = P(A ∩ B) — how often bought together
  Confidence = P(B | A) — if customer buys A, how likely to buy B
  Lift       = Confidence / P(B) — improvement over random

Lift > 1 → products are positively associated (bundle candidates)
Lift < 1 → products negatively associated (competitive)

Uses vectorised Pandas groupby + NumPy boolean matrix for performance.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from itertools import combinations
from pathlib import Path


def build_basket_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """
    Creates a customer × product binary matrix
    (1 = customer bought that product at least once).
    """
    basket = (
        df.groupby(["customer_id", "product"])["quantity"]
          .sum()
          .unstack(fill_value=0)
          .clip(upper=1)            # binary: bought / not bought
    )
    return basket


def compute_affinity(basket: pd.DataFrame,
                     min_support: float = 0.01) -> pd.DataFrame:
    """
    Compute pairwise support, confidence, and lift for all product pairs.

    Parameters
    ──────────
    basket      : binary customer × product matrix
    min_support : minimum co-occurrence fraction to include pair

    Returns
    ───────
    DataFrame with columns:
      product_a, product_b, support, confidence_a_b, confidence_b_a, lift
    """
    n_customers  = len(basket)
    products     = basket.columns.tolist()
    values_np    = basket.values.astype(np.int8)   # NumPy for speed

    # Product-level support (individual)
    product_support = dict(zip(products, values_np.mean(axis=0)))

    records = []
    for (i, a), (j, b) in combinations(enumerate(products), 2):
        co_bought   = np.logical_and(values_np[:, i], values_np[:, j]).sum()
        support     = co_bought / n_customers

        if support < min_support:
            continue

        conf_a_b = support / product_support[a] if product_support[a] > 0 else 0
        conf_b_a = support / product_support[b] if product_support[b] > 0 else 0
        lift     = support / (product_support[a] * product_support[b]) \
                   if product_support[a] * product_support[b] > 0 else 0

        records.append({
            "product_a":      a,
            "product_b":      b,
            "support":        round(support, 4),
            "confidence_a_b": round(conf_a_b, 4),
            "confidence_b_a": round(conf_b_a, 4),
            "lift":           round(lift, 4),
            "co_purchases":   int(co_bought),
        })

    affinity = pd.DataFrame(records)
    if affinity.empty:
        return affinity

    return affinity.sort_values("lift", ascending=False).reset_index(drop=True)


def category_affinity(df: pd.DataFrame) -> pd.DataFrame:
    """Same analysis at category level — easier to read at exec level."""
    cat_basket = (
        df.groupby(["customer_id", "category"])["quantity"]
          .sum()
          .unstack(fill_value=0)
          .clip(upper=1)
    )
    return compute_affinity(cat_basket, min_support=0.02)


# ── Visualisations ────────────────────────────────────────────────────────────

def plot_lift_heatmap(basket: pd.DataFrame, output_dir: Path) -> None:
    """Heatmap of lift scores between all product pairs."""
    products = basket.columns.tolist()
    n = len(products)

    lift_matrix = np.ones((n, n))
    affinity    = compute_affinity(basket, min_support=0.005)

    for _, row in affinity.iterrows():
        i = products.index(row["product_a"])
        j = products.index(row["product_b"])
        lift_matrix[i, j] = row["lift"]
        lift_matrix[j, i] = row["lift"]

    fig, ax = plt.subplots(figsize=(14, 12))
    mask = np.eye(n, dtype=bool)   # Hide diagonal

    sns.heatmap(
        lift_matrix,
        xticklabels=products,
        yticklabels=products,
        mask=mask,
        cmap="RdYlGn",
        center=1.0,
        vmin=0.5,
        vmax=2.5,
        annot=True,
        fmt=".2f",
        linewidths=0.5,
        ax=ax,
        cbar_kws={"label": "Lift (>1 = positively associated)", "shrink": 0.6},
        annot_kws={"size": 7},
    )
    ax.set_title(
        "Product Affinity — Lift Matrix\n(Green = bundle candidates, Red = competing products)",
        fontsize=13, fontweight="bold", pad=15
    )
    plt.xticks(rotation=45, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)

    plt.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_dir / "product_affinity.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("   📊  Saved: outputs/product_affinity.png")


def plot_top_bundles(affinity: pd.DataFrame, output_dir: Path, top_n: int = 15) -> None:
    """Horizontal bar chart of top product pairs by lift."""
    top = affinity.head(top_n).copy()
    top["pair"] = top["product_a"] + "\n↔ " + top["product_b"]

    fig, ax = plt.subplots(figsize=(12, 7))
    colors = sns.color_palette("YlOrRd", len(top))[::-1]
    bars = ax.barh(top["pair"], top["lift"], color=colors, edgecolor="white")

    ax.axvline(1.0, color="#7f8c8d", linestyle="--", linewidth=1.5, label="Baseline (Lift=1)")
    for bar, val in zip(bars, top["lift"]):
        ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height() / 2,
                f"{val:.2f}×", va="center", fontsize=9, fontweight="bold")

    ax.set_xlabel("Lift Score")
    ax.set_title(f"Top {top_n} Product Pairs by Lift\n(Recommended Cross-sell / Bundle Pairings)",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)
    ax.invert_yaxis()
    ax.grid(True, alpha=0.3, axis="x")
    ax.set_xlim(0, top["lift"].max() * 1.18)

    plt.tight_layout()
    plt.savefig(output_dir / "top_bundles.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("   📊  Saved: outputs/top_bundles.png")


def run(df: pd.DataFrame, output_dir: Path = Path("outputs")) -> pd.DataFrame:
    """Full affinity pipeline — called by main.py."""
    print("\n🛒  Running Product Affinity Analysis...")

    basket   = build_basket_matrix(df)
    affinity = compute_affinity(basket, min_support=0.01)

    print(f"   Product pairs analysed : {len(affinity):,}")
    if not affinity.empty:
        print(f"   Highest lift pair      : {affinity.iloc[0]['product_a']} ↔ "
              f"{affinity.iloc[0]['product_b']} (lift={affinity.iloc[0]['lift']:.2f})")
        print("\n   Top 5 Bundle Recommendations:")
        print(affinity[["product_a", "product_b", "support", "confidence_a_b", "lift"]]
              .head(5).to_string(index=False))

    plot_lift_heatmap(basket, output_dir)
    plot_top_bundles(affinity, output_dir)

    affinity.to_csv(output_dir / "product_affinity.csv", index=False)
    print("   💾  Saved: outputs/product_affinity.csv")
    return affinity
