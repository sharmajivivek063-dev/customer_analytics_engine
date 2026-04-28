# 🧠 Customer Analytics Engine
### RFM Segmentation · Cohort Analysis · Sales Forecasting · CLV Prediction

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat-square&logo=python)](https://python.org)
[![NumPy](https://img.shields.io/badge/NumPy-1.26-013243?style=flat-square&logo=numpy)](https://numpy.org)
[![Pandas](https://img.shields.io/badge/Pandas-2.2-150458?style=flat-square&logo=pandas)](https://pandas.pydata.org)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-3.8-blue?style=flat-square)](https://matplotlib.org)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

> A production-grade customer analytics pipeline that transforms raw transactional data into actionable business intelligence using NumPy and Pandas — the kind of insights that drive real revenue decisions.

---

## 📌 Why This Project?

Most data projects stop at "load and describe." This one goes further:

| Technique | Business Value |
|---|---|
| **RFM Segmentation** | Identifies your best customers vs churn risks |
| **Cohort Retention Analysis** | Reveals where you're losing customers over time |
| **Customer Lifetime Value (CLV)** | Predicts future revenue per customer |
| **Sales Forecasting** | Projects next-quarter revenue using moving averages & trend decomposition |
| **Product Affinity Analysis** | Finds which products are bought together (Market Basket) |

---

## 🗂️ Project Structure

```
customer-analytics-engine/
│
├── 📁 data/
│   └── generate_data.py          # Synthetic dataset generator (100k+ transactions)
│
├── 📁 src/
│   ├── __init__.py
│   ├── preprocessing.py          # Data cleaning & feature engineering
│   ├── rfm_analysis.py           # RFM scoring & segmentation
│   ├── cohort_analysis.py        # Monthly retention cohort matrix
│   ├── clv_prediction.py         # Customer Lifetime Value estimation
│   ├── sales_forecasting.py      # Time series trend & forecasting
│   └── product_affinity.py       # Co-purchase frequency analysis
│
├── 📁 outputs/                   # Auto-generated charts & CSVs
│
├── main.py                       # Run full pipeline end-to-end
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/customer-analytics-engine.git
cd customer-analytics-engine
```

### 2. Create Virtual Environment
```bash
python -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate           # Windows
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Generate Synthetic Data
```bash
python data/generate_data.py
```
This creates `data/transactions.csv` with **100,000 realistic e-commerce transactions**.

### 5. Run the Full Analytics Pipeline
```bash
python main.py
```

All charts are saved to `outputs/` and summary CSVs are printed to the console.

---

## 📊 Sample Outputs

### RFM Customer Segments
```
Segment             Customers    % of Base    Avg Order Value
─────────────────────────────────────────────────────────────
Champions               1,842        18.4%          $187.50
Loyal Customers         2,103        21.0%          $142.30
Potential Loyalists     1,567        15.7%           $98.60
At Risk                 1,890        18.9%           $76.40
Lost                    2,598        26.0%           $45.20
```

### Cohort Retention (Month-over-Month)
```
Cohort      M0      M1      M2      M3      M6      M12
────────────────────────────────────────────────────────
Jan-2023   100%    42.1%   31.4%   27.8%   19.2%   11.4%
Feb-2023   100%    39.8%   28.6%   24.1%   17.6%   10.8%
Mar-2023   100%    44.3%   33.2%   29.4%   21.0%   12.1%
```

---

## 🔑 Key Concepts Demonstrated

- **Vectorized NumPy operations** — no Python loops for performance-critical calculations
- **Multi-level Pandas groupby** — complex aggregations in clean, readable code
- **Time-series resampling** — monthly/weekly trend extraction with `.resample()`
- **Custom scoring functions** — RFM quintile binning with `pd.qcut()`
- **Pivot tables & crosstabs** — cohort matrix construction
- **Rolling statistics** — 7-day, 30-day moving averages for forecasting

---

## 📈 Skills Showcased

`Data Wrangling` · `Exploratory Data Analysis` · `Business Metrics` · `Statistical Analysis`  
`Time Series Analysis` · `Customer Segmentation` · `Data Visualization` · `Pipeline Design`

---

## 🤝 Contributing

Pull requests are welcome. For major changes, please open an issue first to discuss what you'd like to change.

---

## 📄 License

MIT — free to use, modify, and distribute.

## 📊 Visual Outputs

### RFM Customer Segmentation


![RFM Segments](outputs/rfm_segments.png)



### RFM Scatter Plot


![RFM Scatter](outputs/rfm_scatter.png)



### Cohort Retention Heatmap


![Cohort Retention](outputs/cohort_retention.png)



### Customer Lifetime Value Distribution


![CLV Distribution](outputs/clv_distribution.png)



### Revenue Trend & 90-Day Forecast


![Revenue Trend](outputs/revenue_trend.png)



### Revenue Decomposition


![Revenue Decomposition](outputs/revenue_decomposition.png)



### Product Affinity Matrix


![Product Affinity](outputs/product_affinity.png)



### Top Bundle Recommendations


![Top Bundles](outputs/top_bundles.png)
