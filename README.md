# 📦 E-Commerce Analytics Dashboard

An interactive Streamlit dashboard built on the Olist e-commerce dataset, covering sales &
revenue analysis, sales forecasting, RFM-based customer segmentation, and customer lifetime
value (CLV).

**Live demo:** https://ecommerce-analytics-dashboard-deployment-e2s5qh8hws7wrdh2hprkj.streamlit.app/

## What's inside

| Notebook | Produces |
|---|---|
| `DataCleaning.ipynb` | Cleaned raw Olist tables |
| `Merging.ipynb` | Merged order/customer/product dataset |
| `Sales_Revenue_Analysis.ipynb` | Revenue KPIs, category/product/quarterly/seasonality breakdowns |
| `sales_forecasting.ipynb` | Monthly sales trend + 3-month forecast (linear regression) |
| `CustomerSegmentation.ipynb` | RFM features + K-Means customer segments |
| `CLV.ipynb` | Customer Lifetime Value per customer |

`Dashboard.py` reads the small CSV outputs of these notebooks and renders them as an
interactive dashboard with six sections: Overview, Sales & Revenue, Forecasting, Customer
Segmentation, Lifetime Value, and Raw Data.

## Running it locally

```bash
pip install -r requirements.txt
streamlit run Dashboard.py
```

The notebooks must be run once (in the order listed above) so the CSV files they produce sit
alongside `Dashboard.py` — the dashboard expects them in the same folder.

## Tech stack

Python, pandas, scikit-learn (clustering, regression), Streamlit, Plotly.
