import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os

# =========================================================================
# PAGE CONFIG
# =========================================================================
st.set_page_config(
    page_title="E-Commerce Analytics Dashboard",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================================================================
# DESIGN TOKENS  (palette / type / chart theme)
# =========================================================================
NAVY      = "#13233B"   # primary text / headers
SLATE     = "#5B6B82"   # secondary text
PAPER     = "#F6F7FA"   # page background
CARD      = "#FFFFFF"   # card background
TEAL      = "#0E7C7B"   # primary accent
AMBER     = "#E8A33D"   # forecast / highlight accent
CORAL     = "#D6604D"   # at-risk / negative accent
LILAC     = "#7B6CD9"   # secondary categorical accent
SAGE      = "#5B9279"   # tertiary categorical accent
BORDER    = "#E5E8EE"

CATEGORICAL_SEQ = [TEAL, AMBER, LILAC, CORAL, SAGE, "#3D7FB5", "#C98BBE", "#8C9A4E"]
PLOTLY_TEMPLATE = "plotly_white"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&family=IBM+Plex+Mono:wght@500;600&display=swap');

html, body, [class*="css"] {{
    font-family: 'Inter', sans-serif;
}}

.stApp {{
    background-color: {PAPER};
}}

h1, h2, h3, h4, h5, h6 {{
    font-family: 'Space Grotesk', sans-serif !important;
    color: {NAVY} !important;
}}

p, .stMarkdown, label, .stCaption, div[data-testid="stCaptionContainer"] {{
    color: {NAVY};
}}

div[data-testid="stMetricValue"], div[data-testid="stMetricLabel"] {{
    color: {NAVY} !important;
}}

/* ---- header banner ---- */
.dash-header {{
    padding: 1.6rem 2rem;
    background: linear-gradient(120deg, {NAVY} 0%, #1B3A5C 100%);
    border-radius: 14px;
    margin-bottom: 1.4rem;
}}
.dash-header h1 {{
    color: #FFFFFF !important;
    margin: 0;
    font-size: 1.9rem;
}}
.dash-header p {{
    color: #C8D3E0;
    margin: 0.3rem 0 0 0;
    font-size: 0.95rem;
}}

/* ---- KPI cards ---- */
.kpi-card {{
    background: {CARD};
    border: 1px solid {BORDER};
    border-top: 4px solid {TEAL};
    border-radius: 10px;
    padding: 0.9rem 1.1rem 1rem 1.1rem;
    box-shadow: 0 1px 3px rgba(19,35,59,0.06);
}}
.kpi-label {{
    color: {SLATE};
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}}
.kpi-value {{
    font-family: 'IBM Plex Mono', monospace;
    color: {NAVY};
    font-size: 1.55rem;
    font-weight: 600;
    margin-top: 0.15rem;
}}
.kpi-sub {{
    color: {SLATE};
    font-size: 0.78rem;
    margin-top: 0.1rem;
}}

/* ---- section caption ---- */
.section-note {{
    color: {SLATE};
    font-size: 0.88rem;
    margin-top: -0.4rem;
    margin-bottom: 0.8rem;
}}

/* ---- tabs ---- */
.stTabs [data-baseweb="tab-list"] {{
    gap: 4px;
}}
.stTabs [data-baseweb="tab"] {{
    background-color: {CARD};
    border-radius: 8px 8px 0 0;
    padding: 0.55rem 1.1rem;
    font-weight: 500;
}}
.stTabs [aria-selected="true"] {{
    background-color: {TEAL} !important;
    color: white !important;
}}

div[data-testid="stMetricValue"] {{
    font-family: 'IBM Plex Mono', monospace;
}}
</style>
""", unsafe_allow_html=True)


def kpi_card(label, value, sub=""):
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-sub">{sub}</div>
    </div>
    """, unsafe_allow_html=True)


def style_fig(fig, height=420):
    # NOTE: don't set a blanket title_font here. Most charts on this dashboard
    # don't set a title (the section header above each chart serves that role),
    # and giving a figure a title *font* with no title *text* makes some
    # Plotly.js versions render the literal word "undefined" where the title
    # would be. Charts that do need a styled title set it themselves via
    # title=dict(text=..., font=...).
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        height=height,
        margin=dict(l=10, r=10, t=50, b=10),
        font=dict(family="Inter", color=NAVY, size=13),
        plot_bgcolor=CARD,
        paper_bgcolor=CARD,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
                    font=dict(color=NAVY, family="Inter", size=12)),
    )
    fig.update_xaxes(
        showgrid=False,
        linecolor=BORDER,
        tickfont=dict(color=NAVY, family="Inter", size=12),
        title_font=dict(color=NAVY, family="Inter", size=13),
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor=BORDER,
        zeroline=False,
        tickfont=dict(color=NAVY, family="Inter", size=12),
        title_font=dict(color=NAVY, family="Inter", size=13),
    )
    return fig


def inr(x, decimals=0):
    try:
        return f"₹ {x:,.{decimals}f}"
    except (TypeError, ValueError):
        return "—"


# =========================================================================
# DATA LOADING
# =========================================================================
FILES = {
    "clv":          "CLV_table.csv",
    "monthly":      "monthly_sales_with_predictions.csv",
    "forecast":     "future_3_month_sales_forecast.csv",
    "rfm":          "rfm_customer_segmentation.csv",
    "kpi":          "sales_revenue_analysis.csv",
    "quarterly":    "quarterly_sales.csv",
    "category":     "category_revenue.csv",
    "top_products": "top10_products.csv",
    "by_month":     "revenue_by_month.csv",
    "by_weekday":   "revenue_by_weekday.csv",
}


@st.cache_data
def load_csv(path):
    return pd.read_csv(path)


data = {}
missing = []
for key, fname in FILES.items():
    if os.path.exists(fname):
        data[key] = load_csv(fname)
    else:
        data[key] = None
        missing.append(fname)

# light dtype fixes
if data["clv"] is not None:
    for c in ["FirstPurchase", "LastPurchase"]:
        if c in data["clv"].columns:
            data["clv"][c] = pd.to_datetime(data["clv"][c], errors="coerce")

if data["monthly"] is not None and "year_month" in data["monthly"].columns:
    data["monthly"]["year_month"] = pd.to_datetime(data["monthly"]["year_month"], errors="coerce")

if data["forecast"] is not None and "Month" in data["forecast"].columns:
    data["forecast"]["Month"] = pd.to_datetime(data["forecast"]["Month"], errors="coerce")

WEEKDAY_ORDER = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

# =========================================================================
# SIDEBAR
# =========================================================================
with st.sidebar:
    st.markdown("### 📦 About this dashboard")
    st.markdown(
        "Built on the Olist e-commerce order data, this dashboard pulls together "
        "the outputs of five analysis notebooks: data cleaning, dataset merging, "
        "sales & revenue analysis, sales forecasting, customer segmentation (RFM + "
        "K-Means) and customer lifetime value (CLV)."
    )
    st.markdown("---")
    st.markdown("**Methodology notes**")
    st.markdown(
        "- **CLV** = Avg. Purchase Value × Purchase Frequency × Customer Lifespan\n"
        "- **RFM clusters** from K-Means on standardized Recency / Frequency / Monetary\n"
        "- **Forecast** from a linear trend fit on monthly revenue"
    )
    st.markdown("---")
    if missing:
        st.warning(
            "Some files weren't found, so a few sections may be hidden:\n\n"
            + "\n".join(f"- `{m}`" for m in missing)
        )
    else:
        st.success("All data files loaded.")

# =========================================================================
# HEADER
# =========================================================================
st.markdown("""
<div class="dash-header">
    <h1>📦 E-Commerce Analytics Dashboard</h1>
    <p>Sales performance, forecasting, and customer insight in one place</p>
</div>
""", unsafe_allow_html=True)

# =========================================================================
# TOP-LEVEL KPI ROW  (always visible, above the tabs)
# =========================================================================
clv_df, rfm_df, monthly_df, forecast_df = data["clv"], data["rfm"], data["monthly"], data["forecast"]
kpi_df = data["kpi"]


def kpi_lookup(metric):
    if kpi_df is None:
        return None
    row = kpi_df[kpi_df["Metric"] == metric]
    return row["Value"].iloc[0] if not row.empty else None


total_revenue = kpi_lookup("Total Revenue")
total_orders = kpi_lookup("Total Orders")
aov = kpi_lookup("Average Order Value")
total_customers = kpi_lookup("Total Customers")

if total_revenue is None and clv_df is not None:
    total_revenue = clv_df["TotalRevenue"].sum()
if total_customers is None and clv_df is not None:
    total_customers = clv_df["customer_unique_id"].nunique()

avg_clv = clv_df["CLV"].mean() if clv_df is not None else None

c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    kpi_card("Total Revenue", inr(total_revenue) if total_revenue is not None else "—")
with c2:
    kpi_card("Total Orders", f"{int(total_orders):,}" if total_orders is not None else "—")
with c3:
    kpi_card("Avg. Order Value", inr(aov, 2) if aov is not None else "—")
with c4:
    kpi_card("Total Customers", f"{int(total_customers):,}" if total_customers is not None else "—")
with c5:
    kpi_card("Average CLV", inr(avg_clv, 2) if avg_clv is not None else "—",
              "Customer Lifetime Value")

st.markdown("")

# =========================================================================
# TABS
# =========================================================================
tab_overview, tab_sales, tab_forecast, tab_seg, tab_clv, tab_raw = st.tabs(
    ["🏠 Overview", "💰 Sales & Revenue", "🔮 Forecasting",
     "🧩 Customer Segmentation", "💎 Lifetime Value", "📂 Raw Data"]
)

# -------------------------------------------------------------------
# OVERVIEW
# -------------------------------------------------------------------
with tab_overview:
    left, right = st.columns([1.4, 1])

    with left:
        st.markdown("##### Monthly revenue at a glance")
        if monthly_df is not None:
            fig = px.line(
                monthly_df, x="year_month", y="total_value",
                markers=True, color_discrete_sequence=[TEAL],
                labels={"year_month": "Month", "total_value": "Revenue"},
            )
            fig.update_traces(line_width=3)
            st.plotly_chart(style_fig(fig, height=340), width="stretch")
        else:
            st.info("Monthly sales file not found.")

    with right:
        st.markdown("##### Customers by segment")
        if rfm_df is not None and "Segment" in rfm_df.columns:
            seg_counts = rfm_df["Segment"].value_counts().reset_index()
            seg_counts.columns = ["Segment", "Customers"]
            fig = px.pie(
                seg_counts, names="Segment", values="Customers", hole=0.55,
                color_discrete_sequence=CATEGORICAL_SEQ,
            )
            fig.update_traces(textinfo="percent+label")
            st.plotly_chart(style_fig(fig, height=340), width="stretch")
        else:
            st.info("RFM segmentation file not found.")

    st.markdown("---")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### Where revenue comes from")
        if data["category"] is not None:
            cat = data["category"].sort_values("revenue", ascending=False).head(8)
            fig = px.bar(
                cat.sort_values("revenue"), x="revenue", y="product_category_name_english",
                orientation="h", color_discrete_sequence=[TEAL],
                labels={"revenue": "Revenue", "product_category_name_english": ""},
            )
            st.plotly_chart(style_fig(fig, height=340), width="stretch")
        else:
            st.info("Category revenue file not found — see note in chat about regenerating it.")
    with c2:
        st.markdown("##### CLV distribution")
        if clv_df is not None:
            fig = px.histogram(
                clv_df, x="CLV", nbins=30, color_discrete_sequence=[AMBER],
            )
            st.plotly_chart(style_fig(fig, height=340), width="stretch")
        else:
            st.info("CLV table not found.")

# -------------------------------------------------------------------
# SALES & REVENUE
# -------------------------------------------------------------------
with tab_sales:
    st.markdown(
        '<p class="section-note">Revenue trends across time, product categories, and order timing.</p>',
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### Monthly revenue trend")
        if monthly_df is not None:
            fig = px.line(
                monthly_df, x="year_month", y="total_value", markers=True,
                color_discrete_sequence=[TEAL],
                labels={"year_month": "Month", "total_value": "Revenue"},
            )
            fig.update_traces(line_width=3)
            st.plotly_chart(style_fig(fig), width="stretch")
        else:
            st.info("`monthly_sales_with_predictions.csv` not found.")

    with c2:
        st.markdown("##### Quarterly revenue trend")
        if data["quarterly"] is not None:
            fig = px.bar(
                data["quarterly"], x="quarter", y="quarterly_revenue",
                color_discrete_sequence=[LILAC],
                labels={"quarter": "Quarter", "quarterly_revenue": "Revenue"},
            )
            st.plotly_chart(style_fig(fig), width="stretch")
        else:
            st.info("`quarterly_sales.csv` not found — regenerate from the updated "
                    "Sales_Revenue_Analysis notebook.")

    c3, c4 = st.columns(2)
    with c3:
        st.markdown("##### Top 15 categories by revenue")
        if data["category"] is not None:
            cat = data["category"].sort_values("revenue", ascending=False)
            fig = px.bar(
                cat.sort_values("revenue"), x="revenue", y="product_category_name_english",
                orientation="h", color_discrete_sequence=[TEAL],
                labels={"revenue": "Revenue", "product_category_name_english": "Category"},
            )
            st.plotly_chart(style_fig(fig, height=480), width="stretch")
        else:
            st.info("`category_revenue.csv` not found — regenerate from the updated "
                    "Sales_Revenue_Analysis notebook.")

    with c4:
        st.markdown("##### Top 10 products by revenue")
        if data["top_products"] is not None:
            top = data["top_products"].sort_values("revenue", ascending=False)
            fig = px.bar(
                top.sort_values("revenue"), x="revenue", y="product_id",
                orientation="h", color_discrete_sequence=[AMBER],
                labels={"revenue": "Revenue", "product_id": "Product ID"},
            )
            st.plotly_chart(style_fig(fig, height=480), width="stretch")
        else:
            st.info("`top10_products.csv` not found — regenerate from the updated "
                    "Sales_Revenue_Analysis notebook.")

    st.markdown("##### Seasonality — when do customers buy?")
    c5, c6 = st.columns(2)
    with c5:
        if data["by_month"] is not None:
            bm = data["by_month"].sort_values("order_month")
            fig = px.bar(
                bm, x="order_month", y="revenue", color_discrete_sequence=[SAGE],
                labels={"order_month": "Calendar month (1-12)", "revenue": "Revenue"},
            )
            fig.update_xaxes(dtick=1)
            st.plotly_chart(style_fig(fig, height=340), width="stretch")
        else:
            st.info("`revenue_by_month.csv` not found.")
    with c6:
        if data["by_weekday"] is not None:
            bw = data["by_weekday"].copy()
            if set(bw["weekday"]) <= set(WEEKDAY_ORDER):
                bw["weekday"] = pd.Categorical(bw["weekday"], categories=WEEKDAY_ORDER, ordered=True)
                bw = bw.sort_values("weekday")
            fig = px.bar(
                bw, x="weekday", y="revenue", color_discrete_sequence=[CORAL],
                labels={"weekday": "Weekday", "revenue": "Revenue"},
            )
            st.plotly_chart(style_fig(fig, height=340), width="stretch")
        else:
            st.info("`revenue_by_weekday.csv` not found.")

# -------------------------------------------------------------------
# FORECASTING
# -------------------------------------------------------------------
with tab_forecast:
    st.markdown(
        '<p class="section-note">A linear trend fit on monthly revenue, projected three months ahead.</p>',
        unsafe_allow_html=True,
    )

    if monthly_df is not None:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=monthly_df["year_month"], y=monthly_df["total_value"],
            name="Actual sales", mode="lines+markers",
            line=dict(color=TEAL, width=3),
        ))
        if "predicted_sales" in monthly_df.columns:
            fig.add_trace(go.Scatter(
                x=monthly_df["year_month"], y=monthly_df["predicted_sales"],
                name="Trend line", mode="lines",
                line=dict(color=SLATE, width=2, dash="dot"),
            ))
        if forecast_df is not None:
            fig.add_trace(go.Scatter(
                x=forecast_df["Month"], y=forecast_df["Forecasted_Sales"],
                name="Forecast (next 3 months)", mode="lines+markers",
                line=dict(color=AMBER, width=3, dash="dash"),
                marker=dict(size=9, symbol="diamond"),
            ))
        fig.update_layout(
            title=dict(
                text="Actual sales vs. trend vs. forecast",
                font=dict(family="Space Grotesk", size=16, color=NAVY),
            )
        )
        st.plotly_chart(style_fig(fig, height=440), width="stretch")
    else:
        st.info("`monthly_sales_with_predictions.csv` not found.")

    c1, c2 = st.columns([1, 1.3])
    with c1:
        st.markdown("##### Next 3 months forecast")
        if forecast_df is not None:
            show = forecast_df.copy()
            show["Forecasted_Sales"] = show["Forecasted_Sales"].map(lambda v: inr(v))
            st.dataframe(show, width="stretch", hide_index=True)
        else:
            st.info("`future_3_month_sales_forecast.csv` not found.")

    with c2:
        st.markdown("##### What this means")
        if monthly_df is not None and forecast_df is not None:
            last_actual = monthly_df["total_value"].iloc[-1]
            next_forecast = forecast_df["Forecasted_Sales"].iloc[0]
            change = (next_forecast - last_actual) / last_actual * 100 if last_actual else 0
            direction = "growth" if change >= 0 else "decline"
            st.metric(
                "Next month vs. last actual month",
                inr(next_forecast),
                f"{change:+.1f}% ({direction})",
            )
            st.caption(
                "The forecast comes from a simple linear regression on monthly revenue. "
                "It captures the overall trend well but won't reflect seasonal spikes "
                "or one-off promotions — treat it as a directional guide, not a guarantee."
            )

# -------------------------------------------------------------------
# CUSTOMER SEGMENTATION
# -------------------------------------------------------------------
with tab_seg:
    st.markdown(
        '<p class="section-note">Customers grouped by Recency, Frequency, and Monetary value '
        'using K-Means clustering.</p>',
        unsafe_allow_html=True,
    )

    if rfm_df is not None and "Segment" in rfm_df.columns:
        c1, c2 = st.columns([1, 1.4])
        with c1:
            st.markdown("##### Customers per segment")
            seg_counts = rfm_df["Segment"].value_counts().reset_index()
            seg_counts.columns = ["Segment", "Customers"]
            fig = px.bar(
                seg_counts.sort_values("Customers"), x="Customers", y="Segment",
                orientation="h", color="Segment", color_discrete_sequence=CATEGORICAL_SEQ,
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(style_fig(fig, height=320), width="stretch")

        with c2:
            st.markdown("##### Segment profile (averages)")
            profile = rfm_df.groupby("Segment").agg(
                Customers=("Segment", "count"),
                Avg_Recency=("Recency", "mean"),
                Avg_Frequency=("Frequency", "mean"),
                Avg_Monetary=("Monetary", "mean"),
            ).reset_index().round(1)
            profile["Avg_Monetary"] = profile["Avg_Monetary"].map(lambda v: inr(v, 2))
            st.dataframe(profile, width="stretch", hide_index=True)
            st.caption(
                "Lower recency = bought more recently. Higher frequency/monetary = "
                "more orders and more spend."
            )

        st.markdown("---")
        c3, c4 = st.columns(2)
        with c3:
            st.markdown("##### Recency vs. Monetary")
            fig = px.scatter(
                rfm_df, x="Recency", y="Monetary", color="Segment",
                color_discrete_sequence=CATEGORICAL_SEQ, opacity=0.7,
                labels={"Recency": "Days since last purchase", "Monetary": "Total spend"},
            )
            st.plotly_chart(style_fig(fig, height=380), width="stretch")
        with c4:
            st.markdown("##### Frequency vs. Monetary")
            fig = px.scatter(
                rfm_df, x="Frequency", y="Monetary", color="Segment",
                color_discrete_sequence=CATEGORICAL_SEQ, opacity=0.7,
                labels={"Frequency": "Number of orders", "Monetary": "Total spend"},
            )
            st.plotly_chart(style_fig(fig, height=380), width="stretch")
    else:
        st.info("`rfm_customer_segmentation.csv` not found.")

# -------------------------------------------------------------------
# CUSTOMER LIFETIME VALUE
# -------------------------------------------------------------------
with tab_clv:
    st.markdown(
        '<p class="section-note">CLV = Average Purchase Value × Purchase Frequency × Customer Lifespan.</p>',
        unsafe_allow_html=True,
    )

    if clv_df is not None:
        m1, m2, m3 = st.columns(3)
        with m1:
            kpi_card("Average CLV", inr(clv_df["CLV"].mean(), 2))
        with m2:
            kpi_card("Median CLV", inr(clv_df["CLV"].median(), 2))
        with m3:
            kpi_card("Top customer CLV", inr(clv_df["CLV"].max(), 2))

        st.markdown("")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("##### CLV distribution")
            fig = px.histogram(clv_df, x="CLV", nbins=30, color_discrete_sequence=[TEAL])
            st.plotly_chart(style_fig(fig, height=380), width="stretch")

        with c2:
            st.markdown("##### Average CLV by RFM segment (top 12)")
            if "RFM_Segment" in clv_df.columns:
                seg_clv = (
                    clv_df.groupby("RFM_Segment")["CLV"]
                    .agg(["mean", "count"]).reset_index()
                    .sort_values("mean", ascending=False).head(12)
                )
                fig = px.bar(
                    seg_clv.sort_values("mean"), x="mean", y="RFM_Segment",
                    orientation="h", color_discrete_sequence=[AMBER],
                    labels={"mean": "Average CLV", "RFM_Segment": "RFM code"},
                    hover_data={"count": True},
                )
                st.plotly_chart(style_fig(fig, height=380), width="stretch")
            else:
                st.info("No `RFM_Segment` column found in the CLV table.")

        st.markdown("##### Top 10 customers by CLV")
        top10 = clv_df.sort_values("CLV", ascending=False).head(10).copy()
        fig = px.bar(
            top10.sort_values("CLV"), x="CLV", y="customer_unique_id",
            orientation="h", color_discrete_sequence=[TEAL],
            labels={"CLV": "Customer Lifetime Value", "customer_unique_id": "Customer ID"},
        )
        st.plotly_chart(style_fig(fig, height=420), width="stretch")

        with st.expander("View top 10 as a table"):
            show_cols = [c for c in
                         ["customer_unique_id", "NumOrders", "TotalRevenue",
                          "AvgPurchaseValue", "CustomerLifespan", "CLV", "RFM_Segment"]
                         if c in top10.columns]
            display = top10[show_cols].copy()
            for c in ["TotalRevenue", "AvgPurchaseValue", "CLV"]:
                if c in display.columns:
                    display[c] = display[c].map(lambda v: inr(v, 2))
            st.dataframe(display, width="stretch", hide_index=True)
    else:
        st.info("`CLV_table.csv` not found.")

# -------------------------------------------------------------------
# RAW DATA
# -------------------------------------------------------------------
with tab_raw:
    st.markdown(
        '<p class="section-note">Browse the underlying tables behind every chart above.</p>',
        unsafe_allow_html=True,
    )
    available = {k: v for k, v in data.items() if v is not None}
    if available:
        choice = st.selectbox("Choose a dataset", list(available.keys()),
                               format_func=lambda k: FILES[k])
        df_show = available[choice]
        st.caption(f"{df_show.shape[0]:,} rows × {df_show.shape[1]} columns")
        st.dataframe(df_show, width="stretch")
        st.download_button(
            "Download this table as CSV",
            df_show.to_csv(index=False).encode("utf-8"),
            file_name=FILES[choice],
            mime="text/csv",
        )
    else:
        st.info("No data files were found in the working directory.")