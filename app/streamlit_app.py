"""Quick-Commerce War dashboard.  streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from qcom import agent, data, metrics, models

st.set_page_config(page_title="India Quick-Commerce War", page_icon="⚡", layout="wide")
COL = {"Blinkit": "#E8A317", "Zepto": "#6B3FA0", "Instamart": "#E2622B", "Flipkart Minutes": "#2874F0",
       "Amazon Now": "#232F3E", "BigBasket & others": "#8A9A5B"}

st.title("⚡ The Quick-Commerce War: who wins India's 10-minute market?")
st.caption("IBA portfolio project · Sheik Arzuman · Data: Eternal, Swiggy and Zepto filings via business press, Redseer, DAM Capital, Pitch Madison (to Dec 2026). "
           "Every figure is tagged reported / derived / estimate / forecast in `data/`.")

k = metrics.latest_kpis()
c = st.columns(5)
c[0].metric("Market GMV FY26", f"${k['market_gmv_fy26_usd_bn']:.0f}B", f"{k['market_cagr_fy22_fy26_pct']:.0f}% CAGR FY22–26")
c[1].metric("Blinkit order share FY26", f"{k['blinkit_order_share_fy26_pct']}%", "+6.9 pp vs FY24")
c[2].metric("Market HHI (top 3)", f"{k['hhi_fy26']:,}", "highly concentrated", delta_color="off")
c[3].metric(f"Blinkit EBITDA {k['blinkit_latest_quarter']}", f"₹{k['blinkit_ebitda_cr']:.0f} cr", f"{k['blinkit_ebitda_margin_pct']}% of NOV")
c[4].metric(f"Instamart EBITDA {k['instamart_latest_quarter']}", f"−₹{abs(k['instamart_ebitda_cr']):.0f} cr", "loss", delta_color="inverse")

tabs = st.tabs(["📊 Market", "🔬 Scale vs profit", "🔮 Forecast", "🧮 Store economics", "🎲 Instamart breakeven", "🤖 Ask the analyst", "📁 Data"])

with tabs[0]:
    a, b = st.columns(2)
    share = data.load("annual_order_share")
    a.plotly_chart(px.bar(share, x="fiscal_year", y="order_share_pct", color="player", color_discrete_map=COL,
                          title="Share of orders among top 3 (%)", text="order_share_pct"), width="stretch")
    net = data.load("dark_store_network_oct2026").sort_values("dark_stores")
    b.plotly_chart(px.bar(net, x="dark_stores", y="player", orientation="h", color="player", color_discrete_map=COL,
                          title=f"Dark stores, Sep/Oct 2026 (≈{net.dark_stores.sum():,} total)", text="dark_stores").update_layout(showlegend=False),
                   width="stretch")
    sc = models.market_scenarios()
    a.plotly_chart(px.line(sc, x="fiscal_year", y="gmv_usd_bn", color="scenario", markers=True, title="GMV scenarios to FY31 (USD bn)"), width="stretch")
    ad = data.load("ad_spend")
    b.plotly_chart(px.bar(ad, x="year", y="qcom_ad_spend_cr", color="value_type", title="Ad spend on quick-commerce apps (₹ cr)"), width="stretch")
    st.info("**Insight:** the market is consolidating. Blinkit's share rose from 39.7% to 46.6% while Instamart's fell from 34.3% to 20.9%, and HHI climbed from ~3,430 to ~3,665.")

with tabs[1]:
    res, be, d = models.throughput_margin_regression()
    fig = px.scatter(d, x="nov_per_store_day_lakh", y="ebitda_margin_pct", text="quarter",
                     labels={"nov_per_store_day_lakh": "NOV per store per day (₹ lakh)", "ebitda_margin_pct": "Adj. EBITDA margin (% NOV)"},
                     title="Blinkit: store throughput vs EBITDA margin")
    xs = np.linspace(6.9, 9.3, 30)
    fig.add_trace(go.Scatter(x=xs, y=res.params.iloc[0] + res.params.iloc[1] * xs, mode="lines", name="OLS fit", line=dict(dash="dash")))
    fig.add_hline(y=0, line_color="grey"); fig.add_vline(x=be, line_dash="dot", line_color="red")
    fig.update_traces(textposition="top center", marker=dict(size=12, color=COL["Blinkit"]), selector=dict(mode="markers+text"))
    st.plotly_chart(fig, width="stretch")
    m = st.columns(4)
    m[0].metric("Slope", f"+{res.params.iloc[1]:.2f} pp / ₹1 lakh")
    m[1].metric("Breakeven throughput", f"₹{be:.2f} lakh/store/day")
    m[2].metric("R²", f"{res.rsquared:.2f}")
    m[3].metric("p-value / n", f"{res.pvalues.iloc[1]:.2f} / {int(res.nobs)}")
    st.warning("Small sample and confounded with time trends (inventory-model shift, ad income). Treat as directional evidence.")
    st.dataframe(data.load("store_efficiency"), width="stretch", hide_index=True)

with tabs[2]:
    g = st.slider("Custom NOV growth per quarter (%)", 0.0, 20.0, 12.5, 0.5)
    fs = models.forecast_scenarios()
    custom = models.forecast_blinkit(qoq_growth=g / 100); custom.insert(0, "scenario", f"Custom {g:.1f}% QoQ")
    allf = pd.concat([fs, custom])
    hist = metrics.blinkit_unit_metrics().dropna(subset=["nov_cr"])
    a, b = st.columns(2)
    f1 = px.line(allf, x="quarter", y="nov_cr_fc", color="scenario", markers=True, title="Blinkit NOV (₹ cr)")
    f1.add_trace(go.Scatter(x=hist.quarter, y=hist.nov_cr, name="Actual", mode="lines+markers", line=dict(color=COL["Blinkit"])))
    f2 = px.line(allf, x="quarter", y="adj_ebitda_cr_fc", color="scenario", markers=True, title="Blinkit adj. EBITDA (₹ cr)")
    f2.add_trace(go.Scatter(x=hist.quarter, y=hist.adj_ebitda_cr, name="Actual", mode="lines+markers", line=dict(color=COL["Blinkit"])))
    for f in (f1, f2):
        f.update_xaxes(categoryorder="array", categoryarray=list(hist.quarter) + models.FORECAST_QUARTERS)
    a.plotly_chart(f1, width="stretch"); b.plotly_chart(f2, width="stretch")
    st.dataframe(models.required_growth_for_flat_throughput().set_index("quarter").T, width="stretch")
    st.info("**Insight:** store guidance (3,500 by Mar-27, 5,000 by Mar-28) needs ~9–13% NOV growth per quarter just to keep throughput flat. "
            "If growth decays, new stores dilute margins back toward zero. Model scenarios, not company guidance.")

with tabs[3]:
    a, b = st.columns([1, 2])
    with a:
        aov = st.slider("Average order value (₹)", 350, 800, 525, 5)
        orders = st.slider("Orders per store per day", 400, 3500, 1400, 50)
        gm = st.slider("Gross margin incl. ad income (% NOV)", 10.0, 30.0, 19.0, 0.5)
        dlv = st.slider("Delivery cost per order (₹)", 20, 80, 42)
        fixed = st.slider("Fixed cost per store per day (₹)", 30_000, 120_000, 62_000, 1_000)
    r = models.store_unit_economics(aov_inr=aov, orders_per_store_day=orders, gross_margin_pct=gm,
                                    delivery_cost_per_order=dlv, fixed_cost_per_store_day=fixed)
    with b:
        m = st.columns(4)
        m[0].metric("Contribution / order", f"₹{r['contribution_per_order_inr']:.0f}")
        m[1].metric("Breakeven orders / day", f"{r['breakeven_orders_per_day']:,.0f}" if np.isfinite(r["breakeven_orders_per_day"]) else "never")
        m[2].metric("Store EBITDA margin", f"{r['store_ebitda_margin_pct']}%")
        m[3].metric("Annual store EBITDA", f"₹{r['annual_store_ebitda_lakh']} lakh")
        grid = models.sensitivity_grid()
        st.plotly_chart(px.imshow(grid, text_auto=".1f", color_continuous_scale="RdYlGn", zmin=-6, zmax=6, origin="lower", aspect="auto",
                                  labels=dict(x="AOV (₹)", y="Orders/store/day", color="EBITDA %"), title="Store EBITDA margin sensitivity (base assumptions)"),
                        width="stretch")
    st.caption("Inputs are illustrative assumptions calibrated so base breakeven ≈ Redseer's 1,200–1,250 orders/day metro benchmark.")

with tabs[4]:
    a, b = st.columns([1, 2])
    mu = a.slider("Mean QoQ NOV growth (%)", 2.0, 15.0, 8.0, 0.5)
    sd = a.slider("Volatility (sd, %)", 0.5, 8.0, 3.5, 0.5)
    mc = models.instamart_breakeven_mc(qoq_mean=mu / 100, qoq_sd=sd / 100, max_q=40)
    a.metric("Scale needed", f"{mc['scale_multiple_needed']}x")
    a.metric("Median quarters to ₹60k cr NOV", f"{mc['median_quarters']:.0f}")
    a.metric("P10 – P90", f"{mc['p10_quarters']:.0f} – {mc['p90_quarters']:.0f}")
    s = mc["samples"][~np.isnan(mc["samples"])]
    b.plotly_chart(px.histogram(s, nbins=30, title="Quarters after Q2FY27 to reach Swiggy's breakeven scale", color_discrete_sequence=[COL["Instamart"]])
                   .update_layout(showlegend=False, xaxis_title="Quarters"), width="stretch")

with tabs[5]:
    import os
    st.write("A Claude-powered analyst that answers **only** through tools over this project's datasets and models, and labels every number reported / estimate / forecast.")
    if not os.getenv("ANTHROPIC_API_KEY"):
        st.caption("No ANTHROPIC_API_KEY found: running the offline keyword router. Set the key for full agent answers.")
    examples = ["Can Blinkit stay profitable at 5,000 stores?", "When does Instamart break even if it grows 6% a quarter?",
                "What drove Blinkit's swing to profit?", "If AOV rises to ₹600, what are breakeven orders per store?"]
    q = st.selectbox("Try a question", [""] + examples)
    q = st.text_input("…or ask your own", value=q)
    if st.button("Ask", type="primary") and q:
        with st.spinner("Analysing…"):
            r = agent.ask(q)
        st.markdown(r.answer)
        with st.expander(f"Tool calls ({r.mode} mode)"):
            st.json(r.tool_calls)

with tabs[6]:
    name = st.selectbox("Dataset", list(data.DATASETS), format_func=lambda n: f"{n} — {data.DATASETS[n]}")
    df = data.load(name)
    st.dataframe(df, width="stretch", hide_index=True)
    st.download_button("Download CSV", df.to_csv(index=False), f"{name}.csv")
