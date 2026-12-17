"""Generates analysis.ipynb. Run: python notebooks/build_notebook.py && jupyter nbconvert --execute --inplace notebooks/analysis.ipynb"""
import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# The Quick-Commerce War: Who Wins India's 10-Minute Delivery Market?
**Introduction to Business Analytics (IBA) portfolio project | Sheik Arzuman, Amrita School of Business**

**Business question:** Blinkit, Zepto and Swiggy Instamart (and now Amazon Now and Flipkart Minutes) are racing to open dark stores.
*Does scale actually buy profitability, and can Blinkit's 5,000-store plan stay profitable?*

| Analytics stage | What this notebook does |
|---|---|
| Descriptive | Market size, order share, HHI concentration, store networks |
| Diagnostic | Store throughput vs EBITDA margin (OLS regression) |
| Predictive | Blinkit NOV forecast (damped Holt) under two growth scenarios; market GMV scenarios |
| Prescriptive | Dark-store unit-economics model, breakeven and sensitivity; Monte Carlo on Instamart's breakeven timing |

**Data note:** every figure lives in `data/*.csv` with a `value_type` (reported / derived / estimate / guidance / forecast) and a `source` column.
Company figures come from Eternal, Swiggy and Zepto filings as reported in the business press (Dec 2026). The unit-economics inputs are **assumptions**, labelled as such.
""")

code("""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.cwd().parent / "src"))
import pandas as pd, numpy as np, matplotlib.pyplot as plt
from qcom import data, metrics, models
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 20)
FIG = pathlib.Path.cwd().parent / "reports" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
COL = {"Blinkit": "#E8A317", "Zepto": "#6B3FA0", "Instamart": "#E2622B", "Flipkart Minutes": "#2874F0",
       "Amazon Now": "#232F3E", "BigBasket & others": "#8A9A5B"}
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25})
""")

md("## 1. Descriptive: how big, how fast, how concentrated?")
code("""
k = metrics.latest_kpis(); pd.Series(k)
""")
code("""
mkt = data.load("market_size"); scen = models.market_scenarios()
fig, ax = plt.subplots(figsize=(8,4))
for s, g in scen.groupby("scenario", sort=False):
    ax.plot(g["fiscal_year"], g["gmv_usd_bn"], marker="o", label=s)
ax.set_title("India quick-commerce GMV: FY26 actual ($13B) and FY31 scenarios"); ax.set_ylabel("USD bn"); ax.legend()
fig.tight_layout(); fig.savefig(FIG/"01_market_scenarios.png"); plt.show()
print("FY22->FY26 CAGR: %.0f%%" % (metrics.cagr(0.4, 13, 4)*100), "| Redseer/Google FY31 range: $70-90B")
""")
code("""
share = data.load("annual_order_share").pivot(index="fiscal_year", columns="player", values="order_share_pct")
h = metrics.hhi_by_year().set_index("fiscal_year")
fig, ax = plt.subplots(1, 2, figsize=(11,4))
share[["Blinkit","Zepto","Instamart"]].plot(kind="bar", stacked=True, ax=ax[0], color=[COL[c] for c in ["Blinkit","Zepto","Instamart"]], rot=0)
ax[0].set_title("Share of orders among the top 3 (%)"); ax[0].legend(loc="lower right", fontsize=8)
ax[1].plot(h.index, h["hhi"], marker="o", color="black"); ax[1].axhline(2500, ls="--", c="grey")
ax[1].text(0, 2560, "'highly concentrated' (2,500)", fontsize=8); ax[1].set_title("HHI on top-3 order share")
fig.tight_layout(); fig.savefig(FIG/"02_share_hhi.png"); plt.show()
h
""")
md("""
**Insight 1.** The market is consolidating, not fragmenting. Blinkit's order share rose from 39.7% to 46.6% in two years while Instamart's fell from 34.3% to 20.9%. HHI climbed from ~3,430 to ~3,665, which is a highly concentrated market even before Amazon and Flipkart are counted.
""")
code("""
net = data.load("dark_store_network_oct2026").sort_values("dark_stores")
fig, ax = plt.subplots(figsize=(8,3.6))
ax.barh(net["player"], net["dark_stores"], color=[COL[p] for p in net["player"]])
for y, v in enumerate(net["dark_stores"]): ax.text(v+20, y, f"{v:,}", va="center", fontsize=9)
ax.set_title(f"Dark stores by platform, Sep/Oct 2026 (total ≈ {net.dark_stores.sum():,})")
fig.tight_layout(); fig.savefig(FIG/"03_store_network.png"); plt.show()
net[["player","dark_stores","as_of","value_type"]]
""")

md("## 2. Diagnostic: did store throughput drive Blinkit's swing to profit?")
code("""
bm = metrics.blinkit_unit_metrics()
bm[["quarter","nov_cr","dark_stores","nov_per_store_day_lakh","adj_ebitda_cr","ebitda_margin_pct","nov_yoy_pct"]].round(2)
""")
code("""
res, be, d = models.throughput_margin_regression()
print(res.summary().tables[1]); print(f"R² = {res.rsquared:.2f}, n = {int(res.nobs)}")
print(f"Breakeven throughput ≈ ₹{be:.2f} lakh NOV per store per day")
fig, ax = plt.subplots(figsize=(7,4))
ax.scatter(d["nov_per_store_day_lakh"], d["ebitda_margin_pct"], color=COL["Blinkit"], s=60, zorder=3)
for _, r in d.iterrows(): ax.annotate(r["quarter"], (r["nov_per_store_day_lakh"], r["ebitda_margin_pct"]), fontsize=8, xytext=(4,4), textcoords="offset points")
xs = np.linspace(6.9, 9.2, 50); ax.plot(xs, res.params.iloc[0] + res.params.iloc[1]*xs, ls="--", c="black")
ax.axhline(0, c="grey", lw=.8); ax.axvline(be, c="red", lw=.8, ls=":")
ax.set_xlabel("NOV per store per day (₹ lakh)"); ax.set_ylabel("Adj. EBITDA margin (% NOV)")
ax.set_title("Blinkit: throughput vs margin")
fig.tight_layout(); fig.savefig(FIG/"04_throughput_margin.png"); plt.show()
""")
md("""
**Insight 2.** Each extra ₹1 lakh of NOV per store per day is associated with roughly +1.3 percentage points of EBITDA margin. Breakeven sits near ₹7.9 lakh/store/day.
**Caveat:** n = 6 quarters, p ≈ 0.10, and time trends (the inventory-model switch, ad income) are confounded with throughput. Read it as *directional evidence, not causation*. Store-level data would be the next step.

The orders view tells the same story. Zepto runs the densest stores (~2,140 orders/store/day) yet still loses money, because DAM Capital estimates its breakeven at ~3,000. Density only matters relative to the cost base.
""")
code("""
eff = data.load("store_efficiency"); eff
""")

md("## 3. Predictive: can Blinkit's 5,000-store plan stay profitable?")
code("""
fs = models.forecast_scenarios(); req = models.required_growth_for_flat_throughput()
fig, ax = plt.subplots(1, 2, figsize=(12,4))
hist = bm.dropna(subset=["nov_cr"])
ax[0].plot(hist["quarter"], hist["nov_cr"], marker="o", c=COL["Blinkit"], label="Actual")
ax[1].plot(hist["quarter"], hist["adj_ebitda_cr"], marker="o", c=COL["Blinkit"], label="Actual")
for (s, g), c in zip(fs.groupby("scenario", sort=False), ["#999", "#2a9d8f"]):
    ax[0].plot(g["quarter"], g["nov_cr_fc"], marker="o", ls="--", c=c, label=s)
    ax[1].plot(g["quarter"], g["adj_ebitda_cr_fc"], marker="o", ls="--", c=c, label=s)
ax[0].set_title("Blinkit NOV (₹ cr)"); ax[1].set_title("Blinkit adj. EBITDA (₹ cr)"); ax[1].axhline(0, c="grey", lw=.8)
for a in ax: a.tick_params(axis="x", rotation=60, labelsize=8); a.legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG/"05_blinkit_forecast.png"); plt.show()
display(fs.pivot(index="quarter", columns="scenario", values="adj_ebitda_cr_fc").loc[models.FORECAST_QUARTERS])
req
""")
md("""
**Insight 3.** Store guidance (3,500 by Mar-27, 5,000 by Mar-28) means Blinkit must grow NOV about 9–13% *per quarter* just to keep per-store throughput flat.
- If growth keeps to management's >60% YoY path, throughput rises and the model puts EBITDA near ₹900 cr/quarter by Q4FY28.
- If growth decays the way a damped trend suggests, new stores dilute throughput and EBITDA slides back toward zero.

**The 5,000-store plan is a bet on demand density, not a guaranteed margin story.** These are model scenarios, not company guidance.
""")

md("## 4. Prescriptive: dark-store unit economics")
code("""
base = models.store_unit_economics(); pd.Series(base)
""")
code("""
grid = models.sensitivity_grid()
fig, ax = plt.subplots(figsize=(8,4.5))
im = ax.imshow(grid.values, cmap="RdYlGn", aspect="auto", vmin=-6, vmax=6, origin="lower")
ax.set_xticks(range(len(grid.columns)), [f"₹{c}" for c in grid.columns]); ax.set_yticks(range(len(grid.index)), grid.index)
for i in range(grid.shape[0]):
    for j in range(grid.shape[1]): ax.text(j, i, f"{grid.values[i,j]:.1f}", ha="center", va="center", fontsize=7)
ax.set_xlabel("Average order value"); ax.set_ylabel("Orders per store per day"); ax.set_title("Store EBITDA margin (% NOV): sensitivity")
fig.colorbar(im); fig.tight_layout(); fig.savefig(FIG/"06_unit_econ_heatmap.png"); plt.show()
""")
md("""
**Insight 4.** With the calibrated assumptions, a store breaks even at ~1,270 orders/day, close to Redseer's 1,200–1,250 metro benchmark.
AOV is the strongest lever: at 1,400 orders/day, moving AOV from ₹500 to ₹575 flips margin from loss to clearly positive. That is why every player is pushing electronics, beauty and larger baskets.
Store-level EBITDA is above company EBITDA because corporate overhead, marketing and new-store losses are excluded.
""")
code("""
mc = models.instamart_breakeven_mc()
fig, ax = plt.subplots(figsize=(7,3.5))
ax.hist(mc["samples"][~np.isnan(mc["samples"])], bins=range(5, 20), color=COL["Instamart"], edgecolor="white")
ax.set_title(f"Instamart: quarters to reach ₹60k cr annualised NOV (median {mc['median_quarters']:.0f})")
ax.set_xlabel("Quarters after Q2FY27"); fig.tight_layout(); fig.savefig(FIG/"07_instamart_mc.png"); plt.show()
{k: v for k, v in mc.items() if k != "samples"}
""")
md("""
**Insight 5.** Swiggy says Instamart breaks even at about 2.3x today's scale (₹60,000 cr annualised NOV). At its recent ~8% QoQ growth, the Monte Carlo puts that about 11 quarters out (P10–P90: 10–13), around **FY30**.
Every quarter of that runway costs ~₹800–900 cr in losses, while Blinkit already earns EBITDA and Amazon and Flipkart can fund losses from other businesses.

## 5. Recommendations
1. **For Blinkit:** gate store openings on throughput. Open a store only where the cluster is above ~₹8 lakh NOV/store/day, and track NOV/store/day as the north-star KPI beside store count.
2. **For Instamart:** compete on AOV and category depth (non-grocery is 18.5% of GOV), not store count. Matching Blinkit's network would push breakeven further out.
3. **For Zepto:** density is already best-in-class, so the gap is cost per order. Inventory and ad monetisation matter more than more stores before its IPO window (Feb–May 2027).
4. **For FMCG brands (Marico, Dabur, Tata Consumer):** quick commerce is becoming a ~2-player channel. Negotiate joint business plans now, while Instamart, Zepto and Amazon still compete for assortment.

**Limitations:** quarterly disclosures only (small n). Some quarters are back-calculated from reported growth rates (`value_type = derived`). Unit-economics inputs are assumptions. Amazon Now and Flipkart Minutes disclose no financials.
""")

nb["cells"] = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).with_name("analysis.ipynb")
nbf.write(nb, out)
print("wrote", out)
