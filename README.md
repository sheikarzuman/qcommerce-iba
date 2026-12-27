# ⚡ The Quick-Commerce War: who wins India's 10-minute delivery market?

**An end-to-end business analytics project with an AI analyst agent.**
Built for *Introduction to Business Analytics* (MBA, Amrita School of Business) by **Sheik Arzuman**.

> Blinkit, Zepto and Swiggy Instamart, now joined by Amazon Now and Flipkart Minutes, are racing to open dark stores.
> **Does scale actually buy profitability, and can Blinkit's 5,000-store plan stay profitable?**

**[▶ Open the live dashboard](https://sheikarzuman.github.io/qcommerce-iba/)** (runs in your browser; the first load can take a minute)

**[Source code on GitHub](https://github.com/sheikarzuman/qcommerce-iba)**

![Forecast](reports/figures/05_blinkit_forecast.png)

## Key findings (data to Q2 FY27 / Sep 2026)

| # | Finding | Evidence |
|---|---|---|
| 1 | **The market is consolidating.** Blinkit's share of top-3 orders rose from 39.7% (FY24) to 46.6% (FY26), while Instamart's fell from 34.3% to 20.9%. | HHI 3,429 → 3,665 ("highly concentrated" > 2,500) |
| 2 | **Throughput, not store count, drives margin.** Each +₹1 lakh NOV/store/day goes with roughly +1.3 pp EBITDA margin; breakeven ≈ ₹7.9 lakh/store/day. | OLS on Blinkit quarters (R² 0.52, n = 6: directional only) |
| 3 | **Blinkit's 5,000-store plan is a bet on demand density.** It needs 9–13% NOV growth per quarter just to keep throughput flat. Hold its >60% YoY guidance and the model puts EBITDA near ₹900 cr/qtr by Q4FY28; let growth decay and EBITDA slides back toward zero. | Damped-Holt vs guidance scenarios |
| 4 | **AOV is the strongest store-level lever.** At 1,400 orders/day, moving AOV from ₹500 to ₹575 takes store margin from −0.1% to +2.4%. | Unit-economics model (assumption-based) |
| 5 | **Instamart is ~11 quarters from Swiggy's breakeven scale** (₹60k cr annualised NOV, 2.3x today) at ~8% QoQ growth. | Monte Carlo, P10–P90: 10–13 quarters |

## What's inside

```
data/                 7 CSVs; every row carries value_type (reported/derived/estimate/guidance/forecast) + source
src/qcom/
  data.py             loaders
  metrics.py          KPIs, HHI, CAGR, throughput metrics          (descriptive)
  models.py           OLS, damped Holt forecast, scenarios,
                      unit economics, Monte Carlo                   (diagnostic / predictive / prescriptive)
  tools.py            8 typed tools exposed to the LLM
  agent.py            Claude tool-use agent + offline fallback      (AI layer)
  api.py              FastAPI: /kpis /forecast /unit-economics /ask
app/streamlit_app.py  interactive dashboard (7 tabs, sliders, "Ask the analyst")
index.html            live dashboard for GitHub Pages (runs the Streamlit app in the browser via stlite)
notebooks/analysis.ipynb   the full analytical narrative, executed
evals/                LLMOps eval set: tool-selection + grounded-number checks
tests/                10 pytest tests (data provenance, models, tools, API)
reports/figures/      exported charts
```

## IBA concepts applied

| Analytics stage | Technique | Where |
|---|---|---|
| Descriptive | KPIs, growth rates, CAGR, market share, HHI | `metrics.py`, notebook §1 |
| Diagnostic | Correlation and OLS regression with significance testing and caveats | `models.throughput_margin_regression` |
| Predictive | Time-series forecasting (exponential smoothing, damped trend), scenario analysis | `models.forecast_blinkit`, `market_scenarios` |
| Prescriptive | Breakeven analysis, sensitivity tables, Monte Carlo simulation | `models.store_unit_economics`, `instamart_breakeven_mc` |
| Data management | Source-tagged datasets, derived vs reported data, validation tests | `data/`, `tests/` |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

streamlit run app/streamlit_app.py          # dashboard
pytest                                       # tests
jupyter notebook notebooks/analysis.ipynb    # analysis

export ANTHROPIC_API_KEY=sk-...              # optional: enables the LLM agent
python -m qcom.agent "Can Blinkit stay profitable at 5,000 stores?"
uvicorn qcom.api:app --reload                # REST API at :8000/docs
python evals/run_evals.py                    # agent evals
```

Without an API key the agent falls back to a deterministic keyword router, so the dashboard and tests run offline. The eval set targets the LLM mode; the offline router passes 4 of 7.

## The AI analyst

The live web dashboard always uses the offline keyword router, because an API key in a public page would be exposed. Run the app locally with a key for the full agent.

The agent cannot quote numbers from memory. It must call tools (`kpis`, `get_dataset`, `throughput_regression`, `blinkit_forecast`, `unit_economics`, `instamart_breakeven`, `market_scenarios`), and the system prompt makes it label each figure as reported, estimate or forecast. That design suits client-facing analytics, where a hallucinated number costs trust. `evals/` checks both tool choice and whether the answer contains the right grounded figure.

## Data and honesty notes

- Company figures come from Eternal, Swiggy and Zepto shareholder letters and filings **as reported by** Inc42, Business Today, Business Standard, Outlook Business and ClickPost. Market data comes from Redseer & Google, DAM Capital, Datum and Pitch Madison. Every row's `source` column names its origin.
- Some quarters are **back-calculated** from reported growth rates (`value_type = derived`). Example: Blinkit Q1FY26 NOV is backed out of the +27% QoQ and +86% YoY rates.
- Instamart Q4FY26 adjusted EBITDA is −₹858 cr in Swiggy's segment reporting, but Eternal's comparison cites −₹1,009 cr. The dataset uses Swiggy's figure and notes the gap.
- Store unit-economics inputs (gross margin, delivery cost, fixed cost) are **assumptions**, calibrated so breakeven lands near Redseer's 1,200–1,250 orders/day metro benchmark.
- Amazon Now and Flipkart Minutes disclose no financials; they appear only in store counts.
- Forecasts are model scenarios, not investment advice or company guidance.

## Next steps

- City-level dark-store data (CLSA counts) → geographic clustering
- Scrape app prices across platforms → price-dispersion analysis
- Add Zepto quarterly series once its RHP is filed (IPO expected Feb–May 2027)
