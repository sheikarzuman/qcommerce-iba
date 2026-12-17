"""Diagnostic, predictive and prescriptive models.

1. throughput_margin_regression  - OLS: Blinkit EBITDA margin vs NOV per store per day
2. forecast_blinkit              - damped-trend exponential smoothing on log NOV + guidance store path
3. market_scenarios              - GMV bear/base/bull paths to FY31
4. store_unit_economics          - per-store daily P&L and breakeven orders (assumption-driven)
5. instamart_breakeven_mc        - Monte Carlo: quarters until Instamart hits Swiggy's Rs 60k cr NOV breakeven scale
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from .data import DAYS_IN_QUARTER, benchmark, load
from .metrics import blinkit_unit_metrics, instamart_unit_metrics


# ---------------------------------------------------------------- 1. regression
def throughput_margin_regression():
    """Does store throughput explain Blinkit's swing to profit?
    Returns fitted statsmodels result and the breakeven throughput (Rs lakh NOV/store/day)."""
    df = blinkit_unit_metrics().dropna(subset=["nov_per_store_day_lakh", "ebitda_margin_pct"])
    X = sm.add_constant(df["nov_per_store_day_lakh"])
    res = sm.OLS(df["ebitda_margin_pct"], X).fit()
    a, b = res.params["const"], res.params["nov_per_store_day_lakh"]
    breakeven = -a / b
    return res, float(breakeven), df


def margin_at_throughput(res, lakh_per_store_day: float) -> float:
    return float(res.params["const"] + res.params["nov_per_store_day_lakh"] * lakh_per_store_day)


# ---------------------------------------------------------------- 2. forecast
FORECAST_QUARTERS = ["Q3FY27", "Q4FY27", "Q1FY28", "Q2FY28", "Q3FY28", "Q4FY28"]


def forecast_blinkit(horizon: int = 6, damping: float = 0.9, qoq_growth: float | None = None) -> pd.DataFrame:
    """Forecast Blinkit NOV with damped-trend Holt on log(NOV); stores follow
    company guidance (3,500 by Mar-27, 5,000 by Mar-28) linearly; margin from
    the throughput regression. Outputs are model estimates, not guidance."""
    hist = blinkit_unit_metrics().dropna(subset=["nov_cr"])
    if qoq_growth is None:
        y = np.log(hist["nov_cr"].values)
        model = ExponentialSmoothing(y, trend="add", damped_trend=True, initialization_method="estimated")
        fit = model.fit(damping_trend=damping, optimized=True)
        fc = np.exp(fit.forecast(horizon))
    else:  # constant growth path, e.g. management's ">60% NOV CAGR" ~ 12.5% QoQ
        fc = hist["nov_cr"].iloc[-1] * (1 + qoq_growth) ** np.arange(1, horizon + 1)

    last_stores = hist["dark_stores"].iloc[-1]
    s27, s28 = benchmark("blinkit_store_target_mar27"), benchmark("blinkit_store_target_mar28")
    path = [last_stores + (s27 - last_stores) * (k / 2) for k in (1, 2)]
    path += [s27 + (s28 - s27) * (k / 4) for k in (1, 2, 3, 4)]
    stores = np.array(path[:horizon])

    res, _, _ = throughput_margin_regression()
    prev = np.concatenate([[last_stores], stores[:-1]])
    avg = (prev + stores) / 2
    tput = fc * 1e7 / (avg * DAYS_IN_QUARTER) / 1e5
    margin = np.array([margin_at_throughput(res, t) for t in tput])
    cap = benchmark("blinkit_ltm_ebitda_target_pct")
    margin = np.clip(margin, None, cap)
    return pd.DataFrame({
        "quarter": FORECAST_QUARTERS[:horizon],
        "nov_cr_fc": fc.round(0),
        "dark_stores_plan": stores.round(0),
        "nov_per_store_day_lakh_fc": tput.round(2),
        "ebitda_margin_pct_fc": margin.round(2),
        "adj_ebitda_cr_fc": (fc * margin / 100).round(0),
        "value_type": "model_forecast",
    })


SCENARIOS = {
    "Growth decays (damped Holt)": dict(damping=0.9),
    "Mgmt guidance (60% YoY = 12.5% QoQ)": dict(qoq_growth=1.6 ** 0.25 - 1),
}


def forecast_scenarios() -> pd.DataFrame:
    frames = []
    for name, kw in SCENARIOS.items():
        f = forecast_blinkit(**kw)
        f.insert(0, "scenario", name)
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


def required_growth_for_flat_throughput() -> pd.DataFrame:
    """NOV growth Blinkit needs each quarter just to keep NOV/store/day flat
    while following its store guidance."""
    f = forecast_blinkit()
    stores = np.concatenate([[blinkit_unit_metrics()["dark_stores"].iloc[-1]], f["dark_stores_plan"].values])
    avg = (stores[1:] + stores[:-1]) / 2
    prev_avg = np.concatenate([[blinkit_unit_metrics()["avg_stores"].iloc[-1]], avg[:-1]])
    return pd.DataFrame({"quarter": f["quarter"], "required_nov_qoq_pct": ((avg / prev_avg - 1) * 100).round(1)})


# ---------------------------------------------------------------- 3. market scenarios
def market_scenarios(base_year_gmv: float | None = None) -> pd.DataFrame:
    gmv0 = base_year_gmv or float(load("market_size").set_index("fiscal_year").loc["FY26", "gmv_usd_bn"])
    scen = {"bear (30% CAGR)": 0.30, "base (41% CAGR)": 0.41, "bull (48% CAGR)": 0.48}
    years = [f"FY{y}" for y in range(26, 32)]
    rows = []
    for name, g in scen.items():
        for k, yr in enumerate(years):
            rows.append({"scenario": name, "fiscal_year": yr, "gmv_usd_bn": round(gmv0 * (1 + g) ** k, 1)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 4. unit economics
@dataclass
class StoreAssumptions:
    """Illustrative per-store assumptions, calibrated so breakeven sits near
    Redseer's 1,200-1,250 orders/store/day metro benchmark. Edit freely."""
    aov_inr: float = 525.0               # Blinkit NOV per order, Q2 FY27 (derived)
    gross_margin_pct: float = 19.0       # product margin + ad income + fees, % of NOV (assumption)
    delivery_cost_per_order: float = 42.0  # last-mile rider cost (assumption)
    other_variable_per_order: float = 9.0  # packaging, payment gateway, shrinkage (assumption)
    fixed_cost_per_store_day: float = 62_000.0  # rent, staff, power, tech allocation (assumption)
    orders_per_store_day: float = 1_400.0


def store_unit_economics(a: StoreAssumptions | None = None, **overrides) -> dict:
    a = a or StoreAssumptions()
    if overrides:
        a = StoreAssumptions(**{**asdict(a), **overrides})
    contrib = a.aov_inr * a.gross_margin_pct / 100 - a.delivery_cost_per_order - a.other_variable_per_order
    daily_ebitda = contrib * a.orders_per_store_day - a.fixed_cost_per_store_day
    breakeven = a.fixed_cost_per_store_day / contrib if contrib > 0 else float("inf")
    nov_day = a.aov_inr * a.orders_per_store_day
    return {
        **asdict(a),
        "contribution_per_order_inr": round(contrib, 2),
        "store_ebitda_per_day_inr": round(daily_ebitda, 0),
        "store_ebitda_margin_pct": round(daily_ebitda / nov_day * 100, 2),
        "breakeven_orders_per_day": round(breakeven, 0),
        "annual_store_ebitda_lakh": round(daily_ebitda * 365 / 1e5, 1),
    }


def sensitivity_grid(orders=range(600, 3001, 200), aovs=(450, 500, 525, 575, 625)) -> pd.DataFrame:
    rows = []
    for aov in aovs:
        for o in orders:
            r = store_unit_economics(aov_inr=aov, orders_per_store_day=o)
            rows.append({"aov_inr": aov, "orders_per_store_day": o, "store_ebitda_margin_pct": r["store_ebitda_margin_pct"]})
    return pd.DataFrame(rows).pivot(index="orders_per_store_day", columns="aov_inr", values="store_ebitda_margin_pct")


# ---------------------------------------------------------------- 5. Monte Carlo
def instamart_breakeven_mc(n: int = 20_000, qoq_mean: float = 0.08, qoq_sd: float = 0.035,
                           max_q: int = 24, seed: int = 7) -> dict:
    """Quarters until Instamart's annualised NOV reaches Swiggy's stated
    Rs 60,000 cr breakeven scale. QoQ growth ~ Normal(mean, sd), drawn per quarter.
    Default mean ~ its recent run-rate (Q2FY27 NOV +13% QoQ, +35% YoY => ~7.8%/qtr)."""
    rng = np.random.default_rng(seed)
    start = float(instamart_unit_metrics().dropna(subset=["nov_cr"]).iloc[-1]["annualised_nov_cr"])
    target = benchmark("instamart_breakeven_annual_nov")
    g = rng.normal(qoq_mean, qoq_sd, size=(n, max_q))
    paths = start * np.cumprod(1 + g, axis=1)
    hit = paths >= target
    q = np.where(hit.any(axis=1), hit.argmax(axis=1) + 1, np.nan)
    reached = ~np.isnan(q)
    return {
        "start_annualised_nov_cr": start,
        "target_annualised_nov_cr": target,
        "scale_multiple_needed": round(target / start, 2),
        "p_reach_within_horizon": round(reached.mean(), 3),
        "median_quarters": float(np.nanmedian(q)),
        "p10_quarters": float(np.nanpercentile(q, 10)),
        "p90_quarters": float(np.nanpercentile(q, 90)),
        "samples": q,
    }
