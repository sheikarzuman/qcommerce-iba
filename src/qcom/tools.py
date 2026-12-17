"""Tools the AI analyst can call. Each returns JSON-serialisable data, so every
number the agent states comes from code, not from the model's memory."""
from __future__ import annotations

import json
from typing import Any, Callable

import numpy as np
import pandas as pd

from . import data, metrics, models


def _records(df: pd.DataFrame, limit: int = 60) -> list[dict]:
    df = df.head(limit).copy()
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            df[c] = df[c].dt.strftime("%Y-%m-%d")
    return json.loads(df.to_json(orient="records"))


def list_datasets() -> dict:
    return data.DATASETS


def get_dataset(name: str, player: str | None = None) -> list[dict]:
    df = data.load(name)
    if player and "player" in df.columns:
        df = df[df["player"].str.lower() == player.lower()]
    return _records(df)


def kpis() -> dict:
    return {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in metrics.latest_kpis().items()}


def throughput_regression() -> dict:
    res, be, df = models.throughput_margin_regression()
    return {
        "dependent": "Blinkit adj. EBITDA margin (% NOV)",
        "independent": "NOV per store per day (Rs lakh)",
        "intercept": round(float(res.params.iloc[0]), 3),
        "slope_pp_per_lakh": round(float(res.params.iloc[1]), 3),
        "r_squared": round(float(res.rsquared), 3),
        "p_value_slope": round(float(res.pvalues.iloc[1]), 3),
        "n_quarters": int(res.nobs),
        "breakeven_lakh_per_store_day": round(be, 2),
        "caveat": "Small sample; time trends are confounded with throughput. Directional only.",
    }


def blinkit_forecast(scenario: str = "both", qoq_growth: float | None = None) -> list[dict]:
    """scenario: 'decay', 'guidance', 'both', or pass qoq_growth (e.g. 0.10) for a custom path."""
    if qoq_growth is not None:
        f = models.forecast_blinkit(qoq_growth=qoq_growth)
        f.insert(0, "scenario", f"custom {qoq_growth:.1%} QoQ")
        return _records(f)
    f = models.forecast_scenarios()
    if scenario == "decay":
        f = f[f["scenario"].str.startswith("Growth decays")]
    elif scenario == "guidance":
        f = f[f["scenario"].str.startswith("Mgmt")]
    return _records(f)


def unit_economics(**overrides) -> dict:
    allowed = set(models.StoreAssumptions.__dataclass_fields__)
    clean = {k: float(v) for k, v in overrides.items() if k in allowed and v is not None}
    out = models.store_unit_economics(**clean)
    out["note"] = "Illustrative store-level model; inputs are assumptions, calibrated to Redseer's ~1,200-1,250 orders/day metro breakeven."
    return out


def instamart_breakeven(qoq_mean: float = 0.08, qoq_sd: float = 0.035) -> dict:
    r = models.instamart_breakeven_mc(qoq_mean=qoq_mean, qoq_sd=qoq_sd)
    r.pop("samples")
    return {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in r.items()}


def market_scenarios() -> list[dict]:
    return _records(models.market_scenarios())


REGISTRY: dict[str, Callable[..., Any]] = {
    "list_datasets": list_datasets,
    "get_dataset": get_dataset,
    "kpis": kpis,
    "throughput_regression": throughput_regression,
    "blinkit_forecast": blinkit_forecast,
    "unit_economics": unit_economics,
    "instamart_breakeven": instamart_breakeven,
    "market_scenarios": market_scenarios,
}

_num = {"type": "number"}
SCHEMAS = [
    {"name": "list_datasets", "description": "List available datasets and what they contain.", "input_schema": {"type": "object", "properties": {}}},
    {"name": "get_dataset", "description": "Return rows of a dataset (with value_type and source columns). Optionally filter by player (Blinkit, Zepto, Instamart, ...).",
     "input_schema": {"type": "object", "properties": {"name": {"type": "string", "enum": list(data.DATASETS)}, "player": {"type": "string"}}, "required": ["name"]}},
    {"name": "kpis", "description": "Headline KPIs: market size, CAGR, order share, HHI, latest Blinkit and Instamart NOV/EBITDA/stores.", "input_schema": {"type": "object", "properties": {}}},
    {"name": "throughput_regression", "description": "OLS of Blinkit EBITDA margin on NOV per store per day; gives slope, R², p-value, breakeven throughput.", "input_schema": {"type": "object", "properties": {}}},
    {"name": "blinkit_forecast", "description": "Blinkit NOV, store plan, margin and EBITDA forecast to Q4FY28. scenario = decay | guidance | both, or set qoq_growth for a custom constant growth rate.",
     "input_schema": {"type": "object", "properties": {"scenario": {"type": "string", "enum": ["decay", "guidance", "both"]}, "qoq_growth": _num}}},
    {"name": "unit_economics", "description": "Per-dark-store daily P&L and breakeven orders. Override any assumption: aov_inr, gross_margin_pct, delivery_cost_per_order, other_variable_per_order, fixed_cost_per_store_day, orders_per_store_day.",
     "input_schema": {"type": "object", "properties": {k: _num for k in ["aov_inr", "gross_margin_pct", "delivery_cost_per_order", "other_variable_per_order", "fixed_cost_per_store_day", "orders_per_store_day"]}}},
    {"name": "instamart_breakeven", "description": "Monte Carlo of quarters until Instamart reaches Rs 60,000 cr annualised NOV (Swiggy's breakeven scale). qoq_mean and qoq_sd are quarterly growth (decimals).",
     "input_schema": {"type": "object", "properties": {"qoq_mean": _num, "qoq_sd": _num}}},
    {"name": "market_scenarios", "description": "India quick-commerce GMV paths FY26-FY31 under bear/base/bull CAGR.", "input_schema": {"type": "object", "properties": {}}},
]


def call(name: str, args: dict | None = None) -> Any:
    if name not in REGISTRY:
        return {"error": f"unknown tool {name}"}
    try:
        return REGISTRY[name](**(args or {}))
    except Exception as e:  # surface errors to the model instead of crashing the loop
        return {"error": f"{type(e).__name__}: {e}"}
