"""Data loading helpers. Every CSV carries `value_type` and `source` columns so
reported figures, derived figures and estimates are never confused."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

DATASETS = {
    "quarterly_financials": "Quarterly NOV, GOV, adjusted EBITDA, dark stores, contribution margin by player (Rs crore)",
    "annual_order_share": "Share of orders among Blinkit, Zepto and Instamart, FY24-FY26",
    "store_efficiency": "Orders per dark store per day by player",
    "dark_store_network_oct2026": "Dark-store count by platform, Sep/Oct 2026",
    "market_size": "India quick-commerce GMV (USD bn), actuals and forecasts",
    "ad_spend": "Advertising spend on quick-commerce apps (Rs crore)",
    "benchmarks": "Breakeven thresholds, AOV, guidance and other single-value benchmarks",
}

DAYS_IN_QUARTER = 91.25


@lru_cache(maxsize=None)
def load(name: str) -> pd.DataFrame:
    if name not in DATASETS:
        raise KeyError(f"Unknown dataset '{name}'. Options: {', '.join(DATASETS)}")
    df = pd.read_csv(DATA_DIR / f"{name}.csv")
    if "period_end" in df.columns:
        df["period_end"] = pd.to_datetime(df["period_end"])
    return df


def benchmark(metric: str) -> float:
    b = load("benchmarks").set_index("metric")
    return float(b.loc[metric, "value"])


def quarterly(player: str | None = None) -> pd.DataFrame:
    df = load("quarterly_financials").copy()
    if player:
        df = df[df["player"] == player]
    return df.sort_values(["player", "period_end"]).reset_index(drop=True)
