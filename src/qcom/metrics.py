"""Descriptive and diagnostic metrics (IBA modules: descriptive analytics, KPIs)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import DAYS_IN_QUARTER, load, quarterly


def hhi(shares_pct) -> float:
    """Herfindahl-Hirschman Index on percentage shares (0-10,000).
    > 2,500 is 'highly concentrated' under US DoJ guidelines."""
    s = np.asarray(list(shares_pct), dtype=float)
    return float((s ** 2).sum())


def hhi_by_year() -> pd.DataFrame:
    df = load("annual_order_share")
    out = df.groupby("fiscal_year")["order_share_pct"].apply(hhi).rename("hhi").reset_index()
    out["leader_share"] = df.groupby("fiscal_year")["order_share_pct"].max().values
    return out


def cagr(start: float, end: float, years: float) -> float:
    return (end / start) ** (1 / years) - 1


def blinkit_unit_metrics() -> pd.DataFrame:
    """Adds throughput and margin KPIs to Blinkit's quarterly series."""
    df = quarterly("Blinkit").copy()
    df["avg_stores"] = df["dark_stores"].rolling(2).mean()
    df["nov_per_store_day_lakh"] = df["nov_cr"] * 1e7 / (df["avg_stores"] * DAYS_IN_QUARTER) / 1e5
    df["ebitda_margin_pct"] = df["adj_ebitda_cr"] / df["nov_cr"] * 100
    df["nov_qoq_pct"] = df["nov_cr"].pct_change() * 100
    df["nov_yoy_pct"] = df["nov_cr"].pct_change(4) * 100
    df["stores_added"] = df["dark_stores"].diff()
    return df


def instamart_unit_metrics() -> pd.DataFrame:
    df = quarterly("Instamart").copy()
    df["ebitda_margin_pct_nov"] = df["adj_ebitda_cr"] / df["nov_cr"] * 100
    df["annualised_nov_cr"] = df["nov_cr"] * 4
    return df


def latest_kpis() -> dict:
    b = blinkit_unit_metrics().dropna(subset=["nov_cr"]).iloc[-1]
    i = instamart_unit_metrics().dropna(subset=["nov_cr"]).iloc[-1]
    share = load("annual_order_share").query("fiscal_year == 'FY26'").set_index("player")["order_share_pct"]
    mkt = load("market_size").set_index("fiscal_year")["gmv_usd_bn"]
    return {
        "market_gmv_fy26_usd_bn": float(mkt["FY26"]),
        "market_cagr_fy22_fy26_pct": round(cagr(mkt["FY22"], mkt["FY26"], 4) * 100, 1),
        "blinkit_order_share_fy26_pct": float(share["Blinkit"]),
        "hhi_fy26": round(hhi(share.values)),
        "blinkit_latest_quarter": b["quarter"],
        "blinkit_nov_cr": float(b["nov_cr"]),
        "blinkit_nov_yoy_pct": round(float(b["nov_yoy_pct"]), 1),
        "blinkit_ebitda_cr": float(b["adj_ebitda_cr"]),
        "blinkit_ebitda_margin_pct": round(float(b["ebitda_margin_pct"]), 2),
        "blinkit_stores": int(b["dark_stores"]),
        "instamart_latest_quarter": i["quarter"],
        "instamart_nov_cr": float(i["nov_cr"]),
        "instamart_ebitda_cr": float(i["adj_ebitda_cr"]),
        "instamart_stores": int(i["dark_stores"]),
    }
