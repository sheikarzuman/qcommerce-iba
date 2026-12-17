import json

import pytest
from fastapi.testclient import TestClient

from qcom import agent, data, metrics, models, tools
from qcom.api import app


def test_every_dataset_has_provenance():
    for name in data.DATASETS:
        df = data.load(name)
        assert {"value_type", "source"} <= set(df.columns), name
        assert df["source"].notna().all(), name


def test_hhi_rising_and_highly_concentrated():
    h = metrics.hhi_by_year().set_index("fiscal_year")["hhi"]
    assert h["FY24"] < h["FY25"] < h["FY26"]
    assert h["FY26"] > 2500


def test_order_shares_sum_to_100():
    s = data.load("annual_order_share").groupby("fiscal_year")["order_share_pct"].sum()
    assert ((s - 100).abs() < 0.5).all()


def test_regression_slope_positive():
    res, be, _ = models.throughput_margin_regression()
    assert res.params.iloc[1] > 0 and 6 < be < 10


def test_unit_economics_breakeven_near_redseer_benchmark():
    r = models.store_unit_economics()
    assert 1150 <= r["breakeven_orders_per_day"] <= 1350
    assert models.store_unit_economics(orders_per_store_day=r["breakeven_orders_per_day"])["store_ebitda_per_day_inr"] == pytest.approx(0, abs=100)


def test_forecast_shapes_and_scenario_ordering():
    f = models.forecast_scenarios()
    assert len(f) == 12
    q4 = f[f.quarter == "Q4FY28"].set_index("scenario")["adj_ebitda_cr_fc"]
    assert q4.filter(like="Mgmt").iloc[0] > q4.filter(like="decays").iloc[0]


def test_tools_are_json_serialisable():
    for s in tools.SCHEMAS:
        json.dumps(tools.call(s["name"], {"name": "benchmarks"} if s["name"] == "get_dataset" else {}), default=str)


def test_bad_tool_input_returns_error_not_exception():
    assert "error" in tools.call("get_dataset", {"name": "nope"})


def test_offline_agent_routes(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert agent.ask("Can Blinkit stay profitable at 5,000 stores?").tool_calls[0]["tool"] == "blinkit_forecast"
    assert agent.ask("When does Instamart break even?").tool_calls[0]["tool"] == "instamart_breakeven"


def test_api(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    c = TestClient(app)
    assert c.get("/kpis").json()["blinkit_stores"] == 2751
    assert c.post("/ask", json={"question": "market overview"}).json()["mode"] == "offline"
