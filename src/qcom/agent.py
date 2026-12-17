"""AI Market Analyst: a tool-using Claude agent over the quick-commerce datasets.

    python -m qcom.agent "Can Blinkit stay profitable at 5,000 stores?"

Needs ANTHROPIC_API_KEY. Without a key it falls back to a deterministic
keyword router, so the demo, dashboard and tests still work offline.
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field

from . import tools

MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")
MAX_STEPS = 8

SYSTEM = """You are a market analyst covering India's quick-commerce sector (Blinkit, Zepto,
Swiggy Instamart, Flipkart Minutes, Amazon Now). Answer only from tool results.
Rules:
- Call tools for every number you state; never quote figures from memory.
- Say whether a figure is reported, derived, an estimate, guidance or a model forecast (value_type).
- Mention the source for key company figures.
- Flag caveats (small samples, assumptions) briefly.
- Be concise: lead with the answer in 1-2 sentences, then 3-5 supporting bullets.
Currency: Rs crore unless stated. Fiscal year runs April-March (Q2FY27 = Jul-Sep 2026)."""


@dataclass
class AgentResult:
    answer: str
    tool_calls: list[dict] = field(default_factory=list)
    mode: str = "llm"


def ask(question: str, history: list[dict] | None = None, verbose: bool = False) -> AgentResult:
    if not os.getenv("ANTHROPIC_API_KEY"):
        return offline_answer(question)

    import anthropic

    client = anthropic.Anthropic()
    messages = list(history or []) + [{"role": "user", "content": question}]
    trace: list[dict] = []
    for _ in range(MAX_STEPS):
        resp = client.messages.create(model=MODEL, max_tokens=1500, system=SYSTEM,
                                      tools=tools.SCHEMAS, messages=messages)
        messages.append({"role": "assistant", "content": resp.content})
        if resp.stop_reason != "tool_use":
            text = "".join(b.text for b in resp.content if b.type == "text")
            return AgentResult(text, trace)
        results = []
        for b in resp.content:
            if b.type == "tool_use":
                out = tools.call(b.name, b.input)
                trace.append({"tool": b.name, "input": b.input})
                if verbose:
                    print(f"  -> {b.name}({b.input})", file=sys.stderr)
                results.append({"type": "tool_result", "tool_use_id": b.id,
                                "content": json.dumps(out, default=str)[:12000]})
        messages.append({"role": "user", "content": results})
    return AgentResult("Stopped after max tool steps; try a narrower question.", trace)


# ------------------------------------------------------------------ offline fallback
def offline_answer(q: str) -> AgentResult:
    ql = q.lower()
    if any(w in ql for w in ["5,000", "5000", "forecast", "future", "stay profitable", "fy28"]):
        f = tools.blinkit_forecast("both")
        last = {r["scenario"]: r for r in f if r["quarter"] == "Q4FY28"}
        lines = [f"- {s}: NOV Rs {r['nov_cr_fc']:,.0f} cr, EBITDA Rs {r['adj_ebitda_cr_fc']:,.0f} cr ({r['ebitda_margin_pct_fc']}% margin)" for s, r in last.items()]
        ans = ("It depends on demand keeping pace with stores. At 5,000 stores (Q4FY28, model forecast):\n" + "\n".join(lines) +
               "\n- Blinkit needs ~9-13% NOV growth per quarter just to hold throughput flat.")
        return AgentResult(ans, [{"tool": "blinkit_forecast", "input": {"scenario": "both"}}], "offline")
    if any(w in ql for w in ["instamart", "swiggy", "breakeven", "break even"]):
        r = tools.instamart_breakeven()
        ans = (f"Instamart needs {r['scale_multiple_needed']}x its current annualised NOV (Rs {r['start_annualised_nov_cr']:,.0f} cr -> Rs 60,000 cr). "
               f"At ~8% QoQ growth the Monte Carlo median is {r['median_quarters']:.0f} quarters (P10-P90: {r['p10_quarters']:.0f}-{r['p90_quarters']:.0f}).")
        return AgentResult(ans, [{"tool": "instamart_breakeven", "input": {}}], "offline")
    if any(w in ql for w in ["unit econom", "per store", "aov", "orders per"]):
        r = tools.unit_economics()
        ans = (f"Illustrative store: contribution Rs {r['contribution_per_order_inr']}/order, breakeven ~{r['breakeven_orders_per_day']:.0f} orders/day; "
               f"at {r['orders_per_store_day']:.0f} orders/day store EBITDA margin is {r['store_ebitda_margin_pct']}% (assumption-based).")
        return AgentResult(ans, [{"tool": "unit_economics", "input": {}}], "offline")
    if any(w in ql for w in ["regress", "throughput", "why profitable", "drove"]):
        r = tools.throughput_regression()
        ans = (f"Each +Rs 1 lakh NOV/store/day goes with +{r['slope_pp_per_lakh']} pp EBITDA margin (R² {r['r_squared']}, p {r['p_value_slope']}, n={r['n_quarters']}); "
               f"breakeven ~Rs {r['breakeven_lakh_per_store_day']} lakh. {r['caveat']}")
        return AgentResult(ans, [{"tool": "throughput_regression", "input": {}}], "offline")
    k = tools.kpis()
    ans = (f"Market GMV ${k['market_gmv_fy26_usd_bn']}B in FY26 ({k['market_cagr_fy22_fy26_pct']}% CAGR since FY22). "
           f"Blinkit holds {k['blinkit_order_share_fy26_pct']}% of top-3 orders (HHI {k['hhi_fy26']}); {k['blinkit_latest_quarter']} NOV Rs {k['blinkit_nov_cr']:,.0f} cr, "
           f"EBITDA Rs {k['blinkit_ebitda_cr']:.0f} cr. Instamart EBITDA Rs {k['instamart_ebitda_cr']:.0f} cr. (Set ANTHROPIC_API_KEY for full answers.)")
    return AgentResult(ans, [{"tool": "kpis", "input": {}}], "offline")


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "Who is winning India's quick-commerce war?"
    r = ask(q, verbose=True)
    print(f"[{r.mode}] {r.answer}")
