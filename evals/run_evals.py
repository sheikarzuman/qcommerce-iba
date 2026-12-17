"""Tiny LLMOps eval harness: checks tool selection + grounded numbers.
Run: ANTHROPIC_API_KEY=... python evals/run_evals.py"""
import json, re, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qcom.agent import ask

rows, passed = [], 0
for line in Path(__file__).with_name("questions.jsonl").read_text().splitlines():
    case = json.loads(line); t0 = time.time()
    r = ask(case["q"])
    used = {c["tool"] for c in r.tool_calls}
    tool_ok = bool(used & set(case["expect_tool"].split("|")))
    text_ok = all(re.search(p, r.answer, re.I) for p in case["expect_text"])
    ok = tool_ok and text_ok; passed += ok
    rows.append({"q": case["q"], "mode": r.mode, "tools": sorted(used), "tool_ok": tool_ok, "text_ok": text_ok, "secs": round(time.time() - t0, 1)})
    print(("PASS" if ok else "FAIL"), rows[-1])
print(f"\n{passed}/{len(rows)} passed")
