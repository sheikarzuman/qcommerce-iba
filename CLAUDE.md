# CLAUDE.md: qcommerce-iba

IBA portfolio project: India quick-commerce market analytics + Claude tool-use agent.

## Layout
- `data/*.csv`: source of truth. Every row MUST have `value_type` (reported | derived | estimate | guidance | forecast | model_forecast) and `source`. Never add a number without both.
- `src/qcom/`: `data` (loaders), `metrics` (descriptive), `models` (regression, forecast, unit economics, Monte Carlo), `tools` (LLM tool registry + JSON schemas), `agent` (Claude loop + offline fallback), `api` (FastAPI).
- `app/streamlit_app.py`: dashboard. `notebooks/build_notebook.py` generates `analysis.ipynb`; edit the builder, not the .ipynb.
- `index.html`: GitHub Pages dashboard (stlite). It lists the app's source and data files by path; update that list when adding a module or dataset. Never put an API key in it.

## Commands
- Install: `pip install -e ".[dev]"`
- Test: `pytest` (must stay green)
- Dashboard: `streamlit run app/streamlit_app.py`
- Rebuild notebook: `python notebooks/build_notebook.py && jupyter nbconvert --to notebook --execute --inplace notebooks/analysis.ipynb`
- Agent: `python -m qcom.agent "question"` (needs ANTHROPIC_API_KEY; model via ANTHROPIC_MODEL)
- Evals: `python evals/run_evals.py`

## Conventions
- Currency is Rs crore; fiscal year Apr–Mar (Q2FY27 = Jul–Sep 2026).
- When adding a new quarter: append rows to `quarterly_financials.csv`, rerun tests, rebuild notebook, update README findings.
- New agent capability = new function in `tools.py` + entry in `REGISTRY` and `SCHEMAS` + a test + an eval case.
- Keep unit-economics inputs labelled as assumptions; don't present model forecasts as company guidance.
