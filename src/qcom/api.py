"""REST API.  uvicorn qcom.api:app --reload  (run from src/, or pip install -e .)"""
from fastapi import FastAPI
from pydantic import BaseModel

from . import tools
from .agent import ask

app = FastAPI(title="Quick-Commerce Analyst API", version="1.0")


class Question(BaseModel):
    question: str


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/kpis")
def get_kpis():
    return tools.kpis()


@app.get("/forecast")
def get_forecast(scenario: str = "both"):
    return tools.blinkit_forecast(scenario)


@app.get("/unit-economics")
def get_unit_econ(orders_per_store_day: float = 1400, aov_inr: float = 525):
    return tools.unit_economics(orders_per_store_day=orders_per_store_day, aov_inr=aov_inr)


@app.post("/ask")
def post_ask(q: Question):
    r = ask(q.question)
    return {"answer": r.answer, "mode": r.mode, "tool_calls": r.tool_calls}
