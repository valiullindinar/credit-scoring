"""REST API кредитного скоринга (FastAPI).

Запуск локально:  uvicorn api.main:app --reload
Документация:     http://localhost:8000/docs
Демо-интерфейс:   http://localhost:8000/ui
"""
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Optional

import pandas as pd
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, RedirectResponse
from pydantic import BaseModel, ConfigDict, Field

from src.models.predict import CreditScoringModel

log = logging.getLogger("api")
UI_PAGE = Path(__file__).parent / "static" / "ui.html"
STATE: dict = {}


class Client(BaseModel):
    """Анкета заёмщика — поля исходного датасета. Пустые значения допускаются там, где они бывают в реальных данных."""
    model_config = ConfigDict(json_schema_extra={"example": {
        "revolving_utilization": 0.35, "age": 41, "times_30_59_days_late": 1, "debt_ratio": 0.42,
        "monthly_income": 5200, "open_credit_lines": 7, "times_90_days_late": 0, "real_estate_loans": 1,
        "times_60_89_days_late": 0, "number_of_dependents": 2}})

    revolving_utilization: float = Field(..., ge=0, description="Доля использования кредитных лимитов (0–1, может быть > 1)")
    age: int = Field(..., ge=18, le=110, description="Возраст, лет")
    times_30_59_days_late: int = Field(0, ge=0, le=98, description="Просрочки 30–59 дней за 2 года")
    debt_ratio: float = Field(..., ge=0, description="Ежемесячные долговые выплаты / месячный доход")
    monthly_income: Optional[float] = Field(None, ge=0, description="Месячный доход (может быть не указан)")
    open_credit_lines: int = Field(..., ge=0, le=100, description="Открытые кредиты и кредитные линии")
    times_90_days_late: int = Field(0, ge=0, le=98, description="Просрочки 90+ дней")
    real_estate_loans: int = Field(0, ge=0, le=60, description="Ипотечные кредиты")
    times_60_89_days_late: int = Field(0, ge=0, le=98, description="Просрочки 60–89 дней")
    number_of_dependents: Optional[int] = Field(None, ge=0, le=30, description="Число иждивенцев")


class Factor(BaseModel):
    feature: str
    description: str
    value: float
    impact: float
    direction: str


class ScoringResult(BaseModel):
    probability_of_default: float = Field(..., description="Вероятность серьёзной просрочки в течение 2 лет")
    decision: str = Field(..., description="approve / reject")
    threshold: float
    top_factors: list[Factor] = Field(default_factory=list, description="Главные причины решения (SHAP)")
    model_version: str
    latency_ms: float


class BatchRequest(BaseModel):
    clients: list[Client] = Field(..., min_length=1, max_length=1000)


@asynccontextmanager
async def lifespan(app: FastAPI):
    model = CreditScoringModel(os.getenv("MODELS_DIR", "models"))
    # прогрев: первый вызов SHAP строит explainer (~0.5 с) — делаем это при старте, а не на запросе клиента
    warmup = pd.DataFrame([Client.model_config["json_schema_extra"]["example"]])
    model.explain(warmup)
    STATE["model"] = model
    log.info("Модель %s загружена и прогрета", model.version)
    yield
    STATE.clear()


app = FastAPI(title="Credit Scoring API", version="1.0.0", lifespan=lifespan,
              description="Оценка вероятности дефолта заёмщика (Give Me Some Credit, LightGBM) с объяснением решения.")


def _model() -> CreditScoringModel:
    if "model" not in STATE:
        raise HTTPException(status_code=503, detail="Модель не загружена")
    return STATE["model"]


def _log_prediction(model, client: dict, p: float, decision: str, latency: float) -> None:
    """Журнал предсказаний в PostgreSQL (для мониторинга). Ошибки БД не ломают ответ API."""
    url = os.getenv("DATABASE_URL")
    if not url or os.getenv("LOG_PREDICTIONS", "1") != "1":
        return
    try:
        from sqlalchemy import text
        from src.utils.db import connect
        with connect(url) as conn:
            conn.execute(text("INSERT INTO ml.predictions(model_version, request, probability, decision, latency_ms) "
                              "VALUES (:v, CAST(:r AS JSONB), :p, :d, :l)"),
                         {"v": model.version, "r": json.dumps(client), "p": p, "d": decision, "l": latency})
    except Exception as e:  # pragma: no cover
        log.warning("Не удалось записать предсказание: %s", e)


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/ui")


@app.get("/ui", response_class=HTMLResponse, include_in_schema=False)
def ui():
    """Демо-интерфейс: анкета заёмщика → вероятность дефолта, решение и причины (вызывает POST /predict)."""
    return HTMLResponse(UI_PAGE.read_text(encoding="utf-8"))


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in STATE}


@app.get("/model/info")
def model_info():
    m = _model()
    return {"version": m.version, "threshold": m.threshold, "features": m.card["features"],
            "test_metrics": m.card["test_metrics"], "trained_at": m.card["trained_at"]}


@app.post("/predict", response_model=ScoringResult)
def predict(client: Client, explain: bool = True):
    m = _model()
    t0 = time.perf_counter()
    df = pd.DataFrame([client.model_dump()])
    p = float(m.predict_proba(df)[0])
    decision = m.decide(p)
    factors = m.explain(df)[0] if explain else []
    latency = (time.perf_counter() - t0) * 1000
    _log_prediction(m, client.model_dump(), p, decision, latency)
    return ScoringResult(probability_of_default=round(p, 6), decision=decision, threshold=m.threshold,
                         top_factors=factors, model_version=m.version, latency_ms=round(latency, 2))


@app.post("/predict/batch")
def predict_batch(req: BatchRequest):
    m = _model()
    t0 = time.perf_counter()
    df = pd.DataFrame([c.model_dump() for c in req.clients])
    p = m.predict_proba(df)
    return {"model_version": m.version, "threshold": m.threshold,
            "results": [{"probability_of_default": round(float(x), 6), "decision": m.decide(float(x))} for x in p],
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2)}
