import time

import pandas as pd
import pytest

from src.models.predict import CreditScoringModel


@pytest.fixture(scope="module")
def model():
    return CreditScoringModel()


def test_model_loads_and_predicts(model, client_payload):
    p = model.predict_proba(pd.DataFrame([client_payload]))[0]
    assert 0 <= p <= 1 and model.decide(p) in {"approve", "reject"}
    assert model.card["test_metrics"]["roc_auc"] >= 0.75          # бизнес-требование


def test_more_delinquencies_increase_risk(model, client_payload):
    good = dict(client_payload, times_90_days_late=0, times_30_59_days_late=0, revolving_utilization=0.05)
    bad = dict(client_payload, times_90_days_late=3, times_30_59_days_late=4, revolving_utilization=0.98)
    p_good, p_bad = model.predict_proba(pd.DataFrame([good, bad]))
    assert p_bad > p_good


def test_explain_returns_top_factors(model, client_payload):
    f = model.explain(pd.DataFrame([client_payload]), top=3)[0]
    assert len(f) == 3 and {"feature", "impact", "direction"} <= set(f[0])


def test_inference_latency(model, client_payload):
    df = pd.DataFrame([client_payload]); model.predict_proba(df)
    t0 = time.perf_counter()
    for _ in range(20):
        model.predict_proba(df)
    assert (time.perf_counter() - t0) / 20 * 1000 < 200        # требование < 200 мс


def test_model_does_not_use_age(model, client_payload):
    """Справедливость: финальная модель не использует защищённый признак — возраст не меняет прогноз."""
    young = dict(client_payload, age=22)
    old = dict(client_payload, age=70)
    p_young, p_old = model.predict_proba(pd.DataFrame([young, old]))
    assert "age" not in model.features and p_young == pytest.approx(p_old)
