import pytest
from fastapi.testclient import TestClient

from api.main import app


@pytest.fixture(scope="module")
def api(monkeypatch_module=None):
    with TestClient(app) as c:
        yield c


def test_health(api):
    assert api.get("/health").json() == {"status": "ok", "model_loaded": True}


def test_model_info(api):
    r = api.get("/model/info").json()
    assert r["version"].startswith("LightGBM") and "age" not in r["features"] and len(r["features"]) == 18


def test_predict(api, client_payload):
    r = api.post("/predict", json=client_payload)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["probability_of_default"] <= 1 and body["decision"] in {"approve", "reject"}
    assert len(body["top_factors"]) == 3 and body["latency_ms"] < 200


def test_predict_without_explanation_and_missing_income(api, client_payload):
    payload = dict(client_payload, monthly_income=None, number_of_dependents=None)
    r = api.post("/predict?explain=false", json=payload)
    assert r.status_code == 200 and r.json()["top_factors"] == []


@pytest.mark.parametrize("field,value", [("age", 10), ("revolving_utilization", -1), ("open_credit_lines", "abc")])
def test_validation_errors(api, client_payload, field, value):
    assert api.post("/predict", json=dict(client_payload, **{field: value})).status_code == 422


def test_missing_required_field(api, client_payload):
    payload = {k: v for k, v in client_payload.items() if k != "age"}
    assert api.post("/predict", json=payload).status_code == 422


def test_batch(api, client_payload):
    r = api.post("/predict/batch", json={"clients": [client_payload, dict(client_payload, times_90_days_late=3)]})
    assert r.status_code == 200 and len(r.json()["results"]) == 2


def test_batch_empty_rejected(api):
    assert api.post("/predict/batch", json={"clients": []}).status_code == 422


def test_ui_page(api):
    r = api.get("/ui")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    assert "Кредитный скоринг" in r.text and "/predict?explain=true" in r.text
    assert api.get("/", follow_redirects=False).headers["location"] == "/ui"
