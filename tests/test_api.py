"""Run with:  pytest -q   (needs: pip install -r requirements-dev.txt)"""
from fastapi.testclient import TestClient

from app.main import app

SAMPLE = {
    "age": 28, "budget_usd": 1800, "duration_days": 7, "num_activities": 5,
    "season": "summer", "traveler_type": "couple", "interest": "beach", "climate_pref": "warm",
}


def test_health():
    with TestClient(app) as client:
        r = client.get("/health")
        assert r.status_code == 200
        assert len(r.json()["models_loaded"]) == 3


def test_predict_best_model():
    with TestClient(app) as client:
        r = client.post("/predict", json=SAMPLE)
        assert r.status_code == 200
        body = r.json()
        assert body["destination_type"] in body["probabilities"]


def test_predict_each_model():
    with TestClient(app) as client:
        for m in ["logistic_regression", "random_forest", "gradient_boosting"]:
            r = client.post(f"/predict?model={m}", json=SAMPLE)
            assert r.status_code == 200 and r.json()["model"] == m


def test_bad_input_rejected():
    with TestClient(app) as client:
        r = client.post("/predict", json={**SAMPLE, "season": "rainy"})
        assert r.status_code == 422
