import pytest
from fastapi.testclient import TestClient

from app.api.routes.prediction import service_dependency
from app.main import app
from app.services.prediction_service import PredictionService


@pytest.fixture()
def client(bundle):
    app.dependency_overrides[service_dependency] = lambda: PredictionService(bundle)
    yield TestClient(app, raise_server_exceptions=False)
    app.dependency_overrides.clear()


def test_health_and_governorates(client):
    assert client.get("/api/v1/health").json()["status"] == "ok"
    assert "Aleppo" in client.get("/api/v1/governorates").json()


def test_potential_ok(client):
    r = client.post("/api/v1/predict/potential", json={"lat": 34.8, "lon": 36.7})
    assert r.status_code == 200 and len(r.json()["monthly_mean_daily_kwh_per_kwp"]) == 12


def test_location_combined(client):
    r = client.post("/api/v1/predict/location", json={"lat": 34.8, "lon": 36.7, "date": "2024-07-15"})
    body = r.json()
    assert r.status_code == 200 and body["daily_range"]["date"] == "2024-07-15" and body["next_day_forecast"]


def test_daily_range_and_next_day(client):
    assert client.post("/api/v1/predict/daily-range", json={"lat": 34, "lon": 36, "date": "2024-01-02"}).status_code == 200
    assert client.post("/api/v1/predict/next-day", json={"governorate": "aleppo"}).json()["governorate"] == "Aleppo"


def test_errors_are_structured(client):
    r = client.post("/api/v1/predict/potential", json={"lat": 123, "lon": 0})
    assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_input"
    r = client.post("/api/v1/predict/next-day", json={"governorate": "Atlantis"})
    assert r.status_code == 404 and r.json()["error"]["code"] == "not_found"
    assert client.post("/api/v1/predict/daily-range", json={"lat": 0, "lon": 0, "date": "bad"}).status_code == 422


def test_greenhouse(client):
    r = client.get("/api/v1/greenhouse/climate", params={"governorate": "Aleppo", "month": 7})
    assert r.status_code == 200 and len(r.json()["rows"]) == 1
    assert client.get("/api/v1/greenhouse/climate", params={"month": 13}).status_code == 422


def test_missing_artifact_returns_503(tmp_path, monkeypatch):
    from app.models import model_loader
    model_loader.get_bundle.cache_clear()
    monkeypatch.setattr("app.services.prediction_service.get_bundle",
                        lambda: model_loader.load_artifacts(tmp_path / "none.joblib"))
    c = TestClient(app, raise_server_exceptions=False)
    r = c.get("/api/v1/health")
    assert r.status_code == 503 and r.json()["error"]["code"] == "model_unavailable"
    assert "Traceback" not in r.text
