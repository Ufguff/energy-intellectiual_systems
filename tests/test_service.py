"""Контрактные проверки FastAPI-сервиса ЛР6."""

from __future__ import annotations

import json
import os

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import Ridge

from energy.data import FEATURES, TARGETS
from energy.service.app import create_app
from energy.utils import sha256

VALID = {
    "compactness": 0.76,
    "surface_area": 661.5,
    "wall_area": 294.0,
    "roof_area": 147.0,
    "height": 7.0,
    "orientation": 3,
    "glazing_area": 0.1,
    "glazing_dist": 2,
}
METRICS = {"mae": {"heating_load": 1.0, "cooling_load": 1.0}}


def make_model(value: float) -> Ridge:
    x = pd.DataFrame(np.zeros((2, len(FEATURES))), columns=FEATURES)
    y = np.full((2, len(TARGETS)), float(value))
    return Ridge().fit(x, y)


def make_client(tmp_path, wrong_v2_hash: bool = False):
    entries = []
    for version, status, value in (("v1", "рабочая", 10.0), ("v2", "пробная", 20.0)):
        path = tmp_path / f"{version}.joblib"
        joblib.dump(make_model(value), path)
        digest = sha256(path)
        if version == "v2" and wrong_v2_hash:
            digest = "0" * 64
        entries.append(
            {
                "version": version,
                "path": str(path),
                "sha256": digest,
                "alpha": 1.0,
                "metrics": METRICS,
                "status": status,
                "created_at": "2026-12-11T10:00:00+03:00",
                "status_history": [
                    {
                        "status": status,
                        "at": "2026-12-11T10:00:00+03:00",
                        "reason": "тест",
                    }
                ],
            }
        )
    registry_path = tmp_path / "registry.json"
    registry_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "active": "v1",
                "previous": None,
                "versions": entries,
                "history": [],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return TestClient(create_app(registry_path)), registry_path


@pytest.fixture
def service(tmp_path):
    return make_client(tmp_path)


def test_health(service):
    client, _ = service
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "active_version": "v1"}


def test_models_lists_versions(service):
    client, _ = service
    body = client.get("/models").json()
    assert body["active"] == "v1"
    assert [item["version"] for item in body["versions"]] == ["v1", "v2"]
    assert body["versions"][0]["sha256"]


def test_predict_valid(service):
    client, _ = service
    response = client.post("/predict", json=VALID)
    assert response.status_code == 200
    body = response.json()
    assert body["model_version"] == "v1"
    assert set(body) == {
        "heating_load",
        "cooling_load",
        "model_version",
        "model_sha256",
    }
    assert body["heating_load"] == pytest.approx(10.0)


@pytest.mark.parametrize(
    "payload",
    [
        {key: value for key, value in VALID.items() if key != "height"},
        dict(VALID, compactness="рыхлый"),
        dict(VALID, compactness=5.0),
        dict(VALID, orientation=9),
        dict(VALID, glazing_dist=7),
        dict(VALID, window=1),
    ],
    ids=[
        "missing",
        "wrong-type",
        "out-of-range",
        "bad-orientation",
        "bad-dist",
        "extra",
    ],
)
def test_invalid_payload_returns_422(service, payload):
    client, _ = service
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
    assert response.json()["detail"]


def test_unknown_version_returns_404(service):
    client, _ = service
    response = client.post("/promote", json={"version": "v99"})
    assert response.status_code == 404


def test_rollback_without_previous_returns_409(service):
    client, _ = service
    assert client.post("/rollback").status_code == 409


def test_promote_and_rollback(service):
    client, registry_path = service
    promoted = client.post("/promote", json={"version": "v2", "reason": "проверка"})
    assert promoted.status_code == 200
    assert promoted.json()["active"] == "v2"
    assert promoted.json()["previous"] == "v1"
    assert client.get("/health").json()["active_version"] == "v2"
    assert client.post("/predict", json=VALID).json()["model_version"] == "v2"

    rolled = client.post("/rollback")
    assert rolled.status_code == 200
    assert rolled.json()["active"] == "v1"
    assert client.get("/health").json()["active_version"] == "v1"

    data = json.loads(registry_path.read_text(encoding="utf-8"))
    assert [item["action"] for item in data["history"]] == ["promote", "rollback"]
    assert data["versions"][1]["status_history"][-1]["status"] == "снята"
    assert not registry_path.with_suffix(".json.tmp").exists()


def test_promote_rejects_wrong_hash(tmp_path):
    client, _ = make_client(tmp_path, wrong_v2_hash=True)
    response = client.post("/promote", json={"version": "v2"})
    assert response.status_code == 409
    assert client.get("/health").json()["active_version"] == "v1"


def test_metrics_counts_requests(service):
    client, _ = service
    for _ in range(3):
        client.post("/predict", json=VALID)
    body = client.get("/metrics").json()
    assert body["requests_total"] == 3
    assert body["predicts_by_version"]["v1"] == 3
    assert set(body["latency_ms"]) == {"p50", "p95", "p99"}


def test_hundred_predicts(service):
    client, _ = service
    codes = [client.post("/predict", json=VALID).status_code for _ in range(100)]
    assert codes == [200] * 100


def test_batch_predict(service):
    client, _ = service
    response = client.post(
        "/predict/batch", json={"rows": [VALID, VALID, VALID], "workers": 2}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["rows"] == 3
    assert body["workers"] == 2
    assert body["model_version"] == "v1"
    assert len(body["heating_load"]) == 3
    assert len(body["cooling_load"]) == 3
    assert body["heating_load"] == pytest.approx([10.0, 10.0, 10.0])


@pytest.mark.parametrize(
    "payload",
    [
        {"rows": [], "workers": 1},
        {"rows": [VALID], "workers": os.cpu_count() + 1},
        {"rows": [VALID] * 1025, "workers": 1},
    ],
    ids=["empty", "too-many-workers", "too-many-rows"],
)
def test_batch_invalid_request_returns_422(service, payload):
    client, _ = service
    assert client.post("/predict/batch", json=payload).status_code == 422


def test_batch_falls_back_when_worker_fails():
    from energy.service.batch import predict_batch

    class FlakyModel:
        def __init__(self):
            self.calls = 0

        def predict(self, frame):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("исполнитель упал")
            return np.zeros((len(frame), 2))

    frame = pd.DataFrame([VALID] * 10)
    predictions, workers = predict_batch(FlakyModel(), frame, 2)
    assert predictions.shape == (10, 2)
    assert workers == 1
