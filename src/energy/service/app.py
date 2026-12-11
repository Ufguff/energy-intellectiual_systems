"""FastAPI-сервис модели ЛР6: предсказания и переключение версий."""

from __future__ import annotations

import time
from collections import Counter, deque
from pathlib import Path
from threading import Lock

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request

from energy.data import FEATURES
from energy.service.batch import predict_batch as run_batch
from energy.service.registry import HashMismatch, Registry, UnknownVersion
from energy.service.schemas import (
    BatchRequest,
    BatchResponse,
    PredictRequest,
    PredictResponse,
    PromoteRequest,
)
from energy.utils import ROOT

DEFAULT_REGISTRY = ROOT / "reports" / "lab6" / "registry.json"


class ServiceMetrics:
    def __init__(self) -> None:
        self._lock = Lock()
        self._started = time.time()
        self._total = 0
        self._errors = 0
        self._latencies: deque[float] = deque(maxlen=2000)
        self._by_version: Counter[str] = Counter()

    def record(self, version: str, latency_ms: float, error: bool, predict: bool):
        with self._lock:
            self._total += 1
            self._latencies.append(latency_ms)
            if error:
                self._errors += 1
            if predict:
                self._by_version[version] += 1

    def snapshot(self) -> dict:
        with self._lock:
            values = sorted(self._latencies)
            percentiles = {}
            for name, q in (("p50", 0.50), ("p95", 0.95), ("p99", 0.99)):
                if values:
                    index = min(len(values) - 1, round(q * (len(values) - 1)))
                    percentiles[name] = round(values[index], 3)
                else:
                    percentiles[name] = 0.0
            return {
                "uptime_s": round(time.time() - self._started, 3),
                "requests_total": self._total,
                "errors_total": self._errors,
                "latency_ms": percentiles,
                "predicts_by_version": dict(self._by_version),
            }


def create_app(registry_path: Path | None = None) -> FastAPI:
    registry = Registry(registry_path or DEFAULT_REGISTRY)
    metrics = ServiceMetrics()
    app = FastAPI(title="Energy Efficiency model service", version="1.0")
    app.state.registry = registry
    app.state.metrics = metrics

    @app.middleware("http")
    async def count_requests(request: Request, call_next):
        started = time.perf_counter()
        version = registry.active_version
        try:
            response = await call_next(request)
        except Exception:
            metrics.record(version, (time.perf_counter() - started) * 1000, True, False)
            raise
        metrics.record(
            version,
            (time.perf_counter() - started) * 1000,
            response.status_code >= 400,
            request.url.path in ("/predict", "/predict/batch"),
        )
        return response

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "active_version": registry.active_version}

    @app.post("/predict", response_model=PredictResponse)
    def predict(payload: PredictRequest) -> PredictResponse:
        try:
            version, digest, model = registry.active()
        except HashMismatch as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        frame = pd.DataFrame([payload.model_dump()])[FEATURES]
        prediction = np.asarray(model.predict(frame), dtype=float)[0]
        return PredictResponse(
            heating_load=float(prediction[0]),
            cooling_load=float(prediction[1]),
            model_version=version,
            model_sha256=digest,
        )

    @app.post("/predict/batch", response_model=BatchResponse)
    def predict_many(payload: BatchRequest) -> BatchResponse:
        try:
            version, digest, model = registry.active()
        except HashMismatch as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        frame = pd.DataFrame([row.model_dump() for row in payload.rows])[FEATURES]
        predictions, used = run_batch(model, frame, payload.workers)
        return BatchResponse(
            heating_load=predictions[:, 0].tolist(),
            cooling_load=predictions[:, 1].tolist(),
            model_version=version,
            model_sha256=digest,
            rows=len(frame),
            workers=used,
        )

    @app.get("/metrics")
    def service_metrics() -> dict:
        return metrics.snapshot()

    @app.get("/models")
    def models() -> dict:
        return registry.snapshot()

    @app.post("/promote")
    def promote(payload: PromoteRequest) -> dict:
        try:
            return registry.promote(payload.version, payload.reason)
        except UnknownVersion as exc:
            raise HTTPException(
                status_code=404, detail=f"неизвестная версия: {payload.version}"
            ) from exc
        except HashMismatch as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/rollback")
    def rollback() -> dict:
        try:
            return registry.rollback()
        except UnknownVersion as exc:
            raise HTTPException(
                status_code=409, detail="нет предыдущей активной версии"
            ) from exc
        except HashMismatch as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    return app


app = create_app() if DEFAULT_REGISTRY.exists() else None
