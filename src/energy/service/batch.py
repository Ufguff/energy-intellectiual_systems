"""Пакетный инференс через joblib с откатом на последовательный расчёт."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed


def _predict_chunk(model, frame: pd.DataFrame) -> np.ndarray:
    return np.asarray(model.predict(frame), dtype=float)


def predict_batch(model, frame: pd.DataFrame, workers: int) -> tuple[np.ndarray, int]:
    workers = max(1, min(workers, len(frame), os.cpu_count() or 1))
    if workers == 1:
        return _predict_chunk(model, frame), 1
    chunks = [
        part for part in np.array_split(np.arange(len(frame)), workers) if len(part)
    ]
    try:
        parts = Parallel(n_jobs=workers, prefer="threads")(
            delayed(_predict_chunk)(model, frame.iloc[index]) for index in chunks
        )
        return np.vstack(parts), workers
    except Exception:  # noqa: BLE001 — упавший исполнитель не должен ронять сервис
        return _predict_chunk(model, frame), 1
