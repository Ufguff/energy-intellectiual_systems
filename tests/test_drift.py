"""Проверки оконных метрик дрейфа."""

from __future__ import annotations

import numpy as np
import pandas as pd

from energy.data import FEATURES
from energy.generator.config import DriftConfig
from energy.service.drift import DRIFT_START, build_stream, window_scores

PREDICTIONS = ("heating_load_pred", "cooling_load_pred")


def frame(shift: float = 0.0, size: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    data = {column: rng.normal(0.0, 1.0, size) + shift for column in FEATURES}
    data["heating_load_pred"] = rng.normal(20.0, 3.0, size) + shift
    data["cooling_load_pred"] = rng.normal(20.0, 3.0, size) + shift
    return pd.DataFrame(data)


def test_scores_shape_and_methods():
    rows = window_scores(frame(), frame())
    assert len(rows) == 2 * len(FEATURES) + 2
    assert {row["method"] for row in rows} == {"psi", "ks", "csi"}
    assert not any(row["alert"] for row in rows)


def test_shifted_window_alerts():
    reference = frame()
    shifted = frame(shift=3.0)
    rows = window_scores(reference, shifted)
    alerts = [row for row in rows if row["alert"]]
    assert alerts
    assert {row["method"] for row in alerts} == {"psi", "ks", "csi"}


def test_csi_detects_prediction_shift_only():
    reference = frame()
    shifted = frame()
    shifted["heating_load_pred"] += 10.0
    rows = window_scores(reference, shifted)
    csi_alerts = [
        row
        for row in rows
        if row["method"] == "csi" and row["column"] == "heating_load_pred"
    ]
    assert csi_alerts[0]["alert"]


def test_stream_has_clean_first_half_and_drifted_second_half():
    stream = build_stream(DriftConfig(mean_shift=1.0))
    assert len(stream) == 2 * DRIFT_START
    before = stream.iloc[:DRIFT_START]["compactness"].mean()
    after = stream.iloc[DRIFT_START:]["compactness"].mean()
    assert after > before
