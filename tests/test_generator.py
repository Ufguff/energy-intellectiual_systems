"""Проверки генератора синтетических данных ЛР5."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from energy.data import FEATURES, TARGETS, load_data
from energy.generator.config import DriftConfig, GeneratorConfig
from energy.generator.generate import fit_source, frame_hash, generate
from energy.generator.metrics import ks, psi
from energy.utils import ROOT

DATA = ROOT / "data" / "ENB2012_data.xlsx"
REAL = load_data(DATA)
COLUMNS = list(FEATURES) + list(TARGETS)


def make(**kwargs) -> GeneratorConfig:
    params = {"data_path": DATA, "n_samples": 500, "seed": 7}
    params.update(kwargs)
    return GeneratorConfig(**params)


@pytest.mark.parametrize("mode", ["similar", "random"])
def test_schema_and_ranges(mode):
    frame = generate(make(mode=mode), REAL)
    assert list(frame.columns) == COLUMNS
    assert len(frame) == 500
    for column in COLUMNS:
        assert frame[column].between(REAL[column].min(), REAL[column].max()).all()


def test_reproducible_by_seed():
    first = generate(make(), REAL)
    second = generate(make(), REAL)
    assert first.equals(second)
    assert frame_hash(first) == frame_hash(second)


def test_different_seed_changes_sample():
    first = generate(make(seed=1), REAL)
    second = generate(make(seed=2), REAL)
    assert frame_hash(first) != frame_hash(second)


def test_similar_is_closer_than_random():
    similar = generate(make(n_samples=2000), REAL)
    random = generate(make(n_samples=2000, mode="random"), REAL)
    similar_psi = np.mean([psi(REAL[column], similar[column]) for column in FEATURES])
    random_psi = np.mean([psi(REAL[column], random[column]) for column in FEATURES])
    assert similar_psi < random_psi


def test_similar_meets_psi_ks_threshold():
    frame = generate(make(n_samples=2000), REAL)
    passed = [
        psi(REAL[column], frame[column]) <= 0.1
        or ks(REAL[column], frame[column]) <= 0.1
        for column in FEATURES
    ]
    assert np.mean(passed) >= 0.8


def test_random_meets_psi_threshold():
    frame = generate(make(n_samples=2000, mode="random"), REAL)
    passed = [psi(REAL[column], frame[column]) >= 0.2 for column in FEATURES]
    assert np.mean(passed) >= 0.5


def test_mean_shift_knob():
    base = generate(make(n_samples=2000), REAL)
    drifted = generate(make(n_samples=2000, drift=DriftConfig(mean_shift=1.0)), REAL)
    std = REAL["compactness"].std(ddof=0)
    delta = drifted["compactness"].mean() - base["compactness"].mean()
    assert np.isclose(delta, std, rtol=0.05)


def test_spread_scale_knob():
    base = generate(make(n_samples=2000), REAL)
    drifted = generate(make(n_samples=2000, drift=DriftConfig(spread_scale=2.0)), REAL)
    ratio = drifted["compactness"].std(ddof=0) / base["compactness"].std(ddof=0)
    assert np.isclose(ratio, 2.0, rtol=0.05)


def test_category_shift_knob():
    stats = fit_source(REAL[COLUMNS], COLUMNS)
    mode_value = stats["orientation"]["mode"]
    base = generate(make(n_samples=2000), REAL)
    drifted = generate(
        make(n_samples=2000, drift=DriftConfig(category_shift=0.5)), REAL
    )
    base_share = (base["orientation"] == mode_value).mean()
    drifted_share = (drifted["orientation"] == mode_value).mean()
    assert drifted_share > base_share


def test_label_flip_knob():
    base = generate(make(n_samples=2000), REAL)
    drifted = generate(make(n_samples=2000, drift=DriftConfig(label_flip=1.0)), REAL)
    assert np.allclose(drifted["heating_load"], -base["heating_load"])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_samples": 0},
        {"mode": "unknown"},
        {"noise": -1.0},
        {"columns": list(FEATURES)},
        {"data_path": ROOT / "data" / "missing.xlsx"},
        {"drift": {"category_shift": 1.5}},
        {"drift": {"label_flip": -0.1}},
        {"drift": {"spread_scale": 0.0}},
    ],
)
def test_invalid_config_rejected(kwargs):
    with pytest.raises(ValidationError):
        make(**kwargs)


def test_psi_and_ks_sanity():
    values = REAL["heating_load"].to_numpy(dtype=float)
    assert psi(values, values) == 0.0
    assert ks(values, values) == 0.0
    assert psi(values, values + 10.0) > 0.2
    assert ks(values, values + 10.0) > 0.4
