"""Генератор синтетических данных: режимы «похожие» и «случайные» плюс дрейф."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from energy.data import FEATURES, TARGETS, load_data
from energy.generator.config import DriftConfig, GeneratorConfig

CATEGORICAL = ("orientation", "glazing_dist")
CONTINUOUS = tuple(
    column for column in list(FEATURES) + list(TARGETS) if column not in CATEGORICAL
)


def fit_source(real: pd.DataFrame, columns: list[str]) -> dict:
    """Статистики реального датасета по каждому столбцу."""
    stats = {}
    for column in columns:
        values = real[column].to_numpy(dtype=np.float64)
        unique, counts = np.unique(values, return_counts=True)
        stats[column] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=0)),
            "min": float(values.min()),
            "max": float(values.max()),
            "unique": unique,
            "mode": float(unique[int(counts.argmax())]),
        }
    return stats


def _snap(values: np.ndarray, unique: np.ndarray) -> np.ndarray:
    distance = np.abs(values[:, None] - unique[None, :])
    return unique[distance.argmin(axis=1)]


def _bootstrap(
    real: pd.DataFrame, stats: dict, cfg: GeneratorConfig, rng: np.random.Generator
) -> pd.DataFrame:
    """Бутстрэп строк реальных данных с малым гауссовым шумом."""
    index = rng.integers(0, len(real), cfg.n_samples)
    block = real[cfg.columns].to_numpy(dtype=np.float64)[index]
    for position, column in enumerate(cfg.columns):
        noise = rng.normal(0.0, cfg.noise * stats[column]["std"], cfg.n_samples)
        if column in CATEGORICAL:
            block[:, position] = _snap(
                block[:, position] + noise, stats[column]["unique"]
            )
        else:
            block[:, position] = np.clip(
                block[:, position] + noise, stats[column]["min"], stats[column]["max"]
            )
    return pd.DataFrame(block, columns=cfg.columns)


def _random(
    stats: dict, cfg: GeneratorConfig, rng: np.random.Generator
) -> pd.DataFrame:
    """Независимый нормальный шум с удвоенным разбросом в наблюдённых пределах."""
    block = np.empty((cfg.n_samples, len(cfg.columns)))
    for position, column in enumerate(cfg.columns):
        item = stats[column]
        if column in CATEGORICAL:
            block[:, position] = rng.choice(item["unique"], cfg.n_samples)
        else:
            block[:, position] = np.clip(
                rng.normal(item["mean"], 2.0 * item["std"], cfg.n_samples),
                item["min"],
                item["max"],
            )
    return pd.DataFrame(block, columns=cfg.columns)


def apply_drift(
    frame: pd.DataFrame, drift: DriftConfig, stats: dict, rng: np.random.Generator
) -> pd.DataFrame:
    """Применяет ручки дрейфа к сгенерированному набору."""
    out = frame.copy()
    if drift.mean_shift:
        for column in CONTINUOUS:
            out[column] += drift.mean_shift * stats[column]["std"]
    if drift.spread_scale != 1.0:
        for column in CONTINUOUS:
            mean = stats[column]["mean"]
            out[column] = mean + (out[column] - mean) * drift.spread_scale
    if drift.category_shift:
        mask = rng.random(len(out)) < drift.category_shift
        for column in CATEGORICAL:
            out.loc[mask, column] = stats[column]["mode"]
    if drift.label_flip:
        mask = rng.random(len(out)) < drift.label_flip
        out.loc[mask, list(TARGETS)] = -out.loc[mask, list(TARGETS)]
    return out


def generate(cfg: GeneratorConfig, real: pd.DataFrame | None = None) -> pd.DataFrame:
    if real is None:
        real = load_data(cfg.data_path)
    real = real[cfg.columns]
    stats = fit_source(real, cfg.columns)
    rng = np.random.default_rng(cfg.seed)
    if cfg.mode == "similar":
        base = _bootstrap(real, stats, cfg, rng)
    else:
        base = _random(stats, cfg, rng)
    return apply_drift(base, cfg.drift, stats, rng)[cfg.columns]


def frame_hash(frame: pd.DataFrame) -> str:
    payload = frame.to_csv(index=False, float_format="%.10f").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
