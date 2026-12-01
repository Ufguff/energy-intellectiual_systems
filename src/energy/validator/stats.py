"""Статистики обучающего распределения и правило отказа валидатора."""

from __future__ import annotations

from pathlib import Path

import numpy as np

RAW_KEYS = (
    "mean",
    "std",
    "x_min",
    "x_max",
    "target_mean",
    "target_std",
    "resid_scale",
)
DERIVED_KEYS = (
    "inv_corr",
    "inv_target_corr",
    "q_x",
    "q_y",
    "q_r",
)
PARAM_KEYS = RAW_KEYS + DERIVED_KEYS


class StatsAccumulator:
    """Накапливает статистики по чанкам, не храня исходные строки."""

    def __init__(self, shrinkage: float):
        self.shrinkage = float(shrinkage)
        self.n_ = 0
        self._ready = False

    def _init_arrays(self, n_features: int, n_targets: int) -> None:
        self.x_sum_ = np.zeros(n_features)
        self.x_outer_ = np.zeros((n_features, n_features))
        self.x_min_ = np.full(n_features, np.inf)
        self.x_max_ = np.full(n_features, -np.inf)
        self.y_sum_ = np.zeros(n_targets)
        self.y_outer_ = np.zeros((n_targets, n_targets))
        self.resid_sum_ = np.zeros(n_targets)
        self.resid_sumsq_ = np.zeros(n_targets)
        self._ready = True

    def partial_fit(self, X, y, pred) -> StatsAccumulator:
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        pred = np.asarray(pred, dtype=np.float64)
        if not self._ready:
            self._init_arrays(X.shape[1], y.shape[1])
        self.x_sum_ += X.sum(axis=0)
        self.x_outer_ += X.T @ X
        self.x_min_ = np.minimum(self.x_min_, X.min(axis=0))
        self.x_max_ = np.maximum(self.x_max_, X.max(axis=0))
        self.y_sum_ += y.sum(axis=0)
        self.y_outer_ += y.T @ y
        resid = y - pred
        self.resid_sum_ += resid.sum(axis=0)
        self.resid_sumsq_ += (resid**2).sum(axis=0)
        self.n_ += len(X)
        return self

    def finalize(self) -> dict:
        n = self.n_
        mean = self.x_sum_ / n
        cov = self.x_outer_ / n - np.outer(mean, mean)
        std = np.sqrt(np.maximum(np.diag(cov), 1e-12))
        corr = _standardize_cov(cov, std, self.shrinkage)

        target_mean = self.y_sum_ / n
        target_cov = self.y_outer_ / n - np.outer(target_mean, target_mean)
        target_std = np.sqrt(np.maximum(np.diag(target_cov), 1e-12))
        target_corr = _standardize_cov(target_cov, target_std, self.shrinkage)

        resid_mean = self.resid_sum_ / n
        resid_var = self.resid_sumsq_ / n - resid_mean**2
        return {
            "n": int(n),
            "mean": mean,
            "std": std,
            "inv_corr": np.linalg.inv(corr),
            "x_min": self.x_min_,
            "x_max": self.x_max_,
            "target_mean": target_mean,
            "target_std": target_std,
            "inv_target_corr": np.linalg.inv(target_corr),
            "resid_scale": np.sqrt(np.maximum(resid_var, 1e-12)),
        }


def _standardize_cov(cov: np.ndarray, std: np.ndarray, shrinkage: float) -> np.ndarray:
    """Корреляционная матрица с регуляризацией: (1-λ)·corr + λ·I."""
    corr = cov / np.outer(std, std)
    return (1.0 - shrinkage) * corr + shrinkage * np.eye(len(cov))


def _mahalanobis(values: np.ndarray, mean, std, inv_corr) -> np.ndarray:
    z = (np.asarray(values, dtype=np.float64) - mean) / std
    return np.sqrt(np.einsum("ij,jk,ik->i", z, inv_corr, z))


def feature_distance(X, params: dict) -> np.ndarray:
    return _mahalanobis(X, params["mean"], params["std"], params["inv_corr"])


def target_distance(pred, params: dict) -> np.ndarray:
    return _mahalanobis(
        pred, params["target_mean"], params["target_std"], params["inv_target_corr"]
    )


def residual_score(y, pred, params: dict) -> np.ndarray:
    resid = np.abs(np.asarray(y, dtype=np.float64) - np.asarray(pred))
    return np.max(resid / params["resid_scale"], axis=1)


def calibrate(
    params: dict,
    X_train,
    y_train,
    pred_train,
    groups,
    X_val,
    y_val,
    pred_val,
    false_reject_target: float,
    shrinkage: float,
) -> dict:
    """Пороги компонент: максимум на исключённых по группам данных и на val.

    Исключение по группам (формам здания) даёт распределение расстояний
    для невиданных комбинаций признаков, поэтому свои отложенные формы
    не отбраковываются, а чужие входы выходят за порог.
    """
    alpha = false_reject_target
    held = _holdout_max(X_train, y_train, pred_train, groups, shrinkage)
    params["q_x"] = max(held["q_x"], _quantile(feature_distance(X_val, params), alpha))
    params["q_y"] = max(
        held["q_y"], _quantile(target_distance(pred_val, params), alpha)
    )
    params["q_r"] = max(
        held["q_r"], _quantile(residual_score(y_val, pred_val, params), alpha)
    )
    return params


def _holdout_max(X, y, pred, groups, shrinkage: float) -> dict:
    maxima = {"q_x": 0.0, "q_y": 0.0, "q_r": 0.0}
    for group in np.unique(groups):
        mask = groups == group
        fold = (
            StatsAccumulator(shrinkage)
            .partial_fit(X[~mask], y[~mask], pred[~mask])
            .finalize()
        )
        maxima["q_x"] = max(maxima["q_x"], float(feature_distance(X[mask], fold).max()))
        maxima["q_y"] = max(
            maxima["q_y"], float(target_distance(pred[mask], fold).max())
        )
        maxima["q_r"] = max(
            maxima["q_r"], float(residual_score(y[mask], pred[mask], fold).max())
        )
    return maxima


def _quantile(values: np.ndarray, alpha: float) -> float:
    q = float(np.quantile(values, 1.0 - alpha))
    return max(q, 1e-12)


def score(X, y, pred, params: dict) -> np.ndarray:
    """Непрерывный балл: максимум нормированных компонент; отказ при > 1."""
    parts = [
        feature_distance(X, params) / params["q_x"],
        target_distance(pred, params) / params["q_y"],
    ]
    if y is not None:
        parts.append(residual_score(y, pred, params) / params["q_r"])
    return np.max(np.stack(parts), axis=0)


def reject(X, y, pred, params: dict) -> np.ndarray:
    return score(X, y, pred, params) > 1.0


def compare_params(a: dict, b: dict) -> dict:
    """Сырые статистики чувствительны к порядку сумм, обратные матрицы — сильнее."""
    raw = {
        key: float(np.max(np.abs(np.asarray(a[key]) - np.asarray(b[key]))))
        for key in RAW_KEYS
    }
    derived = {
        key: float(np.max(np.abs(np.asarray(a[key]) - np.asarray(b[key]))))
        for key in DERIVED_KEYS
    }
    return {
        "raw_max_abs_diff": max(raw.values()),
        "derived_max_abs_diff": max(derived.values()),
        "raw": raw,
        "derived": derived,
    }


def save_params(path: Path, params: dict, feature_names, target_names) -> None:
    np.savez(
        path,
        feature_names=np.asarray(feature_names),
        target_names=np.asarray(target_names),
        **{key: np.asarray(params[key]) for key in PARAM_KEYS},
    )


def load_params(path: Path) -> dict:
    with np.load(path) as data:
        return {key: data[key] for key in data.files}
