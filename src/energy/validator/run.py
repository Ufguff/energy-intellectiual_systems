"""Запуск ЛР4: валидатор входов на полном датасете и на чанках."""

from __future__ import annotations

import argparse
import json
import os
import time
import tracemalloc
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from energy.data import SHAPE_COLS, TARGETS, load_data, split_by_shape
from energy.utils import ROOT, _to_plain, sha256
from energy.validator.config import ValidatorConfig
from energy.validator.stats import (
    StatsAccumulator,
    calibrate,
    compare_params,
    save_params,
    score,
)

REPORTS = ROOT / "reports" / "lab4"
DATA_XLSX = ROOT / "data" / "ENB2012_data.xlsx"
FOREIGN_SHIFT = 3.0
FOREIGN_CATEGORY = 42.0
OUTLIER_FACTOR = 5.0


def predict(model, X, features: list[str]) -> np.ndarray:
    frame = pd.DataFrame(np.asarray(X, dtype=np.float64), columns=features)
    return np.asarray(model.predict(frame), dtype=np.float64)


def fit_full(cfg: ValidatorConfig, X, y, pred) -> tuple[dict, float, int]:
    tracemalloc.start()
    started = time.perf_counter()
    params = StatsAccumulator(cfg.shrinkage).partial_fit(X, y, pred).finalize()
    elapsed = time.perf_counter() - started
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return params, elapsed, peak


def fit_chunks(cfg: ValidatorConfig, X, y, pred) -> tuple[dict, float, int]:
    accumulator = StatsAccumulator(cfg.shrinkage)
    tracemalloc.start()
    started = time.perf_counter()
    for start in range(0, len(X), cfg.chunk_size):
        stop = start + cfg.chunk_size
        accumulator.partial_fit(X[start:stop], y[start:stop], pred[start:stop])
    params = accumulator.finalize()
    elapsed = time.perf_counter() - started
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return params, elapsed, peak


def make_scenarios(
    cfg: ValidatorConfig, X_test: np.ndarray, y_test: np.ndarray, params: dict
) -> dict:
    names = list(cfg.features)
    shifted = X_test + FOREIGN_SHIFT * params["std"]
    categories = X_test.copy()
    categories[:, names.index("orientation")] = FOREIGN_CATEGORY
    categories[:, names.index("glazing_dist")] = FOREIGN_CATEGORY
    outliers = X_test * OUTLIER_FACTOR
    return {
        "mean_shift": (shifted, y_test),
        "foreign_categories": (categories, y_test),
        "outliers": (outliers, y_test),
        "label_flip": (X_test.copy(), -y_test),
    }


def evaluate(
    params: dict,
    model,
    cfg: ValidatorConfig,
    X_own: np.ndarray,
    y_own: np.ndarray,
    scenarios: dict,
    mode: str,
) -> tuple[list[dict], int]:
    own_scores = score(X_own, y_own, predict(model, X_own, cfg.features), params)
    own_reject = own_scores > 1.0
    false_reject = float(own_reject.mean())
    rows = [
        {
            "mode": mode,
            "scenario": "own",
            "n": len(X_own),
            "precision": np.nan,
            "recall": np.nan,
            "false_reject_rate": false_reject,
            "roc_auc": np.nan,
            "threshold": 1.0,
            "run_id": "",
        }
    ]

    pooled_scores = [own_scores]
    pooled_labels = [np.zeros(len(own_scores), dtype=int)]
    for name, (X_foreign, y_foreign) in scenarios.items():
        foreign_scores = score(
            X_foreign,
            y_foreign,
            predict(model, X_foreign, cfg.features),
            params,
        )
        foreign_reject = foreign_scores > 1.0
        true_positive = int(foreign_reject.sum())
        false_positive = int(own_reject.sum())
        false_negative = int((~foreign_reject).sum())
        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive
            else np.nan
        )
        recall = true_positive / (true_positive + false_negative)
        auc = roc_auc_score(
            np.concatenate(pooled_labels + [np.ones(len(foreign_scores), dtype=int)]),
            np.concatenate(pooled_scores + [foreign_scores]),
        )
        rows.append(
            {
                "mode": mode,
                "scenario": name,
                "n": len(X_foreign),
                "precision": precision,
                "recall": recall,
                "false_reject_rate": false_reject,
                "roc_auc": auc,
                "threshold": 1.0,
                "run_id": "",
            }
        )
        pooled_scores.append(foreign_scores)
        pooled_labels.append(np.ones(len(foreign_scores), dtype=int))

    pooled = np.concatenate(pooled_scores)
    labels = np.concatenate(pooled_labels)
    pooled_reject = pooled > 1.0
    true_positive = int((pooled_reject & (labels == 1)).sum())
    false_positive = int((pooled_reject & (labels == 0)).sum())
    false_negative = int((~pooled_reject & (labels == 1)).sum())
    rows.append(
        {
            "mode": mode,
            "scenario": "all_foreign",
            "n": int((labels == 1).sum()),
            "precision": true_positive / (true_positive + false_positive),
            "recall": true_positive / (true_positive + false_negative),
            "false_reject_rate": false_reject,
            "roc_auc": roc_auc_score(labels, pooled),
            "threshold": 1.0,
            "run_id": "",
        }
    )
    return rows, int(own_reject.sum())


def log_run(
    mode: str,
    cfg: ValidatorConfig,
    params: dict,
    rows: list[dict],
    elapsed: float,
    peak: int,
    model_hash: str,
) -> str:
    flat = {}
    for row in rows:
        if row["scenario"] == "own":
            flat["own_false_reject"] = row["false_reject_rate"]
        elif row["scenario"] == "all_foreign":
            flat["all_foreign_precision"] = row["precision"]
            flat["all_foreign_recall"] = row["recall"]
            flat["roc_auc"] = row["roc_auc"]
        else:
            flat[f"recall_{row['scenario']}"] = row["recall"]
    flat["train_time_s"] = elapsed
    flat["peak_mem_bytes"] = peak

    with mlflow.start_run(run_name=f"lab4_{mode}") as run:
        mlflow.log_params(
            {
                "mode": mode,
                "seed": cfg.seed,
                "chunk_size": cfg.chunk_size,
                "method": cfg.method,
                "shrinkage": cfg.shrinkage,
                "false_reject_target": cfg.false_reject_target,
                "q_x": params["q_x"],
                "q_y": params["q_y"],
                "q_r": params["q_r"],
                "model_sha256": model_hash,
            }
        )
        mlflow.log_metrics({key: float(value) for key, value in flat.items()})
        return run.info.run_id


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="ЛР4: валидатор входов, полный датасет vs чанки"
    )
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.config is not None:
        cfg = ValidatorConfig.model_validate_json(
            args.config.read_text(encoding="utf-8")
        )
    else:
        cfg = ValidatorConfig(data_path=DATA_XLSX)

    REPORTS.mkdir(parents=True, exist_ok=True)
    df = load_data(cfg.data_path)
    data = split_by_shape(df, cfg.val_size, cfg.test_size, cfg.seed)
    model = joblib.load(cfg.model_path)
    model_hash = sha256(cfg.model_path)

    X = {
        part: data[f"X_{part}"][cfg.features].to_numpy(dtype=np.float64)
        for part in ("train", "val", "test")
    }
    y = {
        part: data[f"y_{part}"].to_numpy(dtype=np.float64)
        for part in ("train", "val", "test")
    }
    pred = {
        part: predict(model, X[part], cfg.features) for part in ("train", "val", "test")
    }
    shape_ids = df.groupby(SHAPE_COLS, sort=False).ngroup()
    groups = shape_ids.loc[data["X_train"].index].to_numpy()

    params_full, t_full, mem_full = fit_full(cfg, X["train"], y["train"], pred["train"])
    params_chunks, t_chunks, mem_chunks = fit_chunks(
        cfg, X["train"], y["train"], pred["train"]
    )
    calibrate(
        params_full,
        X["train"],
        y["train"],
        pred["train"],
        groups,
        X["val"],
        y["val"],
        pred["val"],
        cfg.false_reject_target,
        cfg.shrinkage,
    )
    calibrate(
        params_chunks,
        X["train"],
        y["train"],
        pred["train"],
        groups,
        X["val"],
        y["val"],
        pred["val"],
        cfg.false_reject_target,
        cfg.shrinkage,
    )
    stats_diff = compare_params(params_full, params_chunks)

    scenarios = make_scenarios(cfg, X["test"], y["test"], params_full)

    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    results = {}
    run_ids = {}
    all_rows = []
    for mode, params, elapsed, peak in (
        ("full", params_full, t_full, mem_full),
        ("chunks", params_chunks, t_chunks, mem_chunks),
    ):
        rows, false_reject_count = evaluate(
            params, model, cfg, X["test"], y["test"], scenarios, mode
        )
        run_id = log_run(mode, cfg, params, rows, elapsed, peak, model_hash)
        for row in rows:
            row["run_id"] = run_id
        run_ids[mode] = run_id
        all_rows += rows
        results[mode] = {
            "time_s": elapsed,
            "peak_mem_bytes": peak,
            "false_reject_count": false_reject_count,
            "thresholds": {
                "q_x": float(params["q_x"]),
                "q_y": float(params["q_y"]),
                "q_r": float(params["q_r"]),
            },
            "metrics": rows,
        }

    metrics_frame = pd.DataFrame(all_rows)
    metrics_frame.to_csv(REPORTS / "validator_metrics.csv", index=False)

    params_path = REPORTS / "validator_params.npz"
    save_params(params_path, params_full, cfg.features, TARGETS)
    params_hash = sha256(params_path)

    summary = {
        "config": cfg.model_dump(mode="json"),
        "model_sha256": model_hash,
        "params_sha256": params_hash,
        "split": data["shapes"],
        "sizes": {part: len(X[part]) for part in ("train", "val", "test")},
        "stats_max_diff": stats_diff,
        "calibration": (
            "порог компоненты = максимум на данных, исключённых по формам здания, "
            f"и квантиль {1 - cfg.false_reject_target:.2f} на val"
        ),
        "thresholds": {
            "false_reject_target": cfg.false_reject_target,
            "full": results["full"]["thresholds"],
            "chunks": results["chunks"]["thresholds"],
        },
        "scenarios": {
            "mean_shift": f"X + {FOREIGN_SHIFT}·std",
            "foreign_categories": (
                f"orientation = glazing_dist = {FOREIGN_CATEGORY} (вне обучающего диапазона)"
            ),
            "outliers": f"X × {OUTLIER_FACTOR}",
            "label_flip": "y → −y",
        },
        "run_ids": run_ids,
        "modes": {
            mode: {
                "time_s": results[mode]["time_s"],
                "peak_mem_bytes": results[mode]["peak_mem_bytes"],
                "false_reject_count": results[mode]["false_reject_count"],
                "thresholds": results[mode]["thresholds"],
                "metrics": _to_plain(results[mode]["metrics"]),
            }
            for mode in ("full", "chunks")
        },
    }
    (REPORTS / "results.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
