"""Негативные контроли ЛР4.

1. Невалидная конфигурация отклоняется схемой pydantic.
2. Статистики чанкового режима совпадают с полными.
3. Чужеродные входы отклоняются, свои данные не отклоняются сверх порога.
4. Сохранённые параметры загружаются и воспроизводят отказы.
"""

from __future__ import annotations

import json

import joblib
import numpy as np

from energy.data import SHAPE_COLS, load_data, split_by_shape
from energy.validator.config import ValidatorConfig
from energy.validator.run import (
    DATA_XLSX,
    FOREIGN_CATEGORY,
    FOREIGN_SHIFT,
    OUTLIER_FACTOR,
    REPORTS,
    fit_chunks,
    fit_full,
    predict,
)
from energy.validator.stats import (
    calibrate,
    compare_params,
    load_params,
    reject,
    score,
)

STATS_TOL = 1e-8


def check_invalid_config() -> tuple[bool, list[str]]:
    cases = [
        ("нет файла данных", {"data_path": REPORTS / "missing.xlsx"}),
        ("chunk_size = 0", {"data_path": DATA_XLSX, "chunk_size": 0}),
        (
            "false_reject_target = 1",
            {"data_path": DATA_XLSX, "false_reject_target": 1.0},
        ),
    ]
    lines, ok = [], True
    for label, kwargs in cases:
        try:
            ValidatorConfig(**kwargs)
            ok = False
            lines.append(f"[FAIL] принята невалидная конфигурация: {label}")
        except ValueError as exc:
            lines.append(f"[OK] отказ: {label}\n     {type(exc).__name__}: {exc}")
    return ok, lines


def foreign_rows(cfg: ValidatorConfig, params: dict) -> list[tuple]:
    df = load_data(cfg.data_path)
    data = split_by_shape(df, cfg.val_size, cfg.test_size, cfg.seed)
    X = data["X_test"][cfg.features].to_numpy(dtype=np.float64)
    y = data["y_test"].to_numpy(dtype=np.float64)
    names = list(cfg.features)

    shifted = X[1] + FOREIGN_SHIFT * params["std"]
    categories = X[2].copy()
    categories[names.index("orientation")] = FOREIGN_CATEGORY
    categories[names.index("glazing_dist")] = FOREIGN_CATEGORY
    rows = [
        ("свои данные", "принять", X[0], y[0]),
        ("сдвиг средних", "отклонить", shifted, y[1]),
        ("чужие категории", "отклонить", categories, y[2]),
        ("выбросы", "отклонить", X[3] * OUTLIER_FACTOR, y[3]),
        ("переворот меток", "отклонить", X[4], -y[4]),
    ]
    return rows


def main() -> int:
    REPORTS.mkdir(parents=True, exist_ok=True)
    cfg = ValidatorConfig(data_path=DATA_XLSX)
    df = load_data(cfg.data_path)
    data = split_by_shape(df, cfg.val_size, cfg.test_size, cfg.seed)
    model = joblib.load(cfg.model_path)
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

    params_full, _, _ = fit_full(cfg, X["train"], y["train"], pred["train"])
    params_chunks, _, _ = fit_chunks(cfg, X["train"], y["train"], pred["train"])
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
    stats_ok = stats_diff["raw_max_abs_diff"] <= STATS_TOL

    own_reject = reject(
        X["test"], y["test"], predict(model, X["test"], cfg.features), params_full
    )
    own_reject_chunks = reject(
        X["test"], y["test"], predict(model, X["test"], cfg.features), params_chunks
    )
    decisions_ok = bool(np.array_equal(own_reject, own_reject_chunks))
    own_rate = float(own_reject.mean())
    own_ok = own_rate <= cfg.max_false_reject

    rows = foreign_rows(cfg, params_full)
    table, foreign_ok = [], True
    for name, expected, x_row, y_row in rows:
        x_batch = np.asarray(x_row, dtype=np.float64).reshape(1, -1)
        y_batch = np.asarray(y_row, dtype=np.float64).reshape(1, -1)
        value = float(
            score(
                x_batch,
                y_batch,
                predict(model, x_batch, cfg.features),
                params_full,
            )[0]
        )
        verdict = "отклонён" if value > 1.0 else "принят"
        expected_verdict = "отклонён" if expected == "отклонить" else "принят"
        row_ok = verdict == expected_verdict
        foreign_ok = foreign_ok and row_ok
        table.append((name, expected, value, verdict, row_ok))

    npz_path = REPORTS / "validator_params.npz"
    reload_ok, reload_note = False, "файл не найден"
    if npz_path.exists():
        saved = load_params(npz_path)
        saved_scores = score(
            X["test"],
            y["test"],
            predict(model, X["test"], cfg.features),
            saved,
        )
        reload_ok = bool(np.array_equal(saved_scores > 1.0, own_reject))
        reload_note = (
            f"отказов {int((saved_scores > 1.0).sum())} из {len(saved_scores)}, "
            f"совпадают с прогоном: {reload_ok}"
        )

    expected_ok = True
    recall_ok = True
    results_path = REPORTS / "results.json"
    result_note = "results.json не найден"
    recall_note = "results.json не найден"
    if results_path.exists():
        results = json.loads(results_path.read_text(encoding="utf-8"))
        expected = results["modes"]["full"]["false_reject_count"]
        expected_ok = expected == int(own_reject.sum())
        result_note = f"прогон: {expected}, пересчёт: {int(own_reject.sum())}"
        foreign = next(
            row
            for row in results["modes"]["full"]["metrics"]
            if row["scenario"] == "all_foreign"
        )
        recall_ok = foreign["recall"] >= cfg.min_recall
        recall_note = f"полнота {foreign['recall']:.4f} при пороге {cfg.min_recall}"

    lines = ["ЛР4, негативные контроли", ""]
    invalid_ok, invalid_lines = check_invalid_config()
    lines += invalid_lines
    lines += [
        "",
        (
            f"[{'OK' if stats_ok else 'FAIL'}] сырые статистики чанков и полного режима: "
            f"max |Δ| = {stats_diff['raw_max_abs_diff']:.3g} (допуск {STATS_TOL:g})"
        ),
        (
            f"[{'OK' if decisions_ok else 'FAIL'}] вердикты чанкового и полного режимов: "
            f"совпадают = {decisions_ok}, производные матрицы: "
            f"max |Δ| = {stats_diff['derived_max_abs_diff']:.3g}"
        ),
        (
            f"[{'OK' if own_ok else 'FAIL'}] ложные отказы на своих данных: "
            f"{int(own_reject.sum())}/{len(own_reject)} = {own_rate:.4f} "
            f"(порог {cfg.max_false_reject})"
        ),
        f"[{'OK' if reload_ok else 'FAIL'}] загрузка validator_params.npz: {reload_note}",
        f"[{'OK' if expected_ok else 'FAIL'}] счётчик отказов прогона: {result_note}",
        f"[{'OK' if recall_ok else 'FAIL'}] полнота отказа чужеродных: {recall_note}",
        "",
        "Чужеродные входы (ожидаемый вердикт — фактический)",
        "",
        "| сценарий | ожидание | балл | вердикт |",
        "|---|---|---|---|",
    ]
    lines += [
        f"| {name} | {expected} | {value:.3f} | {verdict} |"
        for name, expected, value, verdict, _ in table
    ]

    checks = {
        "invalid_config": invalid_ok,
        "stats_match": stats_ok,
        "decisions_match": decisions_ok,
        "false_reject_within_limit": own_ok,
        "foreign_rejected": foreign_ok,
        "params_reload": reload_ok,
        "run_count_match": expected_ok,
        "recall_above_min": recall_ok,
    }
    lines += [
        "",
        f"[{'OK' if foreign_ok else 'FAIL'}] ни один чужеродный вход не принят молча",
        "",
        f"ИТОГ: {checks}",
    ]
    text = "\n".join(lines) + "\n"
    (REPORTS / "validator_negative.log").write_text(text, encoding="utf-8")
    print(text)
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
