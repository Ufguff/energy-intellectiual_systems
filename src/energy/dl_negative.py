"""Негативные контроли ЛР3.

1. Невалидная конфигурация отклоняется схемой pydantic.
2. Снятая фиксация зерна даёт расхождение прогонов.
3. Повтор с тем же зерном укладывается в объявленный допуск.
4. Пик потокового режима не растёт с объёмом данных.
5. Чекпоинт загружается и воспроизводит предсказания.
6. Паритет устройств при доступной CUDA.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from energy.data import load_data, split_by_shape
from energy.dl_config import DLConfig
from energy.dl_data import full_loader, scaler_from_full, to_arrays
from energy.dl_model import TwoHeadMLP, predict, seed_everything, train_model
from energy.dl_run import (
    DATA_XLSX,
    REPORTS,
    device_parity,
    load_checkpoint,
    memory_scaling,
)

REPEAT_ATOL = 0.005


def check_invalid_config() -> tuple[bool, list[str]]:
    cases = [
        ("нет файла данных", dict(data_path=REPORTS / "missing.xlsx")),
        ("chunk_size = 0", dict(data_path=DATA_XLSX, chunk_size=0)),
        ("dropout = 1", dict(data_path=DATA_XLSX, dropout=1.0)),
    ]
    lines, ok = [], True
    for label, kwargs in cases:
        try:
            DLConfig(**kwargs)
            ok = False
            lines.append(f"[FAIL] принята невалидная конфигурация: {label}")
        except Exception as exc:
            lines.append(f"[OK] отказ: {label}\n     {type(exc).__name__}: {exc}")
    return ok, lines


def train_once(
    cfg: DLConfig, arrays: dict, seed: int | None
) -> tuple[np.ndarray, float]:
    if seed is not None:
        seed_everything(seed, cfg.deterministic)
    device = torch.device("cpu")
    scaler = scaler_from_full(arrays["train"][0])
    train_loader = full_loader(*arrays["train"], scaler, cfg.batch_size, cfg.seed, True)
    val_loader = full_loader(*arrays["val"], scaler, cfg.batch_size, cfg.seed, False)
    test_loader = full_loader(*arrays["test"], scaler, cfg.batch_size, cfg.seed, False)
    model = TwoHeadMLP(arrays["train"][0].shape[1], cfg.hidden, cfg.dropout)
    train_model(model, train_loader, val_loader, cfg, device)
    predictions, targets = predict(model, test_loader, device)
    rmse = float(np.sqrt(np.mean((targets - predictions) ** 2)))
    return predictions, rmse


def check_reproducibility(cfg: DLConfig, arrays: dict) -> tuple[bool, dict]:
    small = cfg.model_copy(update={"epochs": 60, "patience": 15})
    pred_a, rmse_a = train_once(small, arrays, small.seed)
    pred_b, rmse_b = train_once(small, arrays, small.seed)
    pred_c, rmse_c = train_once(small, arrays, None)

    fixed_diff = float(np.max(np.abs(pred_a - pred_b)))
    fixed_ok = fixed_diff <= REPEAT_ATOL and abs(rmse_a - rmse_b) <= REPEAT_ATOL
    seed_diff = float(np.max(np.abs(pred_a - pred_c)))
    seed_ok = seed_diff > REPEAT_ATOL or abs(rmse_a - rmse_c) > REPEAT_ATOL
    details = {
        "fixed_seed_max_diff": fixed_diff,
        "fixed_seed_rmse_diff": abs(rmse_a - rmse_b),
        "unfixed_seed_max_diff": seed_diff,
        "unfixed_seed_rmse_diff": abs(rmse_a - rmse_c),
    }
    return fixed_ok and seed_ok, details


def check_memory_flat(cfg: DLConfig) -> tuple[bool, list[dict]]:
    path = REPORTS / "memory_compare.csv"
    if path.exists():
        frame = pd.read_csv(path)
        rows = frame[frame["dataset"].str.startswith("synthetic_")].to_dict("records")
    else:
        rows = memory_scaling(cfg)
    stream = {
        row["rows"]: row["peak_mem_bytes"] for row in rows if row["mode"] == "stream"
    }
    full = {row["rows"]: row["peak_mem_bytes"] for row in rows if row["mode"] == "full"}
    stream_flat = max(stream.values()) <= min(stream.values()) * 1.5
    full_grows = full[max(full)] > full[min(full)] * 2
    return stream_flat and full_grows, rows


def check_checkpoint(arrays: dict) -> tuple[bool, float]:
    path = REPORTS / "dl_model.pt"
    if not path.exists():
        return False, float("nan")
    device = torch.device("cpu")
    model, scaler, _ = load_checkpoint(path, device)
    x = torch.from_numpy(scaler.transform(arrays["test"][0]).astype(np.float32))
    with torch.no_grad():
        first = model(x).numpy()
        second = model(x).numpy()
    diff = float(np.max(np.abs(first - second)))
    return bool(np.all(np.isfinite(first))) and diff == 0.0, diff


def main() -> int:
    REPORTS.mkdir(parents=True, exist_ok=True)
    cfg = DLConfig(data_path=DATA_XLSX)
    df = load_data(cfg.data_path)
    data = split_by_shape(df, cfg.val_size, cfg.test_size, cfg.seed)
    arrays = to_arrays(data)

    invalid_ok, invalid_lines = check_invalid_config()
    repro_ok, repro = check_reproducibility(cfg, arrays)
    memory_ok, memory_rows = check_memory_flat(cfg)
    checkpoint_ok, checkpoint_diff = check_checkpoint(arrays)
    parity = device_parity(REPORTS / "dl_model.pt", arrays, cfg)
    parity_ok = parity["status"] in {"pass", "skipped"}

    lines = ["ЛР3, негативные контроли", ""]
    lines += invalid_lines
    lines += [
        "",
        f"[{'OK' if repro_ok else 'FAIL'}] повтор с зерном {cfg.seed}: "
        f"max |Δ| = {repro['fixed_seed_max_diff']:.3g}, "
        f"ΔRMSE = {repro['fixed_seed_rmse_diff']:.3g} "
        f"(допуск {REPEAT_ATOL})",
        f"[{'OK' if repro_ok else 'FAIL'}] без фиксации зерна: "
        f"max |Δ| = {repro['unfixed_seed_max_diff']:.3g}, "
        f"ΔRMSE = {repro['unfixed_seed_rmse_diff']:.3g}",
        "",
        f"[{'OK' if memory_ok else 'FAIL'}] пики потокового режима: "
        + ", ".join(
            f"{row['rows']}: {row['peak_mem_bytes'] / 1024:.1f} КБ"
            for row in memory_rows
            if row["mode"] == "stream"
        ),
        f"[{'OK' if memory_ok else 'FAIL'}] пики полного режима: "
        + ", ".join(
            f"{row['rows']}: {row['peak_mem_bytes'] / 1024 / 1024:.1f} МБ"
            for row in memory_rows
            if row["mode"] == "full"
        ),
        "",
        f"[{'OK' if checkpoint_ok else 'FAIL'}] загрузка чекпоинта: "
        f"max |Δ| = {checkpoint_diff:.3g}",
        f"[{'OK' if parity_ok else 'FAIL'}] паритет устройств: "
        f"{parity['status']}, {parity['note'] or parity['device_b']}",
    ]

    checks = {
        "invalid_config": invalid_ok,
        "reproducibility": repro_ok,
        "memory_flat": memory_ok,
        "checkpoint": checkpoint_ok,
        "device_parity": parity_ok,
    }
    lines += ["", f"ИТОГ: {checks}"]
    text = "\n".join(lines) + "\n"
    (REPORTS / "dl_negative.log").write_text(text, encoding="utf-8")
    print(text)
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
