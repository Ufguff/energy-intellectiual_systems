"""Запуск ЛР3: DL-пайплайн на полном датасете и на потоке шардов."""

from __future__ import annotations

import argparse
import gc
import json
import os
import tempfile
import time
import tracemalloc
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow
import numpy as np
import pandas as pd
import torch

from energy.data import TARGETS, load_data, split_by_shape
from energy.dl.config import DLConfig
from energy.dl.data import (
    FEATURE_DIM,
    FeatureScaler,
    full_loader,
    scaler_from_full,
    scaler_from_shards,
    shard_loader,
    to_arrays,
    write_shards,
)
from energy.dl.model import (
    TwoHeadMLP,
    count_parameters,
    device_label,
    predict,
    resolve_device,
    seed_everything,
    train_model,
)
from energy.metrics import eval_metrics
from energy.utils import ROOT, _to_plain, sha256

REPORTS = ROOT / "reports" / "lab3"
DATA_XLSX = ROOT / "data" / "ENB2012_data.xlsx"
LAB2_METRICS = ROOT / "reports" / "lab2" / "ml_metrics.csv"


def fit_mode(mode: str, cfg: DLConfig, arrays: dict, shards: dict, device) -> dict:
    seed_everything(cfg.seed, cfg.deterministic)
    if device.type == "cuda":
        torch.cuda.synchronize()

    tracemalloc.start()
    started = time.perf_counter()
    if mode == "full":
        scaler = scaler_from_full(arrays["train"][0])
        train_loader = full_loader(
            *arrays["train"], scaler, cfg.batch_size, cfg.seed, True
        )
        val_loader = full_loader(
            *arrays["val"], scaler, cfg.batch_size, cfg.seed, False
        )
        test_loader = full_loader(
            *arrays["test"], scaler, cfg.batch_size, cfg.seed, False
        )
    else:
        scaler = scaler_from_shards(shards["train"])
        train_loader = shard_loader(
            shards["train"], scaler, cfg.batch_size, cfg.seed, True
        )
        val_loader = shard_loader(
            shards["val"], scaler, cfg.batch_size, cfg.seed, False
        )
        test_loader = shard_loader(
            shards["test"], scaler, cfg.batch_size, cfg.seed, False
        )

    model = TwoHeadMLP(FEATURE_DIM, cfg.hidden, cfg.dropout)
    history, best = train_model(model, train_loader, val_loader, cfg, device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    test_pred, test_true = predict(model, test_loader, device)
    return {
        "model": model,
        "scaler": scaler,
        "history": history,
        "best_epoch": best["epoch"],
        "time_s": elapsed,
        "peak_mem_bytes": peak,
        "test_pred": test_pred,
        "test_true": test_true,
    }


def log_run(
    mode: str,
    cfg: DLConfig,
    result: dict,
    metrics: dict,
    param_count: int,
    device,
) -> str:
    flat = {}
    for metric, values in metrics.items():
        for index, target in enumerate(TARGETS):
            short = "Y1" if target == "heating_load" else "Y2"
            flat[f"{short}_{metric}"] = float(values["value"][index])
            flat[f"{short}_{metric}_lo"] = float(values["lo"][index])
            flat[f"{short}_{metric}_hi"] = float(values["hi"][index])
    flat["train_time_s"] = result["time_s"]
    flat["peak_mem_bytes"] = result["peak_mem_bytes"]
    flat["best_epoch"] = result["best_epoch"]
    flat["param_count"] = param_count

    with mlflow.start_run(run_name=f"lab3_{mode}") as run:
        mlflow.log_params(
            {
                "mode": mode,
                "seed": cfg.seed,
                "batch_size": cfg.batch_size,
                "chunk_size": cfg.chunk_size,
                "epochs": cfg.epochs,
                "lr": cfg.lr,
                "hidden": "-".join(str(width) for width in cfg.hidden),
                "dropout": cfg.dropout,
                "weight_decay": cfg.weight_decay,
                "patience": cfg.patience,
                "deterministic": cfg.deterministic,
                "device": device_label(device),
                "torch": torch.__version__,
            }
        )
        mlflow.log_metrics(flat)
        history = result["history"]
        for epoch, loss, rmse in zip(
            history["epoch"], history["train_loss"], history["val_rmse"]
        ):
            mlflow.log_metrics(
                {"epoch_train_loss": loss, "epoch_val_rmse": rmse}, step=epoch
            )
        return run.info.run_id


def save_checkpoint(path: Path, result: dict, cfg: DLConfig, param_count: int) -> None:
    torch.save(
        {
            "state_dict": {k: v.cpu() for k, v in result["model"].state_dict().items()},
            "hidden": cfg.hidden,
            "dropout": cfg.dropout,
            "n_features": FEATURE_DIM,
            "param_count": param_count,
            "scaler_mean": result["scaler"].mean_,
            "scaler_std": result["scaler"].std_,
            "config": cfg.model_dump(mode="json"),
        },
        path,
    )


def load_checkpoint(path: Path, device) -> tuple:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = TwoHeadMLP(
        checkpoint["n_features"], checkpoint["hidden"], checkpoint["dropout"]
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    scaler = FeatureScaler()
    scaler.mean_ = checkpoint["scaler_mean"]
    scaler.std_ = checkpoint["scaler_std"]
    return model, scaler, checkpoint


def device_parity(path: Path, arrays: dict, cfg: DLConfig) -> dict:
    model_cpu, scaler, _ = load_checkpoint(path, torch.device("cpu"))
    X_test = scaler.transform(arrays["test"][0]).astype(np.float32)
    x_cpu = torch.from_numpy(X_test)
    with torch.no_grad():
        pred_cpu = model_cpu(x_cpu).numpy()

    row = {
        "checkpoint": path.name,
        "device_a": "cpu",
        "device_b": "cpu",
        "max_abs_diff": 0.0,
        "atol": cfg.parity_atol,
        "status": "skipped",
        "note": "CUDA недоступна, паритет устройств не измерен",
    }
    if torch.cuda.is_available():
        gpu = torch.device("cuda")
        model_gpu, _, _ = load_checkpoint(path, gpu)
        with torch.no_grad():
            pred_gpu = model_gpu(x_cpu.to(gpu)).cpu().numpy()
        diff = float(np.max(np.abs(pred_cpu - pred_gpu)))
        row.update(
            device_b=device_label(gpu),
            max_abs_diff=diff,
            status="pass" if diff <= cfg.parity_atol else "fail",
            note="",
        )
    pd.DataFrame([row]).to_csv(REPORTS / "device_parity.csv", index=False)
    return row


def memory_scaling(cfg: DLConfig) -> list[dict]:
    rows = []
    rng = np.random.default_rng(0)
    for n in (10_000, 50_000, 200_000):
        X = rng.normal(size=(n, FEATURE_DIM))
        y = rng.normal(size=(n, len(TARGETS)))
        block = np.hstack([X, y]).astype(np.float32)
        del X, y
        gc.collect()
        with tempfile.TemporaryDirectory(dir=REPORTS) as tmp:
            shards = []
            for i in range(0, n, 2048):
                path = Path(tmp) / f"{i // 2048:05d}.npy"
                np.save(path, block[i : i + 2048])
                shards.append(path)
            del block
            gc.collect()

            tracemalloc.start()
            started = time.perf_counter()
            all_rows = np.concatenate([np.load(path) for path in shards])
            full_time = time.perf_counter() - started
            _, full_peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            del all_rows
            gc.collect()

            tracemalloc.start()
            started = time.perf_counter()
            total = 0.0
            for path in shards:
                part = np.load(path)
                total += float(part[:, :FEATURE_DIM].sum())
            stream_time = time.perf_counter() - started
            _, stream_peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
        rows.append(
            {
                "dataset": f"synthetic_{n}",
                "rows": n,
                "mode": "full",
                "time_s": full_time,
                "peak_mem_bytes": full_peak,
            }
        )
        rows.append(
            {
                "dataset": f"synthetic_{n}",
                "rows": n,
                "mode": "stream",
                "time_s": stream_time,
                "peak_mem_bytes": stream_peak,
            }
        )
    return rows


def plot_curves(histories: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    for mode, history in histories.items():
        axes[0].plot(history["epoch"], history["train_loss"], label=mode)
        axes[1].plot(history["epoch"], history["val_rmse"], label=mode)
    axes[0].set_xlabel("эпоха")
    axes[0].set_ylabel("MSE на train")
    axes[0].set_title("Кривая потерь")
    axes[1].set_xlabel("эпоха")
    axes[1].set_ylabel("RMSE на val")
    axes[1].set_title("Кривая метрики")
    for axis in axes:
        axis.legend()
        axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def lab2_rows() -> list[dict]:
    if not LAB2_METRICS.exists():
        return []
    frame = pd.read_csv(LAB2_METRICS)
    return frame[frame["metric"].isin(["mae", "rmse", "r2"])].to_dict(orient="records")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="ЛР3: DL-пайплайн, полный датасет vs поток чанков"
    )
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.config is not None:
        cfg = DLConfig.model_validate_json(args.config.read_text(encoding="utf-8"))
    else:
        cfg = DLConfig(data_path=DATA_XLSX)

    REPORTS.mkdir(parents=True, exist_ok=True)
    device = resolve_device(cfg.device)
    df = load_data(cfg.data_path)
    data = split_by_shape(df, cfg.val_size, cfg.test_size, cfg.seed)
    arrays = to_arrays(data)
    shards = write_shards(arrays, REPORTS / "shards", cfg.chunk_size)
    param_count = count_parameters(TwoHeadMLP(FEATURE_DIM, cfg.hidden, cfg.dropout))

    results = {}
    for mode in ("full", "stream"):
        results[mode] = fit_mode(mode, cfg, arrays, shards, device)
        results[mode]["metrics"] = eval_metrics(
            results[mode]["test_true"],
            results[mode]["test_pred"],
            cfg.n_bootstrap,
            cfg.seed,
        )

    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    run_ids = {
        mode: log_run(
            mode, cfg, results[mode], results[mode]["metrics"], param_count, device
        )
        for mode in ("full", "stream")
    }

    checkpoint = REPORTS / "dl_model.pt"
    save_checkpoint(checkpoint, results["full"], cfg, param_count)
    checkpoint_hash = sha256(checkpoint)

    model, scaler, _ = load_checkpoint(checkpoint, torch.device("cpu"))
    X_test = scaler.transform(arrays["test"][0]).astype(np.float32)
    with torch.no_grad():
        reloaded = model(torch.from_numpy(X_test)).numpy()
    reload_diff = float(np.max(np.abs(reloaded - results["full"]["test_pred"])))

    parity = device_parity(checkpoint, arrays, cfg)

    scaler_diff = float(
        max(
            np.max(
                np.abs(
                    results["full"]["scaler"].mean_ - results["stream"]["scaler"].mean_
                )
            ),
            np.max(
                np.abs(
                    results["full"]["scaler"].std_ - results["stream"]["scaler"].std_
                )
            ),
        )
    )

    metric_rows = []
    for mode in ("full", "stream"):
        for metric in ("mae", "rmse", "r2"):
            for index, target in enumerate(TARGETS):
                values = results[mode]["metrics"][metric]
                metric_rows.append(
                    {
                        "mode": mode,
                        "target": target,
                        "metric": metric,
                        "value": values["value"][index],
                        "lo": values["lo"][index],
                        "hi": values["hi"][index],
                        "run_id": run_ids[mode],
                    }
                )
    pd.DataFrame(metric_rows).to_csv(REPORTS / "dl_metrics.csv", index=False)

    memory_rows = [
        {
            "dataset": "ENB2012",
            "rows": int(len(arrays["train"][0])),
            "mode": mode,
            "time_s": results[mode]["time_s"],
            "peak_mem_bytes": results[mode]["peak_mem_bytes"],
        }
        for mode in ("full", "stream")
    ]
    memory_rows += memory_scaling(cfg)
    pd.DataFrame(memory_rows).to_csv(REPORTS / "memory_compare.csv", index=False)

    plot_curves(
        {mode: results[mode]["history"] for mode in ("full", "stream")},
        REPORTS / "training_curves.png",
    )

    summary = {
        "config": cfg.model_dump(mode="json"),
        "device": device_label(device),
        "cuda_available": torch.cuda.is_available(),
        "torch_version": torch.__version__,
        "param_count": param_count,
        "checkpoint_sha256": checkpoint_hash,
        "checkpoint_reload_max_diff": reload_diff,
        "scaler_max_diff": scaler_diff,
        "split": data["shapes"],
        "sizes": {part: int(len(arrays[part][0])) for part in ("train", "val", "test")},
        "run_ids": run_ids,
        "modes": {
            mode: {
                "time_s": results[mode]["time_s"],
                "peak_mem_bytes": results[mode]["peak_mem_bytes"],
                "best_epoch": results[mode]["best_epoch"],
                "epochs_run": len(results[mode]["history"]["epoch"]),
                "metrics": _to_plain(results[mode]["metrics"]),
            }
            for mode in ("full", "stream")
        },
        "device_parity": parity,
        "lab2_metrics": lab2_rows(),
    }
    (REPORTS / "results.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
