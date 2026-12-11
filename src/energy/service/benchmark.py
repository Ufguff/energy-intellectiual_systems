"""Бенчмарк пакетного инференса: прогрев, повторы, число исполнителей."""

from __future__ import annotations

import csv
import statistics
import time

import httpx
import pandas as pd

from energy.data import FEATURES
from energy.service.drill import start_server
from energy.utils import ROOT

REPORTS = ROOT / "reports" / "lab7"
DATA = ROOT / "reports" / "lab5" / "synthetic_similar.csv"
WORKER_LEVELS = [1, 2, 4, 8, 16]
BATCH_SIZES = [1, 64, 256, 1024]
WARMUP = 2
REPEATS = 5
SINGLE_REQUESTS = 100


def load_rows() -> list[dict]:
    frame = pd.read_csv(DATA)[FEATURES].head(max(BATCH_SIZES))
    rows = []
    for item in frame.to_dict("records"):
        rows.append(
            {
                key: int(value)
                if key in ("orientation", "glazing_dist")
                else float(value)
                for key, value in item.items()
            }
        )
    return rows


def main() -> int:
    REPORTS.mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    server, thread, url = start_server()
    records: list[dict] = []
    try:
        with httpx.Client(base_url=url, timeout=30.0) as client:
            for _ in range(WARMUP):
                client.post("/predict", json=rows[0])
            for request in range(SINGLE_REQUESTS):
                started = time.perf_counter()
                response = client.post("/predict", json=rows[0])
                elapsed = (time.perf_counter() - started) * 1000
                response.raise_for_status()
                records.append(
                    {
                        "mode": "single",
                        "batch_size": 1,
                        "n_jobs": 1,
                        "workers_used": 1,
                        "phase": "measure",
                        "repeat": request,
                        "latency_ms": round(elapsed, 3),
                        "throughput_rps": round(1000 / elapsed, 2),
                    }
                )
            for workers in WORKER_LEVELS:
                for size in BATCH_SIZES:
                    payload = {"rows": rows[:size], "workers": workers}
                    for phase, count in (("warmup", WARMUP), ("measure", REPEATS)):
                        for repeat in range(count):
                            started = time.perf_counter()
                            response = client.post("/predict/batch", json=payload)
                            elapsed = (time.perf_counter() - started) * 1000
                            response.raise_for_status()
                            body = response.json()
                            records.append(
                                {
                                    "mode": "batch",
                                    "batch_size": size,
                                    "n_jobs": workers,
                                    "workers_used": body["workers"],
                                    "phase": phase,
                                    "repeat": repeat,
                                    "latency_ms": round(elapsed, 3),
                                    "throughput_rps": round(size * 1000 / elapsed, 2),
                                }
                            )
    finally:
        server.should_exit = True
        thread.join(timeout=5)

    path = REPORTS / "parallel_benchmark.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(records[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(records)

    measured = [row for row in records if row["phase"] == "measure"]
    single = [row["latency_ms"] for row in measured if row["mode"] == "single"]
    print(f"одиночных запросов: {len(single)}")
    print(f"медиана /predict: {statistics.median(single):.3f} мс")
    print("пакетный режим, медиана по замерам:")
    for workers in WORKER_LEVELS:
        for size in BATCH_SIZES:
            values = [
                row["latency_ms"]
                for row in measured
                if row["mode"] == "batch"
                and row["n_jobs"] == workers
                and row["batch_size"] == size
            ]
            print(
                f"  workers={workers:2d} batch={size:4d}: "
                f"{statistics.median(values):8.3f} мс"
            )
    print(f"csv: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
