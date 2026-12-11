"""Сервис мониторинга: текстовый журнал и график состояния сервиса."""

from __future__ import annotations

import argparse
import threading
import time
from pathlib import Path

import httpx
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from energy.utils import ROOT

REPORTS = ROOT / "reports" / "lab6"


def sample(client: httpx.Client, url: str) -> dict:
    moment = time.time()
    try:
        health = client.get(f"{url}/health").json()
        metrics = client.get(f"{url}/metrics").json()
        return {
            "at": moment,
            "ok": True,
            "active_version": health["active_version"],
            **metrics,
        }
    except Exception as exc:  # noqa: BLE001 — сервис мог остановиться во время дрилла
        return {
            "at": moment,
            "ok": False,
            "error": str(exc),
            "active_version": None,
            "requests_total": 0,
            "errors_total": 0,
            "latency_ms": {"p50": 0.0, "p95": 0.0, "p99": 0.0},
        }


def log_line(row: dict) -> str:
    return (
        f"{time.strftime('%H:%M:%S', time.localtime(row['at']))} "
        f"status={'ok' if row['ok'] else 'fail'} "
        f"active={row.get('active_version')} "
        f"requests={row.get('requests_total', 0)} "
        f"errors={row.get('errors_total', 0)} "
        f"p95_ms={row.get('latency_ms', {}).get('p95', 0)}"
    )


def poll(
    url: str, stop: threading.Event, interval: float, log_path: Path
) -> list[dict]:
    rows: list[dict] = []
    with (
        httpx.Client(timeout=2.0) as client,
        log_path.open("w", encoding="utf-8") as handle,
    ):
        while not stop.is_set():
            row = sample(client, url)
            rows.append(row)
            handle.write(log_line(row) + "\n")
            handle.flush()
            stop.wait(interval)
    return rows


def write_plot(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    start = rows[0]["at"]
    times = [row["at"] - start for row in rows]
    versions = sorted(
        {row["active_version"] for row in rows if row.get("active_version")}
    )
    position = {version: index for index, version in enumerate(versions)}

    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
    axes[0][0].plot(times, [row.get("requests_total", 0) for row in rows])
    axes[0][0].set_title("Запросы")
    axes[0][1].plot(
        times, [row.get("errors_total", 0) for row in rows], color="tab:red"
    )
    axes[0][1].set_title("Ошибки")
    axes[1][0].plot(
        times,
        [row.get("latency_ms", {}).get("p95", 0) for row in rows],
        color="tab:green",
    )
    axes[1][0].set_title("p95 задержки, мс")
    axes[1][1].step(
        times,
        [position.get(row.get("active_version"), -1) for row in rows],
        where="post",
    )
    axes[1][1].set_yticks(range(len(versions)), versions)
    axes[1][1].set_title("Активная версия")
    for axis in axes.flat:
        axis.grid(alpha=0.3)
        axis.set_xlabel("Время, с")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Мониторинг FastAPI-сервиса ЛР6")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--interval", type=float, default=0.5)
    parser.add_argument("--out", type=Path, default=REPORTS)
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    timer = threading.Timer(args.duration, stop.set)
    timer.start()
    rows = poll(args.url, stop, args.interval, args.out / "monitor.log")
    timer.cancel()
    write_plot(rows, args.out / "monitor.png")
    print(f"точек: {len(rows)}, журнал: {args.out / 'monitor.log'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
