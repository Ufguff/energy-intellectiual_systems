"""Дрилл ЛР6: контрактные случаи, сто запросов на адрес, переключение под нагрузкой."""

from __future__ import annotations

import csv
import json
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import uvicorn

from energy.service.app import create_app
from energy.service.monitor import poll, write_plot
from energy.utils import ROOT, sha256

REPORTS = ROOT / "reports" / "lab6"
REGISTRY = REPORTS / "registry.json"
VALID = {
    "compactness": 0.76,
    "surface_area": 661.5,
    "wall_area": 294.0,
    "roof_area": 147.0,
    "height": 7.0,
    "orientation": 3,
    "glazing_area": 0.1,
    "glazing_dist": 2,
}
WORKERS = 8


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def start_server() -> tuple[uvicorn.Server, threading.Thread, str]:
    port = free_port()
    config = uvicorn.Config(
        create_app(REGISTRY),
        host="127.0.0.1",
        port=port,
        log_level="error",
        access_log=False,
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    if not server.started:
        raise RuntimeError("сервис не поднялся")
    return server, thread, f"http://127.0.0.1:{port}"


def check(
    client: httpx.Client, name: str, method: str, path: str, payload, expected: int
):
    response = client.request(method, path, json=payload)
    return {
        "case": name,
        "expected": expected,
        "actual": response.status_code,
        "ok": response.status_code == expected,
        "detail": response.text[:200],
    }


def burst(client: httpx.Client, path: str) -> dict:
    codes = [client.get(path).status_code for _ in range(100)]
    return {"path": path, "requests": len(codes), "ok": codes.count(200)}


def switch_burst(client: httpx.Client) -> dict:
    codes = []
    for index in range(100):
        if index % 2 == 0:
            response = client.post(
                "/promote", json={"version": "v2", "reason": "нагрузка: продвижение"}
            )
        else:
            response = client.post("/rollback")
        codes.append(response.status_code)
    return {
        "path": "/promote + /rollback",
        "requests": len(codes),
        "ok": codes.count(200),
    }


def worker(
    url: str, stop: threading.Event, rows: list, lock: threading.Lock, number: int
) -> None:
    with httpx.Client(base_url=url, timeout=5.0) as client:
        while not stop.is_set():
            started = time.perf_counter()
            try:
                response = client.post("/predict", json=VALID)
                elapsed = (time.perf_counter() - started) * 1000
                version = response.json().get("model_version")
                row = {
                    "phase": "load",
                    "worker": number,
                    "status": response.status_code,
                    "version": version,
                    "latency_ms": round(elapsed, 3),
                    "error": "",
                }
            except Exception as exc:  # noqa: BLE001 — сетевой сбой считаем потерей
                row = {
                    "phase": "load",
                    "worker": number,
                    "status": 0,
                    "version": "",
                    "latency_ms": round((time.perf_counter() - started) * 1000, 3),
                    "error": type(exc).__name__,
                }
            with lock:
                rows.append(row)


def write_csv(rows: list[dict], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["phase", "worker", "status", "version", "latency_ms", "error"],
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    REPORTS.mkdir(parents=True, exist_ok=True)
    server, thread, url = start_server()
    checks: list[dict] = []
    bursts: list[dict] = []
    rows: list[dict] = []
    lock = threading.Lock()
    stop_monitor = threading.Event()
    monitor_rows: list[dict] = []

    try:
        with httpx.Client(base_url=url, timeout=5.0) as client:
            missing = dict(VALID)
            missing.pop("height")
            bad_type = dict(VALID, compactness="рыхлый")
            out_of_range = dict(VALID, compactness=5.0)
            extra = dict(VALID, window=1)
            checks.append(check(client, "valid", "POST", "/predict", VALID, 200))
            checks.append(
                check(client, "missing_field", "POST", "/predict", missing, 422)
            )
            checks.append(
                check(client, "wrong_type", "POST", "/predict", bad_type, 422)
            )
            checks.append(
                check(client, "out_of_range", "POST", "/predict", out_of_range, 422)
            )
            checks.append(check(client, "extra_field", "POST", "/predict", extra, 422))
            checks.append(
                check(
                    client,
                    "unknown_version",
                    "POST",
                    "/promote",
                    {"version": "v99"},
                    404,
                )
            )
            checks.append(
                check(
                    client, "rollback_without_previous", "POST", "/rollback", None, 409
                )
            )
            checks.append(
                check(
                    client,
                    "promote_v2",
                    "POST",
                    "/promote",
                    {"version": "v2", "reason": "проверка переключения"},
                    200,
                )
            )
            checks.append(check(client, "rollback_v1", "POST", "/rollback", None, 200))

            for path in ("/health", "/models", "/metrics", "/predict"):
                if path == "/predict":
                    codes = [
                        client.post(path, json=VALID).status_code for _ in range(100)
                    ]
                    bursts.append(
                        {"path": path, "requests": len(codes), "ok": codes.count(200)}
                    )
                else:
                    bursts.append(burst(client, path))
            bursts.append(switch_burst(client))

        monitor_thread = threading.Thread(
            target=lambda: monitor_rows.extend(
                poll(url, stop_monitor, 0.25, REPORTS / "monitor.log")
            ),
            daemon=True,
        )
        monitor_thread.start()

        stop_load = threading.Event()
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            futures = [
                pool.submit(worker, url, stop_load, rows, lock, number)
                for number in range(WORKERS)
            ]
            time.sleep(0.5)
            with httpx.Client(base_url=url, timeout=5.0) as client:
                client.post(
                    "/promote",
                    json={
                        "version": "v2",
                        "reason": "дрилл: продвижение под нагрузкой",
                    },
                )
                time.sleep(1.0)
                client.post("/rollback")
            time.sleep(1.0)
            stop_load.set()
            for future in futures:
                future.result()

        stop_monitor.set()
        monitor_thread.join(timeout=5)
        write_plot(monitor_rows, REPORTS / "monitor.png")
        write_csv(rows, REPORTS / "switch_drill.csv")
    finally:
        server.should_exit = True
        thread.join(timeout=5)

    total = len(rows)
    success = sum(row["status"] == 200 for row in rows)
    lost = sum(row["status"] == 0 for row in rows)
    share = success / total if total else 0.0
    lines = ["Контрактные случаи:"]
    for item in checks:
        lines.append(
            f"{item['case']}: ожидался {item['expected']}, получен {item['actual']}, "
            f"{'ок' if item['ok'] else 'ОШИБКА'}"
        )
    lines.append("")
    lines.append("По сто запросов на адрес:")
    for item in bursts:
        lines.append(f"{item['path']}: {item['ok']} из {item['requests']} успешных")
    lines.append("")
    lines.append("Переключение под нагрузкой:")
    lines.append(f"запросов: {total}")
    lines.append(f"успешных: {success}")
    lines.append(f"доля успешных: {share:.4%}")
    lines.append(f"потерянных: {lost}")
    lines.append("")
    lines.append("Смена активной версии:")
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    for item in registry["history"]:
        lines.append(
            f"{item['at']} {item['action']}: {item['from']} -> {item['to']}; {item['reason']}"
        )
    text = "\n".join(lines) + "\n"
    (REPORTS / "service_tests.log").write_text(text, encoding="utf-8")
    print(text)
    print(f"registry sha256: {sha256(REGISTRY)}")
    return (
        0 if all(item["ok"] for item in checks) and share >= 0.999 and lost == 0 else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
