"""Наблюдение за дрейфом на потоке: окна, PSI/KS/CSI и отчёт evidently."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from energy.data import FEATURES, load_data
from energy.generator.config import DriftConfig, GeneratorConfig
from energy.generator.generate import generate
from energy.generator.metrics import ks, psi
from energy.service.registry import Registry
from energy.utils import ROOT, _to_plain

REPORTS = ROOT / "reports" / "lab7"
REGISTRY = ROOT / "reports" / "lab6" / "registry.json"
DATA = ROOT / "data" / "ENB2012_data.xlsx"
REFERENCE = 500
WINDOW = 200
STEP = 100
DRIFT_START = 1000
PREDICTIONS = ("heating_load_pred", "cooling_load_pred")
PSI_THRESHOLD = 0.2
KS_THRESHOLD = 0.15
CSI_THRESHOLD = 0.2
SCENARIOS = (
    ("clean", DriftConfig()),
    ("mean_shift", DriftConfig(mean_shift=1.0)),
    ("spread_scale", DriftConfig(spread_scale=2.0)),
    ("category_shift", DriftConfig(category_shift=0.5)),
)


def build_stream(drift: DriftConfig) -> pd.DataFrame:
    """1000 чистых строк, затем 1000 строк с включённым дрейфом."""
    real = load_data(DATA)
    cfg = GeneratorConfig(
        data_path=DATA, mode="similar", n_samples=DRIFT_START, seed=42
    )
    clean = generate(cfg, real)
    drifted = generate(cfg.model_copy(update={"drift": drift}), real)
    return pd.concat([clean, drifted], ignore_index=True)


def predict_stream(model, frame: pd.DataFrame) -> pd.DataFrame:
    values = np.asarray(model.predict(frame[FEATURES]), dtype=float)
    return pd.DataFrame(
        {
            "heating_load_pred": values[:, 0],
            "cooling_load_pred": values[:, 1],
        }
    )


def window_scores(reference: pd.DataFrame, window: pd.DataFrame) -> list[dict]:
    rows = []
    for column in FEATURES:
        value_psi = psi(reference[column], window[column])
        value_ks = ks(reference[column], window[column])
        rows.append(
            {
                "column": column,
                "method": "psi",
                "value": value_psi,
                "threshold": PSI_THRESHOLD,
                "alert": value_psi > PSI_THRESHOLD,
            }
        )
        rows.append(
            {
                "column": column,
                "method": "ks",
                "value": value_ks,
                "threshold": KS_THRESHOLD,
                "alert": value_ks > KS_THRESHOLD,
            }
        )
    for column in PREDICTIONS:
        value_csi = psi(reference[column], window[column])
        rows.append(
            {
                "column": column,
                "method": "csi",
                "value": value_csi,
                "threshold": CSI_THRESHOLD,
                "alert": value_csi > CSI_THRESHOLD,
            }
        )
    return rows


def write_evidently(reference: pd.DataFrame, window: pd.DataFrame, path: Path) -> None:
    from evidently import Report
    from evidently.presets import DataDriftPreset

    columns = list(FEATURES) + list(PREDICTIONS)
    snapshot = Report([DataDriftPreset()]).run(
        reference_data=reference[columns], current_data=window[columns]
    )
    snapshot.save_html(str(path))


def main() -> int:
    REPORTS.mkdir(parents=True, exist_ok=True)
    version, digest, model = Registry(REGISTRY).active()
    metric_rows: list[dict] = []
    drill_rows: list[dict] = []
    for scenario, drift in SCENARIOS:
        stream = build_stream(drift)
        data = pd.concat([stream, predict_stream(model, stream)], axis=1)
        reference = data.iloc[:REFERENCE]
        alerts: list[dict] = []
        alert_windows: list[tuple[int, pd.DataFrame]] = []
        for number, start in enumerate(range(REFERENCE, len(data) - WINDOW + 1, STEP)):
            window = data.iloc[start : start + WINDOW]
            scores = window_scores(reference, window)
            row_alert = any(item["alert"] for item in scores)
            for item in scores:
                metric_rows.append(
                    {
                        "scenario": scenario,
                        "window": number,
                        "row_start": start,
                        "row_end": start + WINDOW,
                        **item,
                    }
                )
            if row_alert:
                alerts.append({"window": number, "row_end": start + WINDOW})
                alert_windows.append((start, window))

        if scenario == "clean":
            detected = False
            alert_window = alerts[0]["window"] if alerts else None
            alert_end = alerts[0]["row_end"] if alerts else None
            delay = None
            false_alarms = len(alerts)
        elif alerts:
            detected = True
            alert_window = alerts[0]["window"]
            alert_end = alerts[0]["row_end"]
            delay = max(0, alert_end - DRIFT_START)
            false_alarms = sum(1 for item in alerts if item["row_end"] <= DRIFT_START)
        else:
            detected = False
            alert_window = None
            alert_end = None
            delay = None
            false_alarms = 0

        drill_rows.append(
            {
                "scenario": scenario,
                "drift_start": "" if scenario == "clean" else DRIFT_START,
                "detected": detected,
                "first_alert_window": alert_window,
                "first_alert_row_end": alert_end,
                "delay_rows": delay,
                "false_alarms": false_alarms,
            }
        )
        if scenario == "mean_shift":
            report_window = (
                alert_windows[0][1] if alert_windows else data.iloc[-WINDOW:]
            )
            write_evidently(reference, report_window, REPORTS / "evidently_report.html")
        print(
            f"{scenario}: detected={detected}, window={alert_window}, "
            f"delay_rows={delay}, false_alarms={false_alarms}"
        )

    with (REPORTS / "drift_metrics.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(metric_rows[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(metric_rows)
    with (REPORTS / "drift_drills.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(drill_rows[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(drill_rows)
    (REPORTS / "drift_config.json").write_text(
        json.dumps(
            _to_plain(
                {
                    "model_version": version,
                    "model_sha256": digest,
                    "reference_rows": REFERENCE,
                    "window": WINDOW,
                    "step": STEP,
                    "drift_start": DRIFT_START,
                    "thresholds": {
                        "psi": PSI_THRESHOLD,
                        "ks": KS_THRESHOLD,
                        "csi": CSI_THRESHOLD,
                    },
                    "scenarios": [name for name, _ in SCENARIOS],
                }
            ),
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"csv: {REPORTS / 'drift_metrics.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
