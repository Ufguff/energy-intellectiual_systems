"""Запуск ЛР5: генератор синтетических данных, режимы и дрейф."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from energy.data import FEATURES, load_data
from energy.generator.config import DriftConfig, GeneratorConfig
from energy.generator.generate import fit_source, generate
from energy.generator.metrics import ks, psi
from energy.utils import ROOT, _to_plain, sha256

REPORTS = ROOT / "reports" / "lab5"
DATA_XLSX = ROOT / "data" / "ENB2012_data.xlsx"
SIMILAR_PSI = 0.1
SIMILAR_KS = 0.1
RANDOM_PSI = 0.2
SIMILAR_SHARE = 0.8
RANDOM_SHARE = 0.5

DRIFT_CASES = (
    ("mean_shift", DriftConfig(mean_shift=1.0), "compactness", "mean"),
    ("spread_scale", DriftConfig(spread_scale=2.0), "compactness", "std"),
    ("category_shift", DriftConfig(category_shift=0.5), "orientation", "mode_share"),
    ("label_flip", DriftConfig(label_flip=0.5), "heating_load", "mean"),
)


def metric_rows(mode: str, real: pd.DataFrame, sample: pd.DataFrame) -> list[dict]:
    rows = []
    for column in FEATURES:
        value_psi = psi(real[column], sample[column])
        value_ks = ks(real[column], sample[column])
        if mode == "similar":
            threshold = f"PSI <= {SIMILAR_PSI} или KS <= {SIMILAR_KS}"
            passed = value_psi <= SIMILAR_PSI or value_ks <= SIMILAR_KS
        else:
            threshold = f"PSI >= {RANDOM_PSI}"
            passed = value_psi >= RANDOM_PSI
        rows.append(
            {
                "mode": mode,
                "column": column,
                "psi": value_psi,
                "ks": value_ks,
                "threshold": threshold,
                "pass": passed,
            }
        )
    return rows


def pass_share(rows: list[dict]) -> float:
    return sum(row["pass"] for row in rows) / len(rows)


def measure(frame: pd.DataFrame, column: str, statistic: str, stats: dict) -> float:
    values = frame[column].to_numpy(dtype=float)
    if statistic == "mean":
        return float(values.mean())
    if statistic == "std":
        return float(values.std(ddof=0))
    return float((values == stats[column]["mode"]).mean())


def drift_rows(
    base: pd.DataFrame, cfg: GeneratorConfig, real: pd.DataFrame
) -> list[dict]:
    stats = fit_source(real, cfg.columns)
    rows = []
    for name, drift, column, statistic in DRIFT_CASES:
        drifted = generate(cfg.model_copy(update={"drift": drift}), real=real)
        value_psi = psi(real[column], drifted[column])
        value_ks = ks(real[column], drifted[column])
        rows.append(
            {
                "knob": name,
                "column": column,
                "statistic": statistic,
                "before": measure(base, column, statistic, stats),
                "after": measure(drifted, column, statistic, stats),
                "psi": value_psi,
                "ks": value_ks,
                "changed": value_psi > SIMILAR_PSI or value_ks > SIMILAR_KS,
            }
        )
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="ЛР5: генератор синтетических данных, режимы и дрейф"
    )
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.config is not None:
        cfg = GeneratorConfig.model_validate_json(
            args.config.read_text(encoding="utf-8")
        )
    else:
        cfg = GeneratorConfig(data_path=DATA_XLSX)

    REPORTS.mkdir(parents=True, exist_ok=True)
    real = load_data(cfg.data_path)
    similar_cfg = cfg.model_copy(update={"mode": "similar", "drift": DriftConfig()})
    random_cfg = cfg.model_copy(update={"mode": "random", "drift": DriftConfig()})
    similar = generate(similar_cfg, real=real)
    random = generate(random_cfg, real=real)

    hashes = {}
    for mode, frame in (("similar", similar), ("random", random)):
        path = REPORTS / f"synthetic_{mode}.csv"
        frame.to_csv(path, index=False, float_format="%.10f")
        hashes[mode] = sha256(path)

    metrics = {
        "similar": metric_rows("similar", real, similar),
        "random": metric_rows("random", real, random),
    }
    shares = {mode: pass_share(rows) for mode, rows in metrics.items()}
    verdicts = {
        "similar": shares["similar"] >= SIMILAR_SHARE,
        "random": shares["random"] >= RANDOM_SHARE,
    }

    rows = metrics["similar"] + metrics["random"]
    pd.DataFrame(rows).to_csv(REPORTS / "synthetic_metrics.csv", index=False)

    drift = drift_rows(similar, similar_cfg, real)

    (REPORTS / "generator_config.json").write_text(
        json.dumps(cfg.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    summary = {
        "config": cfg.model_dump(mode="json"),
        "sample_hashes": hashes,
        "sizes": {"real": len(real), "synthetic": len(similar)},
        "metrics": metrics,
        "pass_share": shares,
        "thresholds": {
            "similar": (
                f"PSI <= {SIMILAR_PSI} или KS <= {SIMILAR_KS} "
                f"не менее чем по {SIMILAR_SHARE:.0%} признаков"
            ),
            "random": (
                f"PSI >= {RANDOM_PSI} не менее чем по {RANDOM_SHARE:.0%} признаков"
            ),
        },
        "verdicts": verdicts,
        "drift": drift,
    }
    (REPORTS / "results.json").write_text(
        json.dumps(_to_plain(summary), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(_to_plain(summary), ensure_ascii=False, indent=2))
    return 0 if all(verdicts.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
