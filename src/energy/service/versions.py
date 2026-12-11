"""Подготовка двух версий модели и реестра для ЛР6."""

from __future__ import annotations

import json

import joblib

from energy.data import TARGETS, load_data, split_by_shape
from energy.metrics import eval_metrics
from energy.ml.config import PipelineConfig
from energy.ml.model import build_pipeline
from energy.service.registry import now
from energy.utils import ROOT, _to_plain, sha256

REPORTS = ROOT / "reports" / "lab6"
MODELS = REPORTS / "models"
REGISTRY = REPORTS / "registry.json"
DATA = ROOT / "data" / "ENB2012_data.xlsx"
LAB2 = ROOT / "reports" / "lab2"
V2_ALPHA = 3.0


def by_target(metrics: dict) -> dict:
    return {
        name: {
            TARGETS[0]: float(metrics[name]["value"][0]),
            TARGETS[1]: float(metrics[name]["value"][1]),
        }
        for name in ("mae", "rmse", "r2")
    }


def train_v2() -> dict:
    cfg = PipelineConfig(data_path=DATA)
    data = split_by_shape(load_data(DATA), cfg.val_size, cfg.test_size, cfg.seed)
    model = build_pipeline(V2_ALPHA)
    model.fit(data["X_train"], data["y_train"])
    metrics = eval_metrics(
        data["y_test"].to_numpy(), model.predict(data["X_test"]), 200, cfg.seed
    )
    MODELS.mkdir(parents=True, exist_ok=True)
    path = MODELS / "v2.joblib"
    joblib.dump(model, path)
    return {"path": path, "metrics": by_target(metrics), "alpha": V2_ALPHA}


def main() -> int:
    REPORTS.mkdir(parents=True, exist_ok=True)
    lab2_results = json.loads((LAB2 / "results.json").read_text(encoding="utf-8"))
    v1_path = LAB2 / "ml_model.joblib"
    v2 = train_v2()
    moment = now()

    registry = {
        "schema_version": 1,
        "active": "v1",
        "previous": None,
        "versions": [
            {
                "version": "v1",
                "path": str(v1_path.relative_to(ROOT)),
                "sha256": sha256(v1_path),
                "alpha": lab2_results["best_alpha"],
                "metrics": by_target(lab2_results["full"]["metrics"]),
                "status": "рабочая",
                "created_at": moment,
                "status_history": [
                    {
                        "status": "рабочая",
                        "at": moment,
                        "reason": "исходная модель ЛР2 назначена рабочей",
                    }
                ],
            },
            {
                "version": "v2",
                "path": str(v2["path"].relative_to(ROOT)),
                "sha256": sha256(v2["path"]),
                "alpha": v2["alpha"],
                "metrics": v2["metrics"],
                "status": "пробная",
                "created_at": moment,
                "status_history": [
                    {
                        "status": "пробная",
                        "at": moment,
                        "reason": "переобучение Ridge с другим alpha для дрилла",
                    }
                ],
            },
        ],
        "history": [
            {
                "at": moment,
                "action": "init",
                "from": None,
                "to": "v1",
                "reason": "исходная модель ЛР2 назначена рабочей",
            }
        ],
    }
    REGISTRY.write_text(
        json.dumps(_to_plain(registry), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(registry, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
