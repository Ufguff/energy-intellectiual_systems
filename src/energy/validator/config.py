"""Схема настроек валидатора на pydantic.

Невалидная конфигурация (несуществующие пути, нулевой размер чанка,
недопустимые пороги, неверное разбиение) отклоняется до запуска.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from energy.data import FEATURES
from energy.utils import ROOT


class ValidatorConfig(BaseModel):
    data_path: Path
    model_path: Path = Field(
        default_factory=lambda: ROOT / "reports" / "lab2" / "ml_model.joblib"
    )
    seed: int = 42
    chunk_size: int = 128
    features: list[str] = Field(default_factory=lambda: list(FEATURES))
    method: Literal["mahalanobis"] = "mahalanobis"
    shrinkage: float = 1e-6
    false_reject_target: float = 0.01
    min_recall: float = 0.90
    max_false_reject: float = 0.05
    val_size: float = 0.15
    test_size: float = 0.15

    @field_validator("data_path", "model_path")
    @classmethod
    def _path_exists(cls, v: Path) -> Path:
        if not v.exists():
            raise ValueError(f"путь не существует: {v}")
        return v

    @field_validator("chunk_size")
    @classmethod
    def _positive_int(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"chunk_size должен быть > 0, получено {v}")
        return v

    @field_validator("features")
    @classmethod
    def _features(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("features не может быть пустым")
        if len(set(v)) != len(v):
            raise ValueError("features содержит повторы")
        return v

    @field_validator("shrinkage")
    @classmethod
    def _non_negative(cls, v: float) -> float:
        if v < 0:
            raise ValueError(f"shrinkage должен быть >= 0, получено {v}")
        return v

    @field_validator("false_reject_target", "max_false_reject")
    @classmethod
    def _fraction(cls, v: float) -> float:
        if not 0 <= v < 1:
            raise ValueError(f"доля должна лежать в [0, 1), получено {v}")
        return v

    @field_validator("min_recall")
    @classmethod
    def _recall(cls, v: float) -> float:
        if not 0 < v <= 1:
            raise ValueError(f"min_recall должен лежать в (0, 1], получено {v}")
        return v

    @model_validator(mode="after")
    def _check_splits(self) -> ValidatorConfig:
        if not (0 < self.val_size < 1 and 0 < self.test_size < 1):
            raise ValueError("val_size и test_size должны лежать в (0, 1)")
        if self.val_size + self.test_size >= 1:
            raise ValueError("val_size + test_size должно быть < 1")
        return self
