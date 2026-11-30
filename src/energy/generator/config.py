"""Схема настроек генератора синтетических данных на pydantic.

Невалидная конфигурация (несуществующий путь, нулевой объём,
недопустимые доли дрейфа, чужая схема выхода) отклоняется до генерации.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from energy.data import FEATURES, TARGETS


class DriftConfig(BaseModel):
    mean_shift: float = 0.0
    spread_scale: float = 1.0
    category_shift: float = 0.0
    label_flip: float = 0.0

    @field_validator("spread_scale")
    @classmethod
    def _positive_scale(cls, v: float) -> float:
        if v <= 0:
            raise ValueError(f"spread_scale должен быть > 0, получено {v}")
        return v

    @field_validator("category_shift", "label_flip")
    @classmethod
    def _fraction(cls, v: float) -> float:
        if not 0 <= v <= 1:
            raise ValueError(f"доля должна лежать в [0, 1], получено {v}")
        return v


class GeneratorConfig(BaseModel):
    data_path: Path
    mode: Literal["similar", "random"] = "similar"
    n_samples: int = 2000
    seed: int = 42
    noise: float = 0.05
    columns: list[str] = Field(default_factory=lambda: list(FEATURES) + list(TARGETS))
    drift: DriftConfig = Field(default_factory=DriftConfig)

    @field_validator("data_path")
    @classmethod
    def _path_exists(cls, v: Path) -> Path:
        if not v.exists():
            raise ValueError(f"data_path не существует: {v}")
        return v

    @field_validator("n_samples")
    @classmethod
    def _positive_size(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"n_samples должен быть > 0, получено {v}")
        return v

    @field_validator("noise")
    @classmethod
    def _non_negative_noise(cls, v: float) -> float:
        if v < 0:
            raise ValueError(f"noise должен быть >= 0, получено {v}")
        return v

    @field_validator("columns")
    @classmethod
    def _schema(cls, v: list[str]) -> list[str]:
        expected = list(FEATURES) + list(TARGETS)
        if v != expected:
            raise ValueError(f"columns должен совпадать со схемой: {expected}")
        return v
