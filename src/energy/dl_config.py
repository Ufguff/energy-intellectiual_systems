"""Схема настроек DL-пайплайна на pydantic.

Невалидная конфигурация (несуществующий путь, нулевые размеры,
недопустимое разбиение) приводит к отказу ещё до запуска обучения.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class DLConfig(BaseModel):
    data_path: Path
    seed: int = 42
    chunk_size: int = 128
    batch_size: int = 32
    epochs: int = 300
    lr: float = 1e-2
    hidden: list[int] = Field(default_factory=lambda: [64, 32])
    dropout: float = 0.1
    weight_decay: float = 0.0
    patience: int = 30
    min_delta: float = 1e-4
    data_mode: Literal["full", "stream"] = "full"
    device: Literal["auto", "cpu", "cuda"] = "auto"
    deterministic: bool = True
    n_bootstrap: int = 2000
    val_size: float = 0.15
    test_size: float = 0.15
    parity_atol: float = 1e-5

    @field_validator("data_path")
    @classmethod
    def _path_exists(cls, v: Path) -> Path:
        if not v.exists():
            raise ValueError(f"data_path не существует: {v}")
        return v

    @field_validator("chunk_size", "batch_size", "epochs", "patience", "n_bootstrap")
    @classmethod
    def _positive_int(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"значение должно быть > 0, получено {v}")
        return v

    @field_validator("hidden")
    @classmethod
    def _hidden_layers(cls, v: list[int]) -> list[int]:
        if not v or any(width <= 0 for width in v):
            raise ValueError(
                f"hidden должен содержать положительные ширины, получено {v}"
            )
        return v

    @field_validator("lr", "parity_atol")
    @classmethod
    def _positive_float(cls, v: float) -> float:
        if v <= 0:
            raise ValueError(f"значение должно быть > 0, получено {v}")
        return v

    @field_validator("dropout")
    @classmethod
    def _dropout_range(cls, v: float) -> float:
        if not 0 <= v < 1:
            raise ValueError(f"dropout должен лежать в [0, 1), получено {v}")
        return v

    @field_validator("min_delta", "weight_decay")
    @classmethod
    def _non_negative_float(cls, v: float) -> float:
        if v < 0:
            raise ValueError(f"значение должно быть >= 0, получено {v}")
        return v

    @model_validator(mode="after")
    def _check_splits(self) -> "DLConfig":
        if not (0 < self.val_size < 1 and 0 < self.test_size < 1):
            raise ValueError("val_size и test_size должны лежать в (0, 1)")
        if self.val_size + self.test_size >= 1:
            raise ValueError("val_size + test_size должно быть < 1")
        return self
