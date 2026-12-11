"""Схемы запроса и ответа сервиса ЛР6 для варианта 29."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class PredictRequest(BaseModel):
    """Одна строка признаков; границы взяты из реального датасета."""

    model_config = ConfigDict(extra="forbid")

    compactness: float = Field(ge=0.62, le=0.98)
    surface_area: float = Field(ge=514.5, le=808.5)
    wall_area: float = Field(ge=245.0, le=416.5)
    roof_area: float = Field(ge=110.25, le=220.5)
    height: float = Field(ge=3.5, le=7.0)
    orientation: Literal[2, 3, 4, 5]
    glazing_area: float = Field(ge=0.0, le=0.4)
    glazing_dist: int = Field(ge=0, le=5)


class PredictResponse(BaseModel):
    heating_load: float
    cooling_load: float
    model_version: str
    model_sha256: str


class PromoteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: str
    reason: str = ""
