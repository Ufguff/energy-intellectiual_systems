"""Реестр версий модели и атомарное переключение активной версии."""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime
from pathlib import Path

import joblib

from energy.utils import ROOT, sha256


class UnknownVersion(KeyError):
    """Версии нет в реестре."""


class HashMismatch(ValueError):
    """Хеш файла модели не совпал с реестром."""


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


class Registry:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.RLock()
        self._data = json.loads(self.path.read_text(encoding="utf-8"))
        self._models: dict[str, object] = {}

    @property
    def active_version(self) -> str:
        with self._lock:
            return self._data["active"]

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "active": self._data["active"],
                "previous": self._data.get("previous"),
                "versions": [
                    {key: value for key, value in item.items()}
                    for item in self._data["versions"]
                ],
            }

    def active(self):
        """Версия, хеш и модель; модель кэшируется после первой загрузки."""
        with self._lock:
            entry = self._entry(self._data["active"])
            return entry["version"], entry["sha256"], self._load(entry)

    def promote(self, version: str, reason: str = "") -> dict:
        return self._switch(version, reason or "продвижение", "promote")

    def rollback(self, reason: str = "") -> dict:
        with self._lock:
            previous = self._data.get("previous")
            if not previous:
                raise UnknownVersion("rollback")
            return self._switch(previous, reason or "откат", "rollback")

    def _switch(self, version: str, reason: str, action: str) -> dict:
        with self._lock:
            entry = self._entry(version)
            model = self._load(entry)
            current = self._data["active"]
            if current == version:
                return self.snapshot()
            moment = now()
            for item in self._data["versions"]:
                if item["version"] == current:
                    item["status"] = "снята"
                    item["status_history"].append(
                        {
                            "status": "снята",
                            "at": moment,
                            "reason": f"заменена версией {version}",
                        }
                    )
                if item["version"] == version:
                    item["status"] = "рабочая"
                    item["status_history"].append(
                        {"status": "рабочая", "at": moment, "reason": reason}
                    )
            self._data["active"] = version
            self._data["previous"] = current
            self._data["history"].append(
                {
                    "at": moment,
                    "action": action,
                    "from": current,
                    "to": version,
                    "reason": reason,
                }
            )
            self._models[version] = model
            self._save()
            return self.snapshot()

    def _entry(self, version: str) -> dict:
        for item in self._data["versions"]:
            if item["version"] == version:
                return item
        raise UnknownVersion(version)

    def _load(self, entry: dict):
        version = entry["version"]
        if version in self._models:
            return self._models[version]
        path = ROOT / entry["path"]
        if not path.exists():
            raise HashMismatch(f"{version}: файл не найден: {path}")
        actual = sha256(path)
        if actual != entry["sha256"]:
            raise HashMismatch(
                f"{version}: ожидался {entry['sha256']}, получен {actual}"
            )
        model = joblib.load(path)
        self._models[version] = model
        return model

    def _save(self) -> None:
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(
            json.dumps(self._data, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp, self.path)
