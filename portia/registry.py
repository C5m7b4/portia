"""Load, validate, and persist ``models.yaml``."""

from __future__ import annotations

import threading
from pathlib import Path

import yaml

from portia.schemas import ModelEntry, RegistryFile


class Registry:
    """Thread-safe in-memory view of ``models.yaml`` with save-back."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.RLock()
        self._data: RegistryFile = RegistryFile()
        self.reload()

    def reload(self) -> None:
        with self._lock:
            if not self.path.exists():
                self._data = RegistryFile()
                return
            raw = yaml.safe_load(self.path.read_text(encoding="utf-8")) or {}
            self._data = RegistryFile.model_validate(raw)

    @property
    def data(self) -> RegistryFile:
        with self._lock:
            return self._data

    def list_models(self) -> list[ModelEntry]:
        with self._lock:
            return list(self._data.models)

    def get(self, name: str) -> ModelEntry:
        with self._lock:
            for m in self._data.models:
                if m.name == name:
                    return m
        raise KeyError(name)

    def upsert(self, entry: ModelEntry) -> ModelEntry:
        with self._lock:
            for i, m in enumerate(self._data.models):
                if m.name == entry.name:
                    self._data.models[i] = entry
                    self._save_locked()
                    return entry
            self._data.models.append(entry)
            self._save_locked()
            return entry

    def remove(self, name: str) -> None:
        with self._lock:
            before = len(self._data.models)
            self._data.models = [m for m in self._data.models if m.name != name]
            if len(self._data.models) == before:
                raise KeyError(name)
            self._save_locked()

    def _save_locked(self) -> None:
        payload = self._data.model_dump(mode="json", exclude_none=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(
            yaml.safe_dump(payload, sort_keys=False, default_flow_style=False),
            encoding="utf-8",
        )
        tmp.replace(self.path)
