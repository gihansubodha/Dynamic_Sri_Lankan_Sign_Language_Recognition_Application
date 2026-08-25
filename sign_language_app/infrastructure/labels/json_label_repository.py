from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sign_language_app.domain.ports import LabelRepositoryPort


class JsonLabelRepository(LabelRepositoryPort):
    """Repository/Adapter around the versioned English/Sinhala UI mapping.

    This repository validates UI mapping structure only. It does not alter,
    reorder or reinterpret the frozen Model v1 internal class labels.
    """

    def __init__(self, mapping_path: str | Path) -> None:
        self._path = Path(mapping_path)
        if not self._path.exists():
            raise FileNotFoundError(f"Label mapping not found: {self._path}")

        data: Any = json.loads(self._path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Label mapping root must be a JSON object.")

        order = data.get("internal_label_order")
        labels = data.get("labels")

        if not isinstance(order, list) or not order:
            raise ValueError("internal_label_order must be a non-empty list.")
        if len(order) != len(set(order)):
            raise ValueError("internal_label_order contains duplicate labels.")
        if not isinstance(labels, dict):
            raise ValueError("labels must be a JSON object.")
        if set(order) != set(labels):
            raise ValueError(
                "labels keys must exactly match internal_label_order."
            )

        for internal_label in order:
            entry = labels.get(internal_label)
            if not isinstance(entry, dict):
                raise ValueError(
                    f"Mapping for {internal_label!r} must be an object."
                )
            english = entry.get("english")
            sinhala = entry.get("sinhala")
            if not isinstance(english, str) or not english.strip():
                raise ValueError(
                    f"English display text is missing for {internal_label!r}."
                )
            if not isinstance(sinhala, str) or not sinhala.strip():
                raise ValueError(
                    f"Sinhala display text is missing for {internal_label!r}."
                )

        self._data = data
        self._order = tuple(str(x) for x in order)
        self._labels = labels

    @property
    def internal_label_order(self) -> tuple[str, ...]:
        return self._order

    @property
    def mapping_version(self) -> str:
        return str(self._data.get("mapping_version", ""))

    @property
    def path(self) -> Path:
        return self._path

    def get_display_text(self, internal_label: str) -> tuple[str, str]:
        try:
            entry = self._labels[internal_label]
        except KeyError as exc:
            raise KeyError(
                f"Unknown frozen internal label: {internal_label!r}"
            ) from exc
        return str(entry["english"]), str(entry["sinhala"])
