from __future__ import annotations

import json
from pathlib import Path

from sign_language_app.domain.ports import LabelRepositoryPort


class JsonLabelRepository(LabelRepositoryPort):
    """Repository/Adapter around the versioned UI label mapping JSON."""

    def __init__(self, mapping_path: str | Path) -> None:
        self._path = Path(mapping_path)
        data = json.loads(self._path.read_text(encoding="utf-8"))
        self._labels = data["labels"]

    def get_display_text(self, internal_label: str) -> tuple[str, str]:
        entry = self._labels[internal_label]
        return str(entry["english"]), str(entry["sinhala"])
