from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional


class RecognitionState(str, Enum):
    """Public serving states exposed to presentation layers."""

    SIGN = "SIGN"
    UNCERTAIN = "UNCERTAIN"
    NO_SIGN = "NO_SIGN"


@dataclass(frozen=True)
class RecognitionResult:
    """Immutable application-facing recognition result."""

    state: RecognitionState
    internal_label: Optional[str] = None
    english_text: str = ""
    sinhala_text: str = ""
    confidence: Optional[float] = None
