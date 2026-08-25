from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ApplicationEvent:
    """Base event used by the Observer / Publish-Subscribe mechanism."""

    name: str
    payload: Any = None


SIGN_DETECTED = "sign_detected"
STATE_CHANGED = "state_changed"
WARMUP_CHANGED = "warmup_changed"
CAMERA_CHANGED = "camera_changed"
ERROR_OCCURRED = "error_occurred"
