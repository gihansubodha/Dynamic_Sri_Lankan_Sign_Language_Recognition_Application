from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ApplicationEvent:
    """Base event used by the Observer / Publish-Subscribe mechanism."""

    name: str
    payload: Any = None


# Domain/application-facing events.
SIGN_DETECTED = "sign_detected"
STATE_CHANGED = "state_changed"
WARMUP_CHANGED = "warmup_changed"
FRAME_UPDATED = "frame_updated"

# Runtime lifecycle events translated from the validated legacy engine.
ENGINE_LOADING = "engine_loading"
ENGINE_VERIFIED = "engine_verified"
CAMERA_OPENED = "camera_opened"
ENGINE_STOPPED = "engine_stopped"
ERROR_OCCURRED = "error_occurred"
