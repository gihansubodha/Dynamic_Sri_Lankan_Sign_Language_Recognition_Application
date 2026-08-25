from __future__ import annotations

from sign_language_app.domain.ports import RecognitionEnginePort


class RecognitionService:
    """Application service for recognition use-cases."""

    def __init__(self, engine: RecognitionEnginePort) -> None:
        self._engine = engine

    def start(self, camera_index: int = 1) -> None:
        self._engine.start(camera_index=camera_index)

    def stop(self) -> None:
        self._engine.stop()

    def is_running(self) -> bool:
        return self._engine.is_running()
