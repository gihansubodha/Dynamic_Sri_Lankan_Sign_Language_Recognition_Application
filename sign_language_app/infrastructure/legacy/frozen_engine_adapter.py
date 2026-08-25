from __future__ import annotations

import importlib.util
import queue
import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

from sign_language_app.domain.events import (
    ApplicationEvent,
    CAMERA_OPENED,
    ENGINE_LOADING,
    ENGINE_STOPPED,
    ENGINE_VERIFIED,
    ERROR_OCCURRED,
    FRAME_UPDATED,
    SIGN_DETECTED,
    STATE_CHANGED,
    WARMUP_CHANGED,
)
from sign_language_app.domain.ports import EventPublisherPort, RecognitionEnginePort


LegacyEngineFactory = Callable[..., Any]


class LegacyFrozenEngineAdapter(RecognitionEnginePort):
    """Adapter Pattern around the validated Phase 6 frozen recognition engine.

    The adapter does NOT reimplement recognition logic. It delegates to the
    existing ``FrozenRecognitionEngineV1`` and translates its queue-based output
    into application events.

    Frozen Model v1 / Policy v1 behaviour therefore remains in the already
    validated implementation while the new application architecture depends only
    on ``RecognitionEnginePort``.
    """

    def __init__(
        self,
        event_bus: EventPublisherPort,
        engine_factory: LegacyEngineFactory | None = None,
    ) -> None:
        self._events = event_bus
        self._engine_factory = engine_factory

        self._frame_queue: queue.Queue = queue.Queue(maxsize=1)
        self._control_queue: queue.Queue = queue.Queue()
        self._stop_event: threading.Event | None = None

        self._engine: Any = None
        self._engine_thread: threading.Thread | None = None
        self._dispatcher_thread: threading.Thread | None = None

        self._lock = threading.RLock()
        self._previous_state: str | None = None
        self._previous_sign: str | None = None

    # ------------------------------------------------------------------ Port
    def start(self, camera_index: int = 1) -> None:
        with self._lock:
            if self.is_running():
                return

            self._drain_queue(self._frame_queue)
            self._drain_queue(self._control_queue)

            self._stop_event = threading.Event()
            factory = self._engine_factory or self._load_default_engine_factory()

            self._engine = factory(
                camera_index=int(camera_index),
                frame_queue=self._frame_queue,
                control_queue=self._control_queue,
                stop_event=self._stop_event,
            )

            self._engine_thread = threading.Thread(
                target=self._engine.run,
                name="FrozenRecognitionEngineV1",
                daemon=True,
            )
            self._dispatcher_thread = threading.Thread(
                target=self._dispatch_loop,
                name="LegacyFrozenEngineEventAdapter",
                daemon=True,
            )

            self._previous_state = None
            self._previous_sign = None

            self._engine_thread.start()
            self._dispatcher_thread.start()

    def stop(self) -> None:
        with self._lock:
            if self._stop_event is not None:
                self._stop_event.set()

    def is_running(self) -> bool:
        thread = self._engine_thread
        return bool(thread is not None and thread.is_alive())

    # ----------------------------------------------------------- legacy load
    @staticmethod
    def _project_root() -> Path:
        # .../Codes/sign_language_app/infrastructure/legacy/this_file.py
        return Path(__file__).resolve().parents[3]

    @classmethod
    def _legacy_phase6_path(cls) -> Path:
        return (
            cls._project_root()
            / "ml_pipeline"
            / "src"
            / "inference"
            / "phase_6_end_user_app.py"
        )

    @classmethod
    def _load_legacy_module(cls) -> ModuleType:
        path = cls._legacy_phase6_path()
        if not path.exists():
            raise FileNotFoundError(
                "Validated Phase 6 application source was not found at: "
                f"{path}"
            )

        spec = importlib.util.spec_from_file_location(
            "ssl_validated_phase6_legacy_runtime",
            path,
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load validated Phase 6 source: {path}")

        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    @classmethod
    def _load_default_engine_factory(cls) -> LegacyEngineFactory:
        module = cls._load_legacy_module()
        factory = getattr(module, "FrozenRecognitionEngineV1", None)
        if factory is None:
            raise AttributeError(
                "Validated Phase 6 source has no FrozenRecognitionEngineV1."
            )
        return factory

    # ------------------------------------------------------------ translation
    @staticmethod
    def _drain_queue(q: queue.Queue) -> None:
        try:
            while True:
                q.get_nowait()
        except queue.Empty:
            return

    def _dispatch_loop(self) -> None:
        """Translate legacy queue packets into architecture-level events."""
        try:
            while True:
                self._dispatch_control_events()
                self._dispatch_latest_frame()

                thread_alive = bool(
                    self._engine_thread is not None
                    and self._engine_thread.is_alive()
                )

                if not thread_alive:
                    # Final drain after the engine exits.
                    self._dispatch_control_events()
                    self._dispatch_latest_frame()
                    break

                time.sleep(0.01)

        except BaseException as exc:
            self._events.publish(
                ApplicationEvent(
                    ERROR_OCCURRED,
                    {
                        "message": str(exc).strip() or exc.__class__.__name__,
                        "source": "LegacyFrozenEngineAdapter",
                    },
                )
            )

    def _dispatch_control_events(self) -> None:
        while True:
            try:
                packet = self._control_queue.get_nowait()
            except queue.Empty:
                return

            legacy_type = str(packet.get("type", ""))
            payload = dict(packet)

            event_name = {
                "loading": ENGINE_LOADING,
                "verified": ENGINE_VERIFIED,
                "camera_opened": CAMERA_OPENED,
                "stopped": ENGINE_STOPPED,
                "error": ERROR_OCCURRED,
            }.get(legacy_type)

            if event_name is not None:
                self._events.publish(ApplicationEvent(event_name, payload))

    def _dispatch_latest_frame(self) -> None:
        latest = None
        while True:
            try:
                latest = self._frame_queue.get_nowait()
            except queue.Empty:
                break

        if latest is None:
            return

        # Preserve the complete validated frame packet for presentation adapters.
        self._events.publish(ApplicationEvent(FRAME_UPDATED, latest))

        state = str(latest.get("serving_state", "NO_SIGN"))
        sign = str(latest.get("emitted_sign", "") or "")

        if state != self._previous_state:
            self._events.publish(
                ApplicationEvent(
                    STATE_CHANGED,
                    {
                        "state": state,
                        "previous_state": self._previous_state,
                    },
                )
            )

        buffer_frames = int(latest.get("buffer_frames", 0) or 0)
        warmup_done = bool(latest.get("warmup_done", False))
        pose_present = bool(latest.get("pose_present", False))
        self._events.publish(
            ApplicationEvent(
                WARMUP_CHANGED,
                {
                    "buffer_frames": buffer_frames,
                    "warmup_done": warmup_done,
                    "pose_present": pose_present,
                },
            )
        )

        # A sign event occurs on transition into SIGN or when the confirmed
        # internal label changes. This mirrors the existing UI history logic and
        # avoids treating every repeated frame as a new sign.
        new_sign_event = (
            state == "SIGN"
            and bool(sign)
            and (
                self._previous_state != "SIGN"
                or self._previous_sign != sign
            )
        )
        if new_sign_event:
            self._events.publish(
                ApplicationEvent(
                    SIGN_DETECTED,
                    {"internal_label": sign},
                )
            )

        self._previous_state = state
        self._previous_sign = sign
