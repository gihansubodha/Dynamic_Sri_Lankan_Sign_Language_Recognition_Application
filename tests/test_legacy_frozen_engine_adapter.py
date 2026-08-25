from __future__ import annotations

import threading
import time

from sign_language_app.application.event_bus import EventBus
from sign_language_app.domain.events import (
    CAMERA_OPENED,
    ENGINE_STOPPED,
    ENGINE_VERIFIED,
    FRAME_UPDATED,
    SIGN_DETECTED,
    STATE_CHANGED,
)
from sign_language_app.infrastructure.legacy.frozen_engine_adapter import (
    LegacyFrozenEngineAdapter,
)


class FakeLegacyEngine:
    """Small queue-compatible stand-in for FrozenRecognitionEngineV1."""

    def __init__(
        self,
        camera_index,
        frame_queue,
        control_queue,
        stop_event,
    ):
        self.camera_index = camera_index
        self.frame_queue = frame_queue
        self.control_queue = control_queue
        self.stop_event = stop_event

    def run(self):
        self.control_queue.put(
            {
                "type": "verified",
                "device": "TEST",
                "gate_threshold": 0.65,
                "inference_stride": 4,
            }
        )
        self.control_queue.put(
            {
                "type": "camera_opened",
                "camera_index": self.camera_index,
                "backend": "FAKE",
            }
        )
        self.frame_queue.put(
            {
                "frame_bgr": "fake-frame",
                "serving_state": "SIGN",
                "emitted_sign": "Thank_you",
                "pose_present": True,
                "buffer_frames": 64,
                "warmup_done": True,
            }
        )

        # Remain alive briefly so is_running() can be observed.
        self.stop_event.wait(timeout=0.15)
        self.control_queue.put({"type": "stopped"})


def wait_until(predicate, timeout=1.0):
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def test_adapter_translates_legacy_engine_events_without_ml():
    bus = EventBus()
    received = []

    for name in (
        ENGINE_VERIFIED,
        CAMERA_OPENED,
        FRAME_UPDATED,
        STATE_CHANGED,
        SIGN_DETECTED,
        ENGINE_STOPPED,
    ):
        bus.subscribe(name, lambda event, n=name: received.append((n, event)))

    adapter = LegacyFrozenEngineAdapter(
        event_bus=bus,
        engine_factory=FakeLegacyEngine,
    )

    adapter.start(camera_index=1)

    assert wait_until(
        lambda: any(name == SIGN_DETECTED for name, _ in received)
    )

    sign_events = [
        event
        for name, event in received
        if name == SIGN_DETECTED
    ]
    assert len(sign_events) == 1
    assert sign_events[0].payload["internal_label"] == "Thank_you"

    frame_events = [
        event
        for name, event in received
        if name == FRAME_UPDATED
    ]
    assert frame_events
    assert frame_events[-1].payload["serving_state"] == "SIGN"

    adapter.stop()
    assert wait_until(
        lambda: any(name == ENGINE_STOPPED for name, _ in received)
    )


def test_adapter_stop_is_safe_when_not_started():
    bus = EventBus()
    adapter = LegacyFrozenEngineAdapter(
        event_bus=bus,
        engine_factory=FakeLegacyEngine,
    )
    adapter.stop()
    assert adapter.is_running() is False
