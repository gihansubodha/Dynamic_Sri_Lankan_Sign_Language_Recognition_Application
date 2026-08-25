from __future__ import annotations

from sign_language_app.domain.events import (
    ApplicationEvent,
    ENGINE_VERIFIED,
    FRAME_UPDATED,
)
from sign_language_app.presentation.desktop.composition import (
    build_desktop_facade,
)
from sign_language_app.presentation.desktop.event_bridge import (
    DesktopEventBridge,
)


def test_desktop_event_bridge_coalesces_frames_without_losing_control_events():
    bridge = DesktopEventBridge()

    bridge.push(ApplicationEvent(ENGINE_VERIFIED, {"ok": True}))
    bridge.push(ApplicationEvent(FRAME_UPDATED, {"frame": 1}))
    bridge.push(ApplicationEvent(FRAME_UPDATED, {"frame": 2}))

    events = bridge.drain_events()
    latest = bridge.take_latest_frame()

    assert [event.name for event in events] == [ENGINE_VERIFIED]
    assert latest is not None
    assert latest.payload == {"frame": 2}
    assert bridge.take_latest_frame() is None


def test_desktop_composition_uses_facade_and_repository_without_starting_ml():
    facade = build_desktop_facade(speech_enabled=False)

    # Composition does not import/start the validated ML engine until Start.
    assert facade.is_running() is False

    result = facade.resolve_sign("How_much")
    assert result.english_text == "How much?"
    assert result.sinhala_text == "කීයක්ද?"

    facade.shutdown()
