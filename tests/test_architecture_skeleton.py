from __future__ import annotations

from sign_language_app.application.event_bus import EventBus
from sign_language_app.application.recognition_facade import RecognitionFacade
from sign_language_app.application.recognition_service import RecognitionService
from sign_language_app.domain.events import ApplicationEvent
from sign_language_app.domain.ports import RecognitionEnginePort, SpeechStrategy


class FakeEngine(RecognitionEnginePort):
    def __init__(self) -> None:
        self.running = False
        self.camera_index = None

    def start(self, camera_index: int = 1) -> None:
        self.running = True
        self.camera_index = camera_index

    def stop(self) -> None:
        self.running = False

    def is_running(self) -> bool:
        return self.running


class FakeSpeech(SpeechStrategy):
    def __init__(self) -> None:
        self.spoken: list[str] = []

    def speak(self, text: str) -> None:
        self.spoken.append(text)

    def stop(self) -> None:
        return None


def test_facade_delegates_without_ml_dependencies() -> None:
    engine = FakeEngine()
    speech = FakeSpeech()
    bus = EventBus()
    facade = RecognitionFacade(RecognitionService(engine), bus, speech)

    facade.start_recognition(camera_index=1)
    assert engine.running is True
    assert engine.camera_index == 1

    facade.speak("ස්තුතියි")
    assert speech.spoken == ["ස්තුතියි"]

    facade.stop_recognition()
    assert engine.running is False


def test_event_bus_observer_contract() -> None:
    bus = EventBus()
    received = []

    def handler(event: ApplicationEvent) -> None:
        received.append(event)

    bus.subscribe("demo", handler)
    bus.publish(ApplicationEvent("demo", {"ok": True}))

    assert len(received) == 1
    assert received[0].payload == {"ok": True}
