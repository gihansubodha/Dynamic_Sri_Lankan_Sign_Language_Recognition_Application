from __future__ import annotations

from sign_language_app.bootstrap.application_factory import ApplicationFactory
from sign_language_app.domain.ports import (
    LabelRepositoryPort,
    RecognitionEnginePort,
    SpeechStrategy,
)


class FakeEngine(RecognitionEnginePort):
    def __init__(self) -> None:
        self.started_with = None
        self.running = False
        self.stop_calls = 0

    def start(self, camera_index: int = 1) -> None:
        self.started_with = camera_index
        self.running = True

    def stop(self) -> None:
        self.stop_calls += 1
        self.running = False

    def is_running(self) -> bool:
        return self.running


class FakeSpeech(SpeechStrategy):
    def __init__(self) -> None:
        self.spoken: list[str] = []
        self.stop_calls = 0

    def speak(self, text: str) -> None:
        self.spoken.append(text)

    def stop(self) -> None:
        self.stop_calls += 1


class FakeLabels(LabelRepositoryPort):
    def get_display_text(self, internal_label: str) -> tuple[str, str]:
        mapping = {
            "Food": ("Food", "කෑම"),
            "How_many": ("How many?", "කොපමණද?"),
            "How_much": ("How much?", "කීයක්ද?"),
        }
        return mapping[internal_label]


def test_facade_preserves_camera_control_label_and_speech_behavior():
    engine = FakeEngine()
    speech = FakeSpeech()
    labels = FakeLabels()

    facade = ApplicationFactory.create(
        engine=engine,
        speech=speech,
        label_repository=labels,
    )

    facade.start_recognition(1)
    assert engine.started_with == 1
    assert facade.is_running() is True

    result = facade.resolve_sign("How_much")
    assert result.internal_label == "How_much"
    assert result.english_text == "How much?"
    assert result.sinhala_text == "කීයක්ද?"

    facade.speak(result.sinhala_text)
    assert speech.spoken == ["කීයක්ද?"]

    facade.stop_recognition()
    assert facade.is_running() is False
    assert engine.stop_calls == 1

    facade.shutdown()
    assert speech.stop_calls == 1
