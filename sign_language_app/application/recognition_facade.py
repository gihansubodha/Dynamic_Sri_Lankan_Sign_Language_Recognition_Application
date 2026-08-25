from __future__ import annotations

from sign_language_app.application.recognition_service import RecognitionService
from sign_language_app.application.sign_label_service import SignLabelService
from sign_language_app.domain.models import RecognitionResult
from sign_language_app.domain.ports import EventHandler, EventPublisherPort, SpeechStrategy


class RecognitionFacade:
    """Facade Pattern for desktop and future web presentation layers.

    Presentation code uses this compact API rather than directly depending on
    MediaPipe, PyTorch, joblib, queue internals, label JSON parsing or TTS
    implementations.
    """

    def __init__(
        self,
        recognition_service: RecognitionService,
        event_bus: EventPublisherPort,
        speech: SpeechStrategy,
        label_service: SignLabelService | None = None,
    ) -> None:
        self._recognition = recognition_service
        self._events = event_bus
        self._speech = speech
        self._labels = label_service

    def start_recognition(self, camera_index: int = 1) -> None:
        self._recognition.start(camera_index)

    def stop_recognition(self) -> None:
        self._recognition.stop()

    def is_running(self) -> bool:
        return self._recognition.is_running()

    def resolve_sign(self, internal_label: str) -> RecognitionResult:
        """Resolve a frozen internal label to English/Sinhala presentation text."""
        if self._labels is None:
            raise RuntimeError("No label repository has been configured.")
        return self._labels.resolve(internal_label)

    def get_display_text(self, internal_label: str) -> tuple[str, str]:
        if self._labels is None:
            raise RuntimeError("No label repository has been configured.")
        return self._labels.get_display_text(internal_label)

    def speak(self, sinhala_text: str) -> None:
        text = sinhala_text.strip()
        if text:
            self._speech.speak(text)

    def subscribe(self, event_name: str, handler: EventHandler) -> None:
        self._events.subscribe(event_name, handler)

    def unsubscribe(self, event_name: str, handler: EventHandler) -> None:
        self._events.unsubscribe(event_name, handler)

    def shutdown(self) -> None:
        self._recognition.stop()
        self._speech.stop()
