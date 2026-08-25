from __future__ import annotations

from sign_language_app.application.event_bus import EventBus
from sign_language_app.application.recognition_facade import RecognitionFacade
from sign_language_app.application.recognition_service import RecognitionService
from sign_language_app.domain.ports import RecognitionEnginePort, SpeechStrategy


class ApplicationFactory:
    """Factory Pattern for composing a valid application runtime."""

    @staticmethod
    def create(
        engine: RecognitionEnginePort,
        speech: SpeechStrategy,
    ) -> RecognitionFacade:
        event_bus = EventBus()
        service = RecognitionService(engine)
        return RecognitionFacade(
            recognition_service=service,
            event_bus=event_bus,
            speech=speech,
        )
