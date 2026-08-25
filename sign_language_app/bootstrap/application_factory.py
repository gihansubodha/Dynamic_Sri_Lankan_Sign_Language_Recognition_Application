from __future__ import annotations

from collections.abc import Callable

from sign_language_app.application.event_bus import EventBus
from sign_language_app.application.recognition_facade import RecognitionFacade
from sign_language_app.application.recognition_service import RecognitionService
from sign_language_app.domain.ports import (
    EventPublisherPort,
    RecognitionEnginePort,
    SpeechStrategy,
)


EngineFactory = Callable[[EventPublisherPort], RecognitionEnginePort]


class ApplicationFactory:
    """Factory Pattern for composing a valid application runtime."""

    @staticmethod
    def create(
        engine: RecognitionEnginePort,
        speech: SpeechStrategy,
    ) -> RecognitionFacade:
        """Compose a facade around an already-constructed engine.

        Retained for simple unit tests and alternative compositions.
        """
        event_bus = EventBus()
        service = RecognitionService(engine)
        return RecognitionFacade(
            recognition_service=service,
            event_bus=event_bus,
            speech=speech,
        )

    @staticmethod
    def create_from_engine_factory(
        engine_factory: EngineFactory,
        speech: SpeechStrategy,
    ) -> RecognitionFacade:
        """Create the EventBus first, then inject it into the engine adapter.

        This lets the Adapter publish translated legacy events to the same
        Observer/EventBus that the presentation layer subscribes to.
        """
        event_bus = EventBus()
        engine = engine_factory(event_bus)
        service = RecognitionService(engine)
        return RecognitionFacade(
            recognition_service=service,
            event_bus=event_bus,
            speech=speech,
        )
