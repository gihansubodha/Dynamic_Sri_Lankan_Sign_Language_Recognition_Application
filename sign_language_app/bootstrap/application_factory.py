from __future__ import annotations

from collections.abc import Callable

from sign_language_app.application.event_bus import EventBus
from sign_language_app.application.recognition_facade import RecognitionFacade
from sign_language_app.application.recognition_service import RecognitionService
from sign_language_app.application.sign_label_service import SignLabelService
from sign_language_app.domain.ports import (
    EventPublisherPort,
    LabelRepositoryPort,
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
        label_repository: LabelRepositoryPort | None = None,
    ) -> RecognitionFacade:
        """Compose a facade around an already-constructed engine."""
        event_bus = EventBus()
        service = RecognitionService(engine)
        label_service = (
            SignLabelService(label_repository)
            if label_repository is not None
            else None
        )
        return RecognitionFacade(
            recognition_service=service,
            event_bus=event_bus,
            speech=speech,
            label_service=label_service,
        )

    @staticmethod
    def create_from_engine_factory(
        engine_factory: EngineFactory,
        speech: SpeechStrategy,
        label_repository: LabelRepositoryPort | None = None,
    ) -> RecognitionFacade:
        """Create the EventBus first, then inject it into the engine adapter."""
        event_bus = EventBus()
        engine = engine_factory(event_bus)
        service = RecognitionService(engine)
        label_service = (
            SignLabelService(label_repository)
            if label_repository is not None
            else None
        )
        return RecognitionFacade(
            recognition_service=service,
            event_bus=event_bus,
            speech=speech,
            label_service=label_service,
        )
