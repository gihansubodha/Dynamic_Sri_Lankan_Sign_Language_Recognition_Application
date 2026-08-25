from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable

from .events import ApplicationEvent


EventHandler = Callable[[ApplicationEvent], None]


class RecognitionEnginePort(ABC):
    """Abstraction implemented by the frozen recognition-engine adapter."""

    @abstractmethod
    def start(self, camera_index: int = 1) -> None:
        raise NotImplementedError

    @abstractmethod
    def stop(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def is_running(self) -> bool:
        raise NotImplementedError


class SpeechStrategy(ABC):
    """Strategy interface for speech output."""

    @abstractmethod
    def speak(self, text: str) -> None:
        raise NotImplementedError

    @abstractmethod
    def stop(self) -> None:
        raise NotImplementedError


class EventPublisherPort(ABC):
    """Observer / Publish-Subscribe contract."""

    @abstractmethod
    def subscribe(self, event_name: str, handler: EventHandler) -> None:
        raise NotImplementedError

    @abstractmethod
    def unsubscribe(self, event_name: str, handler: EventHandler) -> None:
        raise NotImplementedError

    @abstractmethod
    def publish(self, event: ApplicationEvent) -> None:
        raise NotImplementedError


class LabelRepositoryPort(ABC):
    """Repository abstraction for English/Sinhala UI label mappings."""

    @abstractmethod
    def get_display_text(self, internal_label: str) -> tuple[str, str]:
        """Return (English text, Sinhala text)."""
        raise NotImplementedError
