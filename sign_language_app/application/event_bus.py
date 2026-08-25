from __future__ import annotations

from collections import defaultdict
from threading import RLock

from sign_language_app.domain.events import ApplicationEvent
from sign_language_app.domain.ports import EventHandler, EventPublisherPort


class EventBus(EventPublisherPort):
    """Thread-safe Observer / Publish-Subscribe implementation."""

    def __init__(self) -> None:
        self._handlers: dict[str, list[EventHandler]] = defaultdict(list)
        self._lock = RLock()

    def subscribe(self, event_name: str, handler: EventHandler) -> None:
        with self._lock:
            if handler not in self._handlers[event_name]:
                self._handlers[event_name].append(handler)

    def unsubscribe(self, event_name: str, handler: EventHandler) -> None:
        with self._lock:
            handlers = self._handlers.get(event_name, [])
            if handler in handlers:
                handlers.remove(handler)

    def publish(self, event: ApplicationEvent) -> None:
        with self._lock:
            handlers = tuple(self._handlers.get(event.name, ()))
        for handler in handlers:
            handler(event)
