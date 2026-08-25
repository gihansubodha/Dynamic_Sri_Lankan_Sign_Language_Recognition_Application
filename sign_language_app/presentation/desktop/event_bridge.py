from __future__ import annotations

import queue
import threading
from typing import Iterable

from sign_language_app.domain.events import ApplicationEvent, FRAME_UPDATED


class DesktopEventBridge:
    """Thread-safe bridge from application events to the Tkinter main thread.

    Observer callbacks may run on recognition/adapter worker threads. Tkinter
    widgets must only be touched from the Tk main thread, so callbacks deposit
    events here and the desktop presentation polls them with ``root.after``.

    Frame events are coalesced: only the newest preview/state packet is retained,
    preventing UI lag without changing any recognition decision.
    """

    def __init__(self) -> None:
        self._events: queue.Queue[ApplicationEvent] = queue.Queue()
        self._frame_lock = threading.Lock()
        self._latest_frame: ApplicationEvent | None = None

    def push(self, event: ApplicationEvent) -> None:
        if event.name == FRAME_UPDATED:
            with self._frame_lock:
                self._latest_frame = event
            return
        self._events.put(event)

    def drain_events(self) -> list[ApplicationEvent]:
        drained: list[ApplicationEvent] = []
        while True:
            try:
                drained.append(self._events.get_nowait())
            except queue.Empty:
                return drained

    def take_latest_frame(self) -> ApplicationEvent | None:
        with self._frame_lock:
            event = self._latest_frame
            self._latest_frame = None
            return event
