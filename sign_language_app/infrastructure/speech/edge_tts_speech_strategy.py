from __future__ import annotations

import os
import queue
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path

from sign_language_app.domain.ports import SpeechStrategy


DEFAULT_SINHALA_VOICE = "si-LK-ThiliniNeural"
DEFAULT_SINHALA_RATE = "+0%"

StatusCallback = Callable[[str], None]
Synthesizer = Callable[[str, str, str, Path], None]
Player = Callable[[Path, threading.Event], None]


def _default_synthesizer(
    text: str,
    voice: str,
    rate: str,
    output_path: Path,
) -> None:
    """Generate Sinhala neural speech through edge-tts.

    Imported lazily so the architecture can still be imported/tested on systems
    where optional TTS dependencies are not installed.
    """
    try:
        import edge_tts
    except Exception as exc:
        raise RuntimeError(
            "Sinhala speech requires the optional package 'edge-tts'."
        ) from exc

    communicator = edge_tts.Communicate(
        text=text,
        voice=voice,
        rate=rate,
    )
    communicator.save_sync(str(output_path))


def _default_player(path: Path, stop_event: threading.Event) -> None:
    """Play generated MP3 audio through pygame."""
    try:
        import pygame
    except Exception as exc:
        raise RuntimeError(
            "Sinhala speech playback requires the optional package 'pygame'."
        ) from exc

    mixer_started_here = not pygame.mixer.get_init()
    if mixer_started_here:
        pygame.mixer.init()

    try:
        pygame.mixer.music.load(str(path))
        pygame.mixer.music.play()

        while pygame.mixer.music.get_busy() and not stop_event.is_set():
            stop_event.wait(0.05)

        if stop_event.is_set():
            pygame.mixer.music.stop()

        try:
            pygame.mixer.music.unload()
        except Exception:
            pass
    finally:
        # A strategy instance owns playback for the application. The worker will
        # normally reuse the mixer, but stopping cleanly remains more important
        # than retaining a process-global audio resource.
        if stop_event.is_set() and pygame.mixer.get_init():
            try:
                pygame.mixer.quit()
            except Exception:
                pass


class EdgeTtsSpeechStrategy(SpeechStrategy):
    """Strategy Pattern implementation for Sinhala neural TTS.

    Responsibilities:
    - accept Sinhala text from the application/facade;
    - keep speech work off the UI/recognition threads;
    - use Microsoft Sinhala neural TTS via edge-tts;
    - play generated MP3 audio via pygame;
    - discard the oldest pending request when the small queue is full;
    - clean temporary MP3 files after use.

    This class has no Tkinter or ML dependencies.
    """

    def __init__(
        self,
        *,
        voice: str = DEFAULT_SINHALA_VOICE,
        rate: str = DEFAULT_SINHALA_RATE,
        queue_size: int = 6,
        synthesizer: Synthesizer | None = None,
        player: Player | None = None,
        status_callback: StatusCallback | None = None,
    ) -> None:
        if queue_size < 1:
            raise ValueError("queue_size must be at least 1.")

        self.voice = str(voice)
        self.rate = str(rate)
        self._queue: queue.Queue[str | None] = queue.Queue(maxsize=queue_size)
        self._stop_event = threading.Event()
        self._synthesizer = synthesizer or _default_synthesizer
        self._player = player or _default_player
        self._status_callback = status_callback
        self._last_text = ""
        self._last_error: str | None = None
        self._closed = False

        self._worker = threading.Thread(
            target=self._run_worker,
            name="SinhalaTTSStrategyWorker",
            daemon=True,
        )
        self._worker.start()
        self._set_status("Ready")

    @property
    def last_text(self) -> str:
        return self._last_text

    @property
    def last_error(self) -> str | None:
        return self._last_error

    @property
    def is_stopped(self) -> bool:
        return self._closed

    def speak(self, text: str) -> None:
        """Queue Sinhala text without blocking the caller."""
        if self._closed:
            return

        text = str(text or "").strip()
        if not text:
            return

        try:
            self._queue.put_nowait(text)
        except queue.Full:
            # Match the working v1.0.0 behaviour: keep speech current by dropping
            # the oldest pending request rather than blocking recognition/UI.
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except queue.Empty:
                pass

            try:
                self._queue.put_nowait(text)
            except queue.Full:
                # A concurrent worker may have changed the queue between calls.
                pass

    def stop(self) -> None:
        """Request worker shutdown; safe to call more than once."""
        if self._closed:
            return

        self._closed = True
        self._stop_event.set()

        try:
            self._queue.put_nowait(None)
        except queue.Full:
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                pass

        if (
            self._worker.is_alive()
            and threading.current_thread() is not self._worker
        ):
            self._worker.join(timeout=2.0)

        self._set_status("Stopped")

    def _set_status(self, status: str) -> None:
        callback = self._status_callback
        if callback is not None:
            try:
                callback(status)
            except Exception:
                # Presentation callbacks must never break the speech worker.
                pass

    def _run_worker(self) -> None:
        while not self._stop_event.is_set():
            try:
                text = self._queue.get(timeout=0.25)
            except queue.Empty:
                continue

            if text is None:
                self._queue.task_done()
                break

            temp_path: Path | None = None
            try:
                self._set_status("Speaking")

                fd, temp_name = tempfile.mkstemp(
                    prefix="ssl_tts_",
                    suffix=".mp3",
                )
                os.close(fd)
                temp_path = Path(temp_name)

                self._synthesizer(
                    text,
                    self.voice,
                    self.rate,
                    temp_path,
                )
                self._player(temp_path, self._stop_event)

                self._last_text = text
                self._last_error = None
                if not self._stop_event.is_set():
                    self._set_status("Ready")

            except Exception as exc:
                self._last_error = str(exc).strip() or exc.__class__.__name__
                self._set_status("Error")

            finally:
                if temp_path is not None:
                    try:
                        temp_path.unlink(missing_ok=True)
                    except Exception:
                        pass
                self._queue.task_done()
