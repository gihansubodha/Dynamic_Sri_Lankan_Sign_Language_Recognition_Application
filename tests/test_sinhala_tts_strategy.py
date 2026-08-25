from __future__ import annotations

import time
from pathlib import Path

from sign_language_app.infrastructure.speech.edge_tts_speech_strategy import (
    DEFAULT_SINHALA_RATE,
    DEFAULT_SINHALA_VOICE,
    EdgeTtsSpeechStrategy,
)


def wait_until(predicate, timeout: float = 1.0) -> bool:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def test_strategy_uses_existing_sinhala_voice_contract_without_network():
    synth_calls = []
    play_calls = []
    statuses = []

    def fake_synth(text: str, voice: str, rate: str, output_path: Path):
        synth_calls.append((text, voice, rate))
        output_path.write_bytes(b"fake-mp3")

    def fake_player(path: Path, stop_event):
        assert path.exists()
        play_calls.append(path.name)

    strategy = EdgeTtsSpeechStrategy(
        synthesizer=fake_synth,
        player=fake_player,
        status_callback=statuses.append,
    )

    strategy.speak("ස්තුතියි")

    assert wait_until(lambda: strategy.last_text == "ස්තුතියි")
    assert synth_calls == [
        ("ස්තුතියි", DEFAULT_SINHALA_VOICE, DEFAULT_SINHALA_RATE)
    ]
    assert play_calls
    assert "Speaking" in statuses
    assert "Ready" in statuses

    strategy.stop()
    assert strategy.is_stopped is True


def test_strategy_ignores_blank_text_and_stop_is_idempotent():
    synth_calls = []

    def fake_synth(text, voice, rate, output_path):
        synth_calls.append(text)

    def fake_player(path, stop_event):
        return None

    strategy = EdgeTtsSpeechStrategy(
        synthesizer=fake_synth,
        player=fake_player,
    )

    strategy.speak("")
    strategy.speak("   ")
    time.sleep(0.05)

    assert synth_calls == []

    strategy.stop()
    strategy.stop()
    assert strategy.is_stopped is True


def test_strategy_reports_backend_error_without_crashing_application():
    statuses = []

    def failing_synth(text, voice, rate, output_path):
        raise RuntimeError("offline test error")

    def fake_player(path, stop_event):
        raise AssertionError("player should not run after synthesis failure")

    strategy = EdgeTtsSpeechStrategy(
        synthesizer=failing_synth,
        player=fake_player,
        status_callback=statuses.append,
    )

    strategy.speak("කෑම")

    assert wait_until(lambda: strategy.last_error == "offline test error")
    assert "Error" in statuses

    strategy.stop()
