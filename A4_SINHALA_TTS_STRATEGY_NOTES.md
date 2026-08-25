# A4 — Sinhala TTS Strategy

## Purpose

Extract Sinhala text-to-speech behind the existing `SpeechStrategy` port.

## Pattern

**Strategy Pattern**

The application/facade depends only on:

```python
SpeechStrategy.speak(text)
SpeechStrategy.stop()
```

Concrete implementations now include:

- `EdgeTtsSpeechStrategy` — Microsoft Sinhala neural TTS + pygame playback.
- `NullSpeechStrategy` — no-op implementation for tests/fallbacks.

## Preserved behaviour from working desktop v1.0.0

The concrete strategy keeps the already-used configuration:

- voice: `si-LK-ThiliniNeural`
- rate: `+0%`
- asynchronous worker thread
- bounded queue (default 6)
- drop-oldest pending speech when full
- temporary `ssl_tts_*.mp3` file
- edge-tts synthesis
- pygame playback
- temporary-file cleanup

## Architectural improvement

The speech implementation no longer needs to be a Tkinter responsibility.
Desktop and future web presentation layers can select a speech strategy without
changing recognition code.

## Frozen recognition contract

This step does NOT modify:

- `phase_6_end_user_app.py`
- Model v1
- Policy v1
- MediaPipe preprocessing
- sequence shape 64 × 258
- gate threshold 0.65
- inference stride 4
- 2-of-3 confirmation
- 8-frame pose-loss reset

## Testing

Tests inject fake synthesis/playback functions, so they require no internet,
audio device, edge-tts call or pygame playback.
