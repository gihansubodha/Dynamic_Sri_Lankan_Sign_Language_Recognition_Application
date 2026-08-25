# A5 — Desktop Presentation through RecognitionFacade

## Goal

Create the first runnable desktop presentation that talks to the new application
architecture rather than directly managing the recognition engine, label JSON
and Sinhala TTS implementation.

## New runtime path

```text
ArchitectedDesktopApp
        ↓
RecognitionFacade
        ↓
RecognitionService
        ↓
RecognitionEnginePort
        ↑
LegacyFrozenEngineAdapter
        ↓
validated FrozenRecognitionEngineV1
        ↓
Model v1 + Policy v1
```

Display wording is resolved through:

```text
RecognitionFacade
    ↓
SignLabelService
    ↓
LabelRepositoryPort
    ↑
JsonLabelRepository
```

Speech is requested through:

```text
RecognitionFacade
    ↓
SpeechStrategy
    ↑
EdgeTtsSpeechStrategy
```

## Observer / thread boundary

The legacy engine and adapter run on worker threads. `DesktopEventBridge`
receives application events and the Tkinter UI polls those events on the Tk main
thread. Frame events are coalesced so presentation lag cannot accumulate.

## Safety decision

The validated file:

`ml_pipeline/src/inference/phase_6_end_user_app.py`

is NOT modified in A5.

Instead, a new architected desktop entry point is added:

```powershell
python -m sign_language_app.presentation.desktop.run_desktop
```

This allows side-by-side comparison with the known-working v1.0.0 application.

## Frozen behaviour unchanged

A5 does not modify Model v1, Policy v1, preprocessing, 64 × 258 input shape,
threshold 0.65, inference stride 4, temporal 2-of-3 confirmation, or 8-frame
pose-loss reset.

## Manual acceptance test

1. Run the architected desktop entry point.
2. Select camera 1.
3. Click Start.
4. Confirm camera opens and warm-up reaches 64/64.
5. Show several known signs.
6. Confirm Sinhala and English text.
7. Confirm recent-sign repetition counts.
8. Confirm automatic Sinhala TTS and the speaker button.
9. Click Stop.
10. Close the application cleanly.

Only after this side-by-side runtime test should A5 be committed.
