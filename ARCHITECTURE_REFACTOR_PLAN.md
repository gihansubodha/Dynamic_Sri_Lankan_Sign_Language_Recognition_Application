# System Architecture Refactor v1

## Goal

Refactor the working desktop v1.0.0 system into a deliberate Advanced
Programming architecture without changing validated ML/serving behaviour.

## Architectural style

Layered / Clean-style architecture:

```text
Presentation
     ↓
Application (Facade + Services + EventBus)
     ↓
Domain (models + ports/contracts)
     ↑
Infrastructure (adapters/strategies)
```

## Explicit patterns

1. Facade — `RecognitionFacade`
2. Adapter — next step: `LegacyFrozenEngineAdapter`
3. Strategy — `SpeechStrategy`
4. Observer / Publish-Subscribe — `EventBus`
5. Factory — `ApplicationFactory`
6. Repository — `JsonLabelRepository`

## SOLID mapping

- SRP: presentation, orchestration, speech, labels and runtime adapters are separated.
- OCP: new desktop/web/speech adapters can be introduced without changing the frozen policy.
- LSP: alternative implementations satisfy the same ports.
- ISP: interfaces are small and role-specific.
- DIP: application services depend on ports, not on Tkinter/OpenCV/MediaPipe/PyTorch/edge-tts.

## Frozen behavioural contract

The refactor must not alter:

- 64 × 258 sequence shape;
- body-centred preprocessing;
- Compact Transformer Model v1;
- Random-Forest diagnostic serving gate;
- threshold 0.65;
- inference stride 4;
- 2-of-3 temporal confirmation;
- 8-frame pose-loss reset;
- SIGN / UNCERTAIN / NO_SIGN serving states.

## Migration sequence

1. Add architecture contracts and unit tests.
2. Wrap current frozen recognition engine in `LegacyFrozenEngineAdapter`.
3. Extract label mapping behind `LabelRepositoryPort`.
4. Extract TTS behind `SpeechStrategy`.
5. Migrate desktop UI to use `RecognitionFacade`.
6. Add behavioural regression tests.
7. Polish desktop UI.
8. Add public web presentation adapter.
9. Add one-click launcher and final system tests.

The original working desktop build remains recoverable from Git tag
`desktop-v1.0.0-working`.
