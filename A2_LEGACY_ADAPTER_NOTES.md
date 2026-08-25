# A2 — Legacy Frozen Engine Adapter

This step implements the Adapter Pattern around the already validated
`FrozenRecognitionEngineV1`.

## What changes

- Adds `LegacyFrozenEngineAdapter`.
- Adds runtime event names used by the architecture.
- Extends `ApplicationFactory` so the EventBus can be injected into an engine
  adapter.
- Adds unit tests using a fake legacy engine.

## What does NOT change

`ml_pipeline/src/inference/phase_6_end_user_app.py` is not modified.

The adapter delegates to its existing `FrozenRecognitionEngineV1`, whose
constructor is:

```python
FrozenRecognitionEngineV1(
    camera_index,
    frame_queue,
    control_queue,
    stop_event,
)
```

The adapter translates the existing queue packets into `ApplicationEvent`
objects. It does not reimplement:

- MediaPipe extraction;
- 64 × 258 preprocessing;
- Transformer inference;
- RF serving-gate calculation;
- threshold 0.65;
- inference stride 4;
- 2-of-3 temporal confirmation;
- 8-frame pose-loss reset.

## Test first

```powershell
python -m pytest .\tests\test_architecture_skeleton.py .\tests\test_legacy_frozen_engine_adapter.py -v
```

These tests use fake dependencies and do not open the camera or load the ML
model.
