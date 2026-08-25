# Legacy Frozen Engine Adapter

Do not modify the validated `FrozenRecognitionEngineV1` yet.

The next architecture step adds a `LegacyFrozenEngineAdapter` here that
implements `RecognitionEnginePort` and delegates to the existing frozen
recognition engine. This preserves the validated runtime while presentation and
application layers are migrated around it.
