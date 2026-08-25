# A3 — Sinhala Label Repository Integration

## Purpose

Move English/Sinhala display wording behind an explicit Repository abstraction
so the frozen recognition engine continues to emit only stable internal class
labels.

## Pattern

**Repository Pattern**

- `LabelRepositoryPort` is the application/domain-facing abstraction.
- `JsonLabelRepository` is the infrastructure implementation.
- `SignLabelService` converts an internal label into an immutable
  `RecognitionResult`.
- `RecognitionFacade` exposes label resolution to desktop/web presentation
  layers.

## Why this is useful

The Transformer and Policy v1 remain independent of user-interface wording.
A future desktop/web UI can use the same internal model result and retrieve the
same verified Sinhala/English text through the repository.

## Frozen behaviour unchanged

This step does not modify:

- `phase_6_end_user_app.py`;
- Model v1 weights;
- Policy v1;
- 64 × 258 preprocessing;
- threshold 0.65;
- stride 4;
- temporal 2-of-3 confirmation;
- 8-frame pose-loss reset.

## Tests

The A3 tests load the existing project mapping and specifically verify the
user-confirmed mappings:

- Food → කෑම
- How many? → කොපමණද?
- How much? → කීයක්ද?
