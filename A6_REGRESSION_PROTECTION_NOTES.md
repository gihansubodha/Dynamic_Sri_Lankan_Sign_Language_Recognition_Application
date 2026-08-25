# A6 — Behavioural and Frozen-Contract Regression Protection

## Purpose

A1–A5 changed the software structure while deliberately preserving the already
validated recognition system. A6 creates an executable regression barrier before
UI polish, web delivery and packaging.

## What is protected

The installer records SHA-256 hashes for the critical validated artifacts that
exist in this project, including:

- the frozen Transformer Model v1 checkpoint and manifest;
- the frozen model label contract;
- the frozen serving Policy v1 contracts and RF gate;
- the integrated Phase 5E.1 frozen live-serving source;
- the known-working legacy Phase 6 desktop source;
- the verified Sinhala/English UI mapping.

The committed snapshot is:

`tests/contracts/frozen_contract_baseline.json`

Future accidental modifications will fail the regression suite.

## Documented serving contract

The baseline also records the already validated serving contract:

- sequence length: 64
- feature size: 258
- classes: 20
- diagnostic gate features: 28
- RF gate threshold: 0.65
- inference stride: 4 accepted pose frames
- temporal window: 3
- persistence: 0.60 (2 of 3)
- pose-loss reset: 8 consecutive frames

These values are documented only; A6 does not tune or alter them.

## Architecture-boundary tests

The desktop presentation is prevented from directly importing:

- PyTorch
- MediaPipe
- joblib
- edge-tts
- pygame
- legacy `ml_pipeline` application code

Infrastructure wiring remains in the composition root.

## Public-behaviour regression

A fake-engine/fake-repository/fake-speech integration test verifies that the
Facade still preserves:

- camera selection;
- start/stop behaviour;
- internal-label to English/Sinhala resolution;
- Sinhala speech delegation.

## Safety

A6 adds tests and documentation only. It does not modify recognition code,
desktop code, Model v1, Policy v1, labels or TTS implementation.
