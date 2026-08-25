# Dynamic Sinhala Sign Language Recognition

BSc Software Engineering project implementing an auditable desktop application for **isolated dynamic Sinhala Sign Language recognition**.

## Current application

- live webcam / Camo input
- 20 supported isolated Sinhala signs
- Sinhala and English text output
- Sinhala text-to-speech
- `SIGN`, `UNCERTAIN`, and `NO SIGN` states
- camera selection, Start / Stop / Clear
- bilingual Help
- optional technical diagnostics

## Recognition pipeline

```text
Camera
  ↓
MediaPipe Holistic
  ↓
64 × 258 body-centred pose + both-hand sequence
  ↓
Compact Transformer Model v1
  ↓
28-feature Random Forest serving gate
  ↓
Temporal confirmation
  ↓
SIGN / UNCERTAIN / NO SIGN
```

## Dataset v1

- 20 classes
- 1,000 personally collected videos
- 600 TRAIN / 200 VALIDATION / 200 TEST
- balanced at 50 videos per sign

Raw participant videos are intentionally **not included in this repository**.

## Final offline evaluation

- TEST accuracy: **86.50%**
- TEST macro F1: **86.41%**

This remains a **single-signer, isolated-sign research prototype** and is not evidence of signer-independent or continuous sign-language recognition.

## Live serving

Policy v1 includes:

- diagnostic Random Forest gate
- gate threshold `0.65`
- 2-of-3 temporal confirmation
- 8-frame pose-loss reset

Policy v2 is future work and requires new calibration and untouched holdout data.

## Repository policy

Include source code, configs, label mappings, tests, curated documentation, and frozen model/policy artifacts only where file-size limits permit.

Do **not** publish raw signer videos, CAL-DEV/CAL-HOLDOUT videos, virtual environments, secrets, or local user logs.

## Version

Current end-user application: **v1.0.0**
