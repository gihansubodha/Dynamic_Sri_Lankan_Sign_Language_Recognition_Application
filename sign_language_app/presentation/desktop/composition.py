from __future__ import annotations

from pathlib import Path

from sign_language_app.application.recognition_facade import RecognitionFacade
from sign_language_app.bootstrap.application_factory import ApplicationFactory
from sign_language_app.infrastructure.labels.json_label_repository import (
    JsonLabelRepository,
)
from sign_language_app.infrastructure.legacy.frozen_engine_adapter import (
    LegacyFrozenEngineAdapter,
)
from sign_language_app.infrastructure.speech.edge_tts_speech_strategy import (
    EdgeTtsSpeechStrategy,
)
from sign_language_app.infrastructure.speech.null_speech_strategy import (
    NullSpeechStrategy,
)


def project_root() -> Path:
    # .../Codes/sign_language_app/presentation/desktop/composition.py
    return Path(__file__).resolve().parents[3]


def default_label_mapping_path() -> Path:
    return (
        project_root()
        / "ml_pipeline"
        / "src"
        / "inference"
        / "sinhala_labels_v1.json"
    )


def build_desktop_facade(
    *,
    speech_enabled: bool = True,
) -> RecognitionFacade:
    """Composition root for the architected desktop application.

    Factory + Adapter + Repository + Strategy are wired here rather than inside
    Tkinter widgets.
    """
    repository = JsonLabelRepository(default_label_mapping_path())
    speech = (
        EdgeTtsSpeechStrategy()
        if speech_enabled
        else NullSpeechStrategy()
    )

    return ApplicationFactory.create_from_engine_factory(
        engine_factory=lambda event_bus: LegacyFrozenEngineAdapter(event_bus),
        speech=speech,
        label_repository=repository,
    )
