from __future__ import annotations

from pathlib import Path

import pytest

from sign_language_app.bootstrap.application_factory import ApplicationFactory
from sign_language_app.domain.ports import RecognitionEnginePort, SpeechStrategy
from sign_language_app.infrastructure.labels.json_label_repository import (
    JsonLabelRepository,
)


PROJECT_MAPPING = (
    Path("ml_pipeline")
    / "src"
    / "inference"
    / "sinhala_labels_v1.json"
)


class FakeEngine(RecognitionEnginePort):
    def __init__(self) -> None:
        self.running = False

    def start(self, camera_index: int = 1) -> None:
        self.running = True

    def stop(self) -> None:
        self.running = False

    def is_running(self) -> bool:
        return self.running


class FakeSpeech(SpeechStrategy):
    def speak(self, text: str) -> None:
        return None

    def stop(self) -> None:
        return None


def test_project_mapping_has_20_frozen_labels_and_verified_user_wording():
    repository = JsonLabelRepository(PROJECT_MAPPING)

    assert len(repository.internal_label_order) == 20
    assert repository.get_display_text("Food") == ("Food", "කෑම")
    assert repository.get_display_text("How_many") == ("How many?", "කොපමණද?")
    assert repository.get_display_text("How_much") == ("How much?", "කීයක්ද?")


def test_facade_resolves_internal_label_through_repository():
    repository = JsonLabelRepository(PROJECT_MAPPING)
    facade = ApplicationFactory.create(
        engine=FakeEngine(),
        speech=FakeSpeech(),
        label_repository=repository,
    )

    result = facade.resolve_sign("Thank_you")

    assert result.internal_label == "Thank_you"
    assert result.english_text == "Thank you"
    assert result.sinhala_text


def test_unknown_label_is_rejected():
    repository = JsonLabelRepository(PROJECT_MAPPING)

    with pytest.raises(KeyError):
        repository.get_display_text("NOT_A_FROZEN_LABEL")
