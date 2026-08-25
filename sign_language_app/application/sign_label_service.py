from __future__ import annotations

from sign_language_app.domain.models import RecognitionResult, RecognitionState
from sign_language_app.domain.ports import LabelRepositoryPort


class SignLabelService:
    """Application service that converts internal model labels to UI text.

    The recognition model remains coupled only to stable internal labels.
    Human-readable English/Sinhala wording is resolved separately through the
    LabelRepositoryPort.
    """

    def __init__(self, repository: LabelRepositoryPort) -> None:
        self._repository = repository

    def resolve(self, internal_label: str) -> RecognitionResult:
        english, sinhala = self._repository.get_display_text(internal_label)
        return RecognitionResult(
            state=RecognitionState.SIGN,
            internal_label=internal_label,
            english_text=english,
            sinhala_text=sinhala,
        )

    def get_display_text(self, internal_label: str) -> tuple[str, str]:
        return self._repository.get_display_text(internal_label)
