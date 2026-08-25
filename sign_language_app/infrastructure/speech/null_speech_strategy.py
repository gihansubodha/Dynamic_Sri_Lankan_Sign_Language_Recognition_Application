from sign_language_app.domain.ports import SpeechStrategy


class NullSpeechStrategy(SpeechStrategy):
    """Strategy Pattern: no-op speech implementation used in tests/fallbacks."""

    def speak(self, text: str) -> None:
        return None

    def stop(self) -> None:
        return None
