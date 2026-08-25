from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DESKTOP_APP = ROOT / "sign_language_app" / "presentation" / "desktop" / "app.py"
COMPOSITION = ROOT / "sign_language_app" / "presentation" / "desktop" / "composition.py"


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    modules: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)

    return modules


def test_desktop_presentation_has_no_direct_ml_or_tts_backend_dependencies():
    imports = _imports(DESKTOP_APP)

    forbidden_prefixes = (
        "torch",
        "mediapipe",
        "joblib",
        "edge_tts",
        "pygame",
        "ml_pipeline",
    )

    offenders = sorted(
        module
        for module in imports
        if module.startswith(forbidden_prefixes)
    )

    assert offenders == [], (
        "Desktop presentation crossed an architecture boundary: "
        + ", ".join(offenders)
    )


def test_composition_root_is_the_place_that_wires_infrastructure():
    imports = _imports(COMPOSITION)

    assert (
        "sign_language_app.application.recognition_facade" in imports
    )
    assert any(
        module.startswith("sign_language_app.infrastructure.labels")
        for module in imports
    )
    assert any(
        module.startswith("sign_language_app.infrastructure.legacy")
        for module in imports
    )
    assert any(
        module.startswith("sign_language_app.infrastructure.speech")
        for module in imports
    )
