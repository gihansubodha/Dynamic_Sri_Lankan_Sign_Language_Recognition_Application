"""Desktop presentation adapter for the architected application."""

from .app import ArchitectedDesktopApp
from .composition import build_desktop_facade

__all__ = [
    "ArchitectedDesktopApp",
    "build_desktop_facade",
]
