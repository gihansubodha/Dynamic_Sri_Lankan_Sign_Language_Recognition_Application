from __future__ import annotations

import traceback
import tkinter as tk
from tkinter import messagebox

from sign_language_app.presentation.desktop.app import ArchitectedDesktopApp
from sign_language_app.presentation.desktop.composition import (
    build_desktop_facade,
)


def main() -> None:
    root = tk.Tk()
    try:
        facade = build_desktop_facade(speech_enabled=True)
        ArchitectedDesktopApp(root, facade)
    except Exception as exc:
        traceback.print_exc()
        try:
            messagebox.showerror(
                "Application startup error",
                str(exc),
            )
        except Exception:
            pass
        root.destroy()
        raise

    root.mainloop()


if __name__ == "__main__":
    main()
