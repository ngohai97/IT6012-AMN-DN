"""Entry point for the RAT Scanner native desktop app (Tkinter).

Runs as a *local* application on Ubuntu: a native window, native folder/file
dialogs, no web server and no browser required.

Usage (from the workspace root):
    python -m app.run_app
    python app/run_app.py
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

if __package__ in (None, ""):
    # allow `python app/run_app.py`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from app import config as C  # noqa: E402


def _ensure_model():
    """Build the packaged model if it does not exist yet."""
    if not (C.PACKAGE_DIR / C.META_FILE).exists():
        print("[run_app] packaged model not found - training it now...")
        from app.package_model import package
        package()


def main():
    ap = argparse.ArgumentParser(description=C.UI_TITLE)
    ap.add_argument("--headless", action="store_true",
                    help="no GUI: print a message and exit (use app.cli)")
    args = ap.parse_args()

    _ensure_model()

    if args.headless:
        print("RAT Scanner: desktop GUI disabled in --headless mode. "
              "Use `python -m app.cli <folder>` to scan without a window.")
        return

    # Fail gracefully if no display is available (e.g. SSH without X11).
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
            or sys.platform.startswith("win") or sys.platform == "darwin"):
        print("RAT Scanner: no display detected. Run on a desktop session, "
              "or use `python -m app.cli <folder>` for a headless scan.")
        return

    from app.ui_desktop import main as run_ui
    run_ui()


if __name__ == "__main__":
    main()
