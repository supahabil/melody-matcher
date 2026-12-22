"""Desktop application entry point for Melody Matcher (PySide6)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from melody_matcher.ui.main_window import MainWindow
from melody_matcher.ui.theme import DARK_STYLESHEET


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Launch Melody Matcher Studio (PySide6)")
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=None,
        help="Optional path to an existing SQLite + FAISS melody index directory",
    )
    args = parser.parse_args(argv)

    app = QApplication(sys.argv)
    app.setApplicationName("Melody Matcher")
    app.setStyleSheet(DARK_STYLESHEET)

    window = MainWindow(index_dir=args.index_dir)
    window.show()
    return int(app.exec())


if __name__ == "__main__":
    raise SystemExit(main())
