"""Application entry point."""

from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from femas.ui.main_window import MainWindow


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("FEM Analysis Simplified")
    app.setOrganizationName("femas")

    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
