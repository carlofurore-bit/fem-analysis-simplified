"""Modal-analysis setup dialog: ask for the number of modes to extract."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)


class ModalSetupDialog(QDialog):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Modal Analysis")
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(
            "Compute eigenfrequencies and matched mode shapes via CalculiX *FREQUENCY.\n"
            "All currently-defined displacement constraints are applied; loads are ignored."
        ))

        form = QFormLayout()
        layout.addLayout(form)

        self.n_modes = QSpinBox()
        self.n_modes.setRange(1, 50)
        self.n_modes.setValue(6)
        form.addRow("Number of modes:", self.n_modes)

        layout.addWidget(QLabel(
            "<i>The first 6 modes typically include the fundamentals. Higher mode "
            "counts substantially increase ARPACK runtime on large meshes.</i>"
        ))

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    @property
    def num_modes(self) -> int:
        return int(self.n_modes.value())
