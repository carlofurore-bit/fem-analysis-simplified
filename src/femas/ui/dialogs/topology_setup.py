"""Topology-optimization setup dialog."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)


class TopologySetupDialog(QDialog):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Topology Optimization")
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(
            "Compliance-minimizing density-based (SIMP) topology optimization.\n"
            "Constraints and force loads from the project are applied as boundary "
            "conditions; the optimizer redistributes material within the mesh to "
            "stiffen the structure for the prescribed volume fraction."
        ))

        form = QFormLayout()
        layout.addLayout(form)

        self.vol_frac = QDoubleSpinBox()
        self.vol_frac.setRange(0.05, 0.95)
        self.vol_frac.setSingleStep(0.05)
        self.vol_frac.setDecimals(2)
        self.vol_frac.setValue(0.4)
        form.addRow("Volume fraction:", self.vol_frac)

        self.max_iter = QSpinBox()
        self.max_iter.setRange(10, 1000)
        self.max_iter.setValue(100)
        form.addRow("Max iterations:", self.max_iter)

        self.p_penalty = QDoubleSpinBox()
        self.p_penalty.setRange(1.0, 6.0)
        self.p_penalty.setSingleStep(0.5)
        self.p_penalty.setDecimals(1)
        self.p_penalty.setValue(3.0)
        form.addRow("SIMP penalty p:", self.p_penalty)

        self.filter_r_mm = QDoubleSpinBox()
        self.filter_r_mm.setRange(0.0, 1000.0)
        self.filter_r_mm.setSingleStep(0.5)
        self.filter_r_mm.setDecimals(2)
        self.filter_r_mm.setValue(0.0)
        self.filter_r_mm.setSuffix(" mm   (0 = auto, 1.5× mean edge)")
        form.addRow("Filter radius:", self.filter_r_mm)

        self.move_limit = QDoubleSpinBox()
        self.move_limit.setRange(0.05, 0.5)
        self.move_limit.setSingleStep(0.05)
        self.move_limit.setDecimals(2)
        self.move_limit.setValue(0.2)
        form.addRow("OC move limit:", self.move_limit)

        layout.addWidget(QLabel(
            "<i>The optimizer uses linear tetrahedra (TET4) — the TET10 midside "
            "nodes from the static mesh are dropped during topology optimization "
            "and re-introduced when re-meshing the converged design for stress "
            "verification.</i>"
        ))

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    @property
    def volume_fraction(self) -> float:
        return float(self.vol_frac.value())

    @property
    def max_iterations(self) -> int:
        return int(self.max_iter.value())

    @property
    def p(self) -> float:
        return float(self.p_penalty.value())

    @property
    def filter_radius_m(self) -> float:
        return float(self.filter_r_mm.value()) * 1e-3

    @property
    def move(self) -> float:
        return float(self.move_limit.value())
