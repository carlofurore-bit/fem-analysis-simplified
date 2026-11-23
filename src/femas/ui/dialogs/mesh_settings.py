"""Mesh-settings dialog.

Asks for element edge size (mm), quadratic vs linear order, and curvature-
adaptive sizing. Defaults are heuristic from the part bounding box.
"""

from __future__ import annotations

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QLabel,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)


class MeshSettingsDialog(QDialog):
    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        suggested_size_mm: float = 5.0,
        bbox_mm: tuple[float, float, float] | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Generate Mesh")

        layout = QVBoxLayout(self)
        if bbox_mm is not None:
            layout.addWidget(
                QLabel(f"Part bounding box: {bbox_mm[0]:.1f} × {bbox_mm[1]:.1f} × {bbox_mm[2]:.1f} mm")
            )

        form = QFormLayout()
        layout.addLayout(form)

        self.size_spin = QDoubleSpinBox()
        self.size_spin.setRange(0.001, 1000.0)
        self.size_spin.setDecimals(3)
        self.size_spin.setSingleStep(0.5)
        self.size_spin.setSuffix(" mm")
        self.size_spin.setValue(suggested_size_mm)
        form.addRow("Target element size:", self.size_spin)

        self.order_combo = QComboBox()
        self.order_combo.addItem("Quadratic (TET10) — recommended for stress", 2)
        self.order_combo.addItem("Linear (TET4) — faster, less accurate", 1)
        form.addRow("Element order:", self.order_combo)

        # ---- Adaptive-sizing group --------------------------------
        sep = QFrame(); sep.setFrameShape(QFrame.Shape.HLine)
        layout.addWidget(sep)
        layout.addWidget(QLabel("<b>Adaptive sizing (gmsh size-from-curvature)</b>"))

        adapt_form = QFormLayout()
        layout.addLayout(adapt_form)

        self.adaptive_check = QCheckBox("Enable curvature-based refinement")
        self.adaptive_check.setChecked(True)
        adapt_form.addRow(self.adaptive_check)

        self.curv_spin = QSpinBox()
        self.curv_spin.setRange(0, 30)
        self.curv_spin.setValue(12)
        self.curv_spin.setSuffix(" elements / 2π")
        self.curv_spin.setToolTip(
            "Number of mesh elements gmsh tries to allocate around any closed "
            "curvature loop of 2π. Higher values pack more elements into "
            "fillets and small radii. 0 disables curvature adaptation."
        )
        adapt_form.addRow("Curvature resolution:", self.curv_spin)

        self.min_size_spin = QDoubleSpinBox()
        self.min_size_spin.setRange(0.001, 1000.0)
        self.min_size_spin.setDecimals(3)
        self.min_size_spin.setSingleStep(0.1)
        self.min_size_spin.setSuffix(" mm")
        self.min_size_spin.setValue(suggested_size_mm * 0.3)
        adapt_form.addRow("Minimum element size:", self.min_size_spin)

        self.max_size_spin = QDoubleSpinBox()
        self.max_size_spin.setRange(0.001, 1000.0)
        self.max_size_spin.setDecimals(3)
        self.max_size_spin.setSingleStep(0.5)
        self.max_size_spin.setSuffix(" mm")
        self.max_size_spin.setValue(suggested_size_mm * 3.0)
        adapt_form.addRow("Maximum element size:", self.max_size_spin)

        # Feature-edge refinement: catches sharp dihedrals (e.g. the 90°
        # corner between two flat faces of a thin plate) that the intra-face
        # curvature setting misses.
        self.feature_check = QCheckBox(
            "Refine near sharp edges (between connected flat faces)"
        )
        self.feature_check.setChecked(True)
        adapt_form.addRow(self.feature_check)

        self.feature_dihedral = QSpinBox()
        self.feature_dihedral.setRange(90, 179)
        self.feature_dihedral.setSuffix("°")
        self.feature_dihedral.setValue(150)
        self.feature_dihedral.setToolTip(
            "Edges whose adjacent faces meet at a dihedral SHARPER than this "
            "(i.e., normals diverge by more than 180° − threshold) are flagged "
            "as feature edges and meshed at the minimum size. 150° picks up "
            "90° corners; 170° also catches gentle creases."
        )
        adapt_form.addRow("Sharp-edge dihedral threshold:", self.feature_dihedral)

        self.feature_band = QDoubleSpinBox()
        self.feature_band.setRange(0.001, 1000.0)
        self.feature_band.setDecimals(3)
        self.feature_band.setSingleStep(0.5)
        self.feature_band.setSuffix(" mm")
        self.feature_band.setValue(suggested_size_mm * 2.0)
        self.feature_band.setToolTip(
            "Mesh elements within this radius of a feature edge get refined "
            "toward the minimum size. Bigger band = smoother size transition; "
            "smaller band = sharper refinement only at the very edge."
        )
        adapt_form.addRow("Sharp-edge refinement band:", self.feature_band)

        self.adaptive_check.toggled.connect(self._update_adaptive_enabled)
        self.feature_check.toggled.connect(
            lambda on: (self.feature_dihedral.setEnabled(on), self.feature_band.setEnabled(on))
        )
        self._update_adaptive_enabled(True)

        layout.addWidget(QLabel(
            "<i>With adaptive sizing on, gmsh keeps elements between min and "
            "max sizes and refines toward min wherever local surface curvature "
            "demands it. Flat regions stay at max size — large elements where "
            "they don't matter, small elements where they do.</i>"
        ))

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _update_adaptive_enabled(self, on: bool) -> None:
        self.curv_spin.setEnabled(on)
        self.min_size_spin.setEnabled(on)
        self.max_size_spin.setEnabled(on)
        self.feature_check.setEnabled(on)
        self.feature_dihedral.setEnabled(on and self.feature_check.isChecked())
        self.feature_band.setEnabled(on and self.feature_check.isChecked())

    @property
    def size_m(self) -> float:
        return self.size_spin.value() * 1e-3

    @property
    def order(self) -> int:
        return int(self.order_combo.currentData())

    @property
    def min_size_m(self) -> float | None:
        return self.min_size_spin.value() * 1e-3 if self.adaptive_check.isChecked() else None

    @property
    def max_size_m(self) -> float | None:
        return self.max_size_spin.value() * 1e-3 if self.adaptive_check.isChecked() else None

    @property
    def curvature_per_2pi(self) -> int:
        return int(self.curv_spin.value()) if self.adaptive_check.isChecked() else 0

    @property
    def feature_dihedral_deg(self) -> float | None:
        if not (self.adaptive_check.isChecked() and self.feature_check.isChecked()):
            return None
        return float(self.feature_dihedral.value())

    @property
    def feature_band_m(self) -> float | None:
        if not (self.adaptive_check.isChecked() and self.feature_check.isChecked()):
            return None
        return float(self.feature_band.value()) * 1e-3
