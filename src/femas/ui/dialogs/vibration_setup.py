"""Vibration-setup dialog (Phase O, v1.7.2).

Pure form. The two face picks (axis + projection face) are performed inline
in MainWindow BEFORE the dialog opens, so this dialog launches with the
axis AND projection-line already filled in. The user only confirms /
tweaks amplitude + frequency.
"""

from __future__ import annotations

import math

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from femas.physics.dynamics import VibrationSetup


class VibrationSetupDialog(QDialog):
    """Pure form. Axis + projection face are supplied at construction."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        axis_origin_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
        axis_direction: tuple[float, float, float] = (0.0, 0.0, 1.0),
        face_normal: tuple[float, float, float] | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Vibration setup")
        self._face_normal = face_normal

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(
            "Linear-oscillation preview. The projection line "
            "<code>axis × face_normal</code> is the unique direction "
            "perpendicular to the axis AND parallel to the picked face, "
            "giving a clean sinusoidal motion."
        ))

        form = QFormLayout()
        layout.addLayout(form)

        # Axis (read-only display + editable numbers)
        self.ox = self._mm_spin(); self.oy = self._mm_spin(); self.oz = self._mm_spin()
        self.ox.setValue(axis_origin_m[0] * 1e3)
        self.oy.setValue(axis_origin_m[1] * 1e3)
        self.oz.setValue(axis_origin_m[2] * 1e3)
        org_row = QHBoxLayout()
        org_row.addWidget(self.ox); org_row.addWidget(self.oy); org_row.addWidget(self.oz)
        form.addRow("Axis origin (mm):", org_row)

        self.dx = self._unit_spin(); self.dy = self._unit_spin(); self.dz = self._unit_spin()
        self.dx.setValue(axis_direction[0])
        self.dy.setValue(axis_direction[1])
        self.dz.setValue(axis_direction[2])
        dir_row = QHBoxLayout()
        dir_row.addWidget(self.dx); dir_row.addWidget(self.dy); dir_row.addWidget(self.dz)
        form.addRow("Axis direction:", dir_row)

        # Face normal (computed by caller; read-only)
        self.face_label = QLineEdit()
        if face_normal is not None:
            nx, ny, nz = face_normal
            self.face_label.setText(f"({nx:.3f}, {ny:.3f}, {nz:.3f})")
        else:
            self.face_label.setText("(none — projection direction defaults to ⟂ axis)")
        self.face_label.setReadOnly(True)
        form.addRow("Face normal:", self.face_label)

        # Projection direction (computed live from the two)
        proj = self._compute_projection()
        self.proj_label = QLineEdit(
            f"({proj[0]:.3f}, {proj[1]:.3f}, {proj[2]:.3f})"
        )
        self.proj_label.setReadOnly(True)
        form.addRow("Projection direction:", self.proj_label)

        # Amplitude + frequency
        self.amp = QDoubleSpinBox()
        self.amp.setRange(0.0, 1e6); self.amp.setDecimals(4)
        self.amp.setValue(1.0); self.amp.setSuffix(" mm")
        form.addRow("Peak amplitude:", self.amp)

        self.freq = QDoubleSpinBox()
        self.freq.setRange(0.001, 1e5); self.freq.setDecimals(3)
        self.freq.setValue(50.0); self.freq.setSuffix(" Hz")
        form.addRow("Frequency:", self.freq)

        layout.addWidget(QLabel(
            "<i>Press OK to confirm. The motion preview animation is "
            "available via the main 'Vibration setup' menu after picking.</i>"
        ))

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    @staticmethod
    def _mm_spin() -> QDoubleSpinBox:
        sp = QDoubleSpinBox()
        sp.setRange(-1e6, 1e6); sp.setDecimals(3); sp.setSuffix(" mm")
        return sp

    @staticmethod
    def _unit_spin() -> QDoubleSpinBox:
        sp = QDoubleSpinBox()
        sp.setRange(-1.0, 1.0); sp.setDecimals(4); sp.setSingleStep(0.1)
        return sp

    def _compute_projection(self) -> tuple[float, float, float]:
        ax = (self.dx.value(), self.dy.value(), self.dz.value())
        nrm = self._face_normal or (1.0, 0.0, 0.0)
        cx = ax[1] * nrm[2] - ax[2] * nrm[1]
        cy = ax[2] * nrm[0] - ax[0] * nrm[2]
        cz = ax[0] * nrm[1] - ax[1] * nrm[0]
        n = math.sqrt(cx * cx + cy * cy + cz * cz)
        if n < 1e-9:
            return (1.0, 0.0, 0.0)
        return (cx / n, cy / n, cz / n)

    def setup(self) -> VibrationSetup | None:
        if self._face_normal is None:
            return None
        return VibrationSetup(
            axis_origin_m=(self.ox.value() * 1e-3, self.oy.value() * 1e-3, self.oz.value() * 1e-3),
            axis_direction=(self.dx.value(), self.dy.value(), self.dz.value()),
            face_normal=self._face_normal,
            amplitude_m=self.amp.value() * 1e-3,
            frequency_hz=float(self.freq.value()),
        )
