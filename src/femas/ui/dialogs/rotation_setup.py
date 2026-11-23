"""Rotation-load setup dialog (simplified, v1.7.2).

This dialog now is a PURE FORM — no axis picking from inside the dialog.
The picking happens inline in MainWindow BEFORE the dialog opens, so the
dialog launches with the axis already filled in (and the gold gizmo
already visible in the viewer).

Inputs:
- Name, axis origin (mm), axis direction (unit vector), RPM
- Optional gravity body load (direction + magnitude)

Output (via ``.rotation()`` and ``.gravity()`` accessors):
- ``RotationLoad`` BC for the centrifugal body load
- Optional ``GravityLoad`` BC
"""

from __future__ import annotations

import math

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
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

from femas.physics.dynamics import GravityLoad, RotationLoad


class RotationSetupDialog(QDialog):
    """Pure form. Axis is set at construction (or via :meth:`set_axis`)."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        part_id: str = "",
        existing: RotationLoad | None = None,
        existing_gravity: GravityLoad | None = None,
        # Optional initial axis (e.g. from a prior inline pick)
        initial_origin_m: tuple[float, float, float] | None = None,
        initial_direction: tuple[float, float, float] | None = None,
        initial_kind: str = "manual",   # one of: cylinder, cone, sphere, torus, ...
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Edit Rotation Load" if existing else "Add Rotation Load")
        self._part_id = part_id
        self._existing = existing
        self._existing_gravity = existing_gravity

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(
            "Steady centrifugal body load. The part experiences ρ·ω²·r at every "
            "material point, where r is the distance to the rotation axis."
        ))

        form = QFormLayout()
        layout.addLayout(form)

        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("(auto)")
        form.addRow("Name:", self.name_edit)

        # Axis origin (three spinboxes, mm)
        self.ox = self._mm_spin(); self.oy = self._mm_spin(); self.oz = self._mm_spin()
        org_row = QHBoxLayout()
        org_row.addWidget(self.ox); org_row.addWidget(self.oy); org_row.addWidget(self.oz)
        form.addRow("Axis origin (mm):", org_row)

        # Axis direction
        self.dx = self._unit_spin(); self.dy = self._unit_spin(); self.dz = self._unit_spin()
        self.dz.setValue(1.0)
        dir_row = QHBoxLayout()
        dir_row.addWidget(self.dx); dir_row.addWidget(self.dy); dir_row.addWidget(self.dz)
        form.addRow("Axis direction:", dir_row)

        # Status line: shows how the axis was derived (e.g. "from cylindrical face")
        self.axis_source_label = QLabel(
            "<i>Axis: manual entry. To auto-derive from a curved face, "
            "cancel this dialog and use the face-pick flow from the menu.</i>"
        )
        layout.addWidget(self.axis_source_label)

        # Angular speed in rpm
        self.rpm = QDoubleSpinBox()
        self.rpm.setRange(-1e7, 1e7)
        self.rpm.setDecimals(2)
        self.rpm.setSingleStep(100.0)
        self.rpm.setSuffix(" rpm")
        self.rpm.setValue(3000.0)
        form.addRow("Angular speed:", self.rpm)

        layout.addWidget(QLabel(
            "<i>The direction vector is auto-normalised on solve. "
            "ω (rad/s) = rpm · π / 30.</i>"
        ))

        # ---- Gravity sub-section -----------------------------------
        layout.addWidget(QLabel("<b>Optional gravity body load</b>"))
        grav_form = QFormLayout()
        layout.addLayout(grav_form)

        self.grav_enable = QCheckBox("Include gravity")
        self.grav_enable.setToolTip(
            "Add a *DLOAD GRAV body load. Stacks with the centrifugal load."
        )
        grav_form.addRow("", self.grav_enable)

        self.gdx = self._unit_spin(); self.gdy = self._unit_spin(); self.gdz = self._unit_spin()
        self.gdz.setValue(-1.0)
        g_row = QHBoxLayout()
        g_row.addWidget(self.gdx); g_row.addWidget(self.gdy); g_row.addWidget(self.gdz)
        grav_form.addRow("Gravity direction:", g_row)

        self.g_mag = QDoubleSpinBox()
        self.g_mag.setRange(0.0, 1000.0)
        self.g_mag.setDecimals(3)
        self.g_mag.setValue(9.81)
        self.g_mag.setSuffix(" m/s²")
        grav_form.addRow("Magnitude:", self.g_mag)

        # ---- OK/Cancel ---------------------------------------------
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        # Populate
        if existing is not None:
            self._populate_from(existing)
        if existing_gravity is not None:
            self._populate_gravity_from(existing_gravity)
        if initial_origin_m is not None and initial_direction is not None:
            self.set_axis(initial_origin_m, initial_direction, kind=initial_kind)

    # ---- helpers ------------------------------------------------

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

    def _populate_from(self, bc: RotationLoad) -> None:
        self.name_edit.setText(bc.name)
        self.set_axis(bc.axis_origin_m, bc.axis_direction)
        self.rpm.setValue(RotationLoad.rad_s_to_rpm(bc.omega_rad_s))

    def _populate_gravity_from(self, g: GravityLoad) -> None:
        self.grav_enable.setChecked(True)
        self.gdx.setValue(g.direction[0])
        self.gdy.setValue(g.direction[1])
        self.gdz.setValue(g.direction[2])
        self.g_mag.setValue(g.magnitude_m_s2)

    def set_axis(
        self,
        origin_m: tuple[float, float, float],
        direction: tuple[float, float, float],
        *,
        kind: str = "manual",
    ) -> None:
        """Set the axis values in the form. Called either at construction
        (via ``initial_*``) or by MainWindow after a face pick."""
        self.ox.setValue(origin_m[0] * 1e3)
        self.oy.setValue(origin_m[1] * 1e3)
        self.oz.setValue(origin_m[2] * 1e3)
        self.dx.setValue(direction[0])
        self.dy.setValue(direction[1])
        self.dz.setValue(direction[2])
        nice = {
            "cylinder":   "cylindrical face",
            "cone":       "conical face",
            "sphere":     "spherical face",
            "torus":      "toroidal face",
            "revolution": "surface of revolution",
            "general":    "curved face (local curvature)",
        }.get(kind, "manual entry")
        self.axis_source_label.setText(
            f"<i>Axis derived from {nice}. Tweak the numbers above if needed.</i>"
        )

    # ---- output ------------------------------------------------

    def rotation(self) -> RotationLoad:
        name = self.name_edit.text().strip() or f"Rotation {self.rpm.value():.0f} rpm"
        return RotationLoad(
            name=name,
            part_id=self._part_id,
            axis_origin_m=(self.ox.value() * 1e-3, self.oy.value() * 1e-3, self.oz.value() * 1e-3),
            axis_direction=(self.dx.value(), self.dy.value(), self.dz.value()),
            omega_rad_s=RotationLoad.rpm_to_rad_s(self.rpm.value()),
        )

    def gravity(self) -> GravityLoad | None:
        """Return a GravityLoad if the user enabled it, else None."""
        if not self.grav_enable.isChecked():
            return None
        return GravityLoad(
            name="Gravity",
            part_id=self._part_id,
            direction=(self.gdx.value(), self.gdy.value(), self.gdz.value()),
            magnitude_m_s2=float(self.g_mag.value()),
        )
