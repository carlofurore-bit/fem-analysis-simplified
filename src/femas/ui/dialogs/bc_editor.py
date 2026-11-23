"""BC editor dialog (v1.5).

Three pages — Constraint / Force / Pressure — selected by a kind dropdown.
Constraint is the new generalized DOF picker (Ux/Uy/Uz checkboxes + values),
collapsing the old FixedSupport/PrescribedDisplacement pair into one.

All BCs (except pressure, which is intrinsically distributed) carry a
`Location` radio: *Whole face* (default) or *Point on face*. Picking a
specific point delegates to MainWindow via the special return code
``PICK_POINT_REQUEST``; the caller arms the viewer's point-pick mode and
re-opens this dialog with the picked node id pre-set.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QRadioButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from femas.physics.boundary import (
    BoundaryCondition,
    DisplacementConstraint,
    ForceLoad,
    PressureLoad,
)


def _make_dof_row(label: str, default_value_mm: float = 0.0) -> tuple[QCheckBox, QDoubleSpinBox]:
    """Build a (checkbox, value spinbox) pair for one translation DOF (mm)."""
    cb = QCheckBox(label)
    sp = QDoubleSpinBox()
    sp.setRange(-1e6, 1e6)
    sp.setDecimals(4)
    sp.setSingleStep(0.01)
    sp.setSuffix(" mm")
    sp.setValue(default_value_mm)
    sp.setEnabled(False)
    cb.toggled.connect(sp.setEnabled)
    return cb, sp


def _make_rot_row(label: str) -> tuple[QCheckBox, QDoubleSpinBox]:
    """Build a (checkbox, value spinbox) pair for one rotation DOF (degrees)."""
    cb = QCheckBox(label)
    sp = QDoubleSpinBox()
    sp.setRange(-360.0, 360.0)
    sp.setDecimals(4)
    sp.setSingleStep(0.5)
    sp.setSuffix(" °")
    sp.setEnabled(False)
    cb.toggled.connect(sp.setEnabled)
    return cb, sp


def _make_force_spin() -> QDoubleSpinBox:
    sp = QDoubleSpinBox()
    sp.setRange(-1e9, 1e9)
    sp.setDecimals(2)
    sp.setSingleStep(10.0)
    sp.setSuffix(" N")
    return sp


class BCEditorDialog(QDialog):
    """Dialog for adding or editing a single boundary condition."""

    PICK_POINT_REQUEST = 2   # custom result code: caller should run point-pick then re-open

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        face_id: int = -1,
        face_area_mm2: float | None = None,
        part_id: str = "",
        existing: BoundaryCondition | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Edit Boundary Condition" if existing else "Add Boundary Condition")
        self._part_id = part_id
        self._face_id = face_id
        self._existing = existing
        self._picked_node_id: int | None = None

        layout = QVBoxLayout(self)

        info = f"Face id: {face_id}"
        if face_area_mm2 is not None:
            info += f"   •   area {face_area_mm2:.1f} mm²"
        layout.addWidget(QLabel(info))

        form = QFormLayout()
        layout.addLayout(form)

        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("(auto)")
        form.addRow("Name:", self.name_edit)

        self.kind_combo = QComboBox()
        self.kind_combo.addItem("Displacement constraint (fix DOFs)", "displacement")
        self.kind_combo.addItem("Force load", "force")
        self.kind_combo.addItem("Pressure load", "pressure")
        form.addRow("Kind:", self.kind_combo)

        self.stack = QStackedWidget()
        layout.addWidget(self.stack)

        # ---- Page 0: Displacement constraint ---------------------------
        constraint_page = QWidget()
        cl = QFormLayout(constraint_page)
        self.cb_ux, self.sp_ux = _make_dof_row("Lock Ux")
        self.cb_uy, self.sp_uy = _make_dof_row("Lock Uy")
        self.cb_uz, self.sp_uz = _make_dof_row("Lock Uz")
        # Rotation DOFs — only physically meaningful for solid TET10 elements
        # when paired with a *RIGID BODY MPC; the inp writer creates the MPC
        # automatically when any rotation DOF is checked. This is the
        # "incastro" pattern: locking 6 DOFs at one reference point fully
        # clamps the connected face's rigid-body modes.
        self.cb_rx, self.sp_rx = _make_rot_row("Lock Rx (rotation about X)")
        self.cb_ry, self.sp_ry = _make_rot_row("Lock Ry (rotation about Y)")
        self.cb_rz, self.sp_rz = _make_rot_row("Lock Rz (rotation about Z)")

        for cb, sp in (
            (self.cb_ux, self.sp_ux), (self.cb_uy, self.sp_uy), (self.cb_uz, self.sp_uz),
            (self.cb_rx, self.sp_rx), (self.cb_ry, self.sp_ry), (self.cb_rz, self.sp_rz),
        ):
            row = QHBoxLayout(); row.addWidget(cb); row.addWidget(sp)
            cl.addRow(row)

        preset_row = QHBoxLayout()
        preset3_btn = QPushButton("Lock 3 translations")
        preset3_btn.setToolTip("Lock Ux, Uy, Uz at zero — v1's classic 'Fixed Support'.")
        preset3_btn.clicked.connect(self._preset_lock_translations)
        preset_row.addWidget(preset3_btn)
        preset6_btn = QPushButton("Lock all 6 (incastro)")
        preset6_btn.setToolTip(
            "Lock Ux, Uy, Uz AND Rx, Ry, Rz at zero. The solver writer emits a "
            "*RIGID BODY MPC linking the face's nodes to a reference node so the "
            "single-point 6-DOF lock fully removes rigid-body modes."
        )
        preset6_btn.clicked.connect(self._preset_lock_all_6)
        preset_row.addWidget(preset6_btn)
        cl.addRow(preset_row)

        cl.addRow(QLabel(
            "<i>Translations are in mm, rotations in degrees (converted internally). "
            "Rotation locks trigger an automatic *RIGID BODY MPC that ties the "
            "face's nodes rigidly to a single reference node — the standard pattern "
            "for clamping a region with one constraint.</i>"
        ))
        self.stack.addWidget(constraint_page)

        # ---- Page 1: Force load ----------------------------------------
        force_page = QWidget()
        fl = QFormLayout(force_page)
        self.fx = _make_force_spin()
        self.fy = _make_force_spin()
        self.fz = _make_force_spin()
        self.fz.setValue(-100.0)
        fl.addRow("Fx:", self.fx); fl.addRow("Fy:", self.fy); fl.addRow("Fz:", self.fz)
        self.stack.addWidget(force_page)

        # ---- Page 2: Pressure load -------------------------------------
        pressure_page = QWidget()
        pl = QFormLayout(pressure_page)
        self.pressure = QDoubleSpinBox()
        self.pressure.setRange(-1e9, 1e9)
        self.pressure.setDecimals(3)
        self.pressure.setSingleStep(0.1)
        self.pressure.setSuffix(" MPa")
        self.pressure.setValue(1.0)
        pl.addRow("Pressure:", self.pressure)
        pl.addRow(QLabel("<i>Positive = inward (compressive); applied normal to face.</i>"))
        self.stack.addWidget(pressure_page)

        self.kind_combo.currentIndexChanged.connect(self.stack.setCurrentIndex)

        # ---- Location selector (shared for displacement + force) -------
        sep = QFrame(); sep.setFrameShape(QFrame.Shape.HLine)
        layout.addWidget(sep)

        loc_box = QWidget()
        loc_layout = QVBoxLayout(loc_box)
        loc_layout.setContentsMargins(0, 0, 0, 0)
        loc_layout.addWidget(QLabel("<b>Location on the face:</b>"))

        self.loc_face = QRadioButton("Whole face (uniform / distributed)")
        self.loc_point = QRadioButton("Point on face")
        self.loc_face.setChecked(True)
        loc_group = QButtonGroup(self)
        loc_group.addButton(self.loc_face); loc_group.addButton(self.loc_point)
        loc_layout.addWidget(self.loc_face)
        loc_layout.addWidget(self.loc_point)

        pick_row = QHBoxLayout()
        self.pick_btn = QPushButton("Pick point on face…")
        self.pick_btn.setToolTip("Closes this dialog so you can click the point in the 3D view; "
                                 "after picking, the dialog reopens with the chosen node selected.")
        self.pick_btn.clicked.connect(self._on_pick_point)
        self.pick_btn.setEnabled(False)
        self.point_status = QLabel("(no point picked yet)")
        pick_row.addWidget(self.pick_btn)
        pick_row.addWidget(self.point_status, 1)
        loc_layout.addLayout(pick_row)

        self.loc_point.toggled.connect(self.pick_btn.setEnabled)
        layout.addWidget(loc_box)
        self._location_box = loc_box

        # Pressure intrinsically uses the whole face — hide location selector for it
        self.kind_combo.currentIndexChanged.connect(self._update_location_visibility)

        # ---- OK / Cancel buttons ---------------------------------------
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        # ---- Apply existing-BC values for editing ----------------------
        if existing is not None:
            self._populate_from(existing)

    # ----- presets / handlers ------------------------------------------

    def _preset_lock_translations(self) -> None:
        for cb in (self.cb_ux, self.cb_uy, self.cb_uz):
            cb.setChecked(True)
        for cb in (self.cb_rx, self.cb_ry, self.cb_rz):
            cb.setChecked(False)
        for sp in (self.sp_ux, self.sp_uy, self.sp_uz):
            sp.setValue(0.0)

    def _preset_lock_all_6(self) -> None:
        for cb in (self.cb_ux, self.cb_uy, self.cb_uz, self.cb_rx, self.cb_ry, self.cb_rz):
            cb.setChecked(True)
        for sp in (self.sp_ux, self.sp_uy, self.sp_uz, self.sp_rx, self.sp_ry, self.sp_rz):
            sp.setValue(0.0)

    def _update_location_visibility(self) -> None:
        kind = self.kind_combo.currentData()
        self._location_box.setVisible(kind in ("displacement", "force"))

    def _on_pick_point(self) -> None:
        # Signal the caller that a point pick is needed; caller will re-open.
        self.done(self.PICK_POINT_REQUEST)

    # ----- accessors ----------------------------------------------------

    def set_picked_node(self, node_id: int) -> None:
        """Called by MainWindow after a successful point pick."""
        self._picked_node_id = node_id
        self.point_status.setText(f"Picked node id: {node_id}")
        self.loc_point.setChecked(True)

    def snapshot_state(self) -> dict:
        """Return a dict that can be passed to a fresh dialog to restore state
        across a point-pick round-trip (when the dialog has to close briefly)."""
        return {
            "kind_index": self.kind_combo.currentIndex(),
            "name": self.name_edit.text(),
            "fix_ux": self.cb_ux.isChecked(), "ux_value": self.sp_ux.value(),
            "fix_uy": self.cb_uy.isChecked(), "uy_value": self.sp_uy.value(),
            "fix_uz": self.cb_uz.isChecked(), "uz_value": self.sp_uz.value(),
            "fix_rx": self.cb_rx.isChecked(), "rx_deg": self.sp_rx.value(),
            "fix_ry": self.cb_ry.isChecked(), "ry_deg": self.sp_ry.value(),
            "fix_rz": self.cb_rz.isChecked(), "rz_deg": self.sp_rz.value(),
            "fx": self.fx.value(), "fy": self.fy.value(), "fz": self.fz.value(),
            "pressure_mpa": self.pressure.value(),
            "loc_point": self.loc_point.isChecked(),
            "picked_node_id": self._picked_node_id,
        }

    def restore_state(self, state: dict) -> None:
        self.kind_combo.setCurrentIndex(state.get("kind_index", 0))
        self.name_edit.setText(state.get("name", ""))
        self.cb_ux.setChecked(state.get("fix_ux", False))
        self.sp_ux.setValue(state.get("ux_value", 0.0))
        self.cb_uy.setChecked(state.get("fix_uy", False))
        self.sp_uy.setValue(state.get("uy_value", 0.0))
        self.cb_uz.setChecked(state.get("fix_uz", False))
        self.sp_uz.setValue(state.get("uz_value", 0.0))
        self.cb_rx.setChecked(state.get("fix_rx", False))
        self.sp_rx.setValue(state.get("rx_deg", 0.0))
        self.cb_ry.setChecked(state.get("fix_ry", False))
        self.sp_ry.setValue(state.get("ry_deg", 0.0))
        self.cb_rz.setChecked(state.get("fix_rz", False))
        self.sp_rz.setValue(state.get("rz_deg", 0.0))
        self.fx.setValue(state.get("fx", 0.0))
        self.fy.setValue(state.get("fy", 0.0))
        self.fz.setValue(state.get("fz", -100.0))
        self.pressure.setValue(state.get("pressure_mpa", 1.0))
        if state.get("loc_point"):
            self.loc_point.setChecked(True)
        node = state.get("picked_node_id")
        if node is not None:
            self.set_picked_node(int(node))

    def _populate_from(self, bc: BoundaryCondition) -> None:
        import math
        self.name_edit.setText(bc.name)
        if isinstance(bc, DisplacementConstraint):
            self.kind_combo.setCurrentIndex(0)
            self.cb_ux.setChecked(bc.fix_ux); self.sp_ux.setValue(bc.ux_value * 1e3)
            self.cb_uy.setChecked(bc.fix_uy); self.sp_uy.setValue(bc.uy_value * 1e3)
            self.cb_uz.setChecked(bc.fix_uz); self.sp_uz.setValue(bc.uz_value * 1e3)
            self.cb_rx.setChecked(bc.fix_rx); self.sp_rx.setValue(math.degrees(bc.rx_value))
            self.cb_ry.setChecked(bc.fix_ry); self.sp_ry.setValue(math.degrees(bc.ry_value))
            self.cb_rz.setChecked(bc.fix_rz); self.sp_rz.setValue(math.degrees(bc.rz_value))
        elif isinstance(bc, ForceLoad):
            self.kind_combo.setCurrentIndex(1)
            self.fx.setValue(bc.fx); self.fy.setValue(bc.fy); self.fz.setValue(bc.fz)
        elif isinstance(bc, PressureLoad):
            self.kind_combo.setCurrentIndex(2)
            self.pressure.setValue(bc.pressure / 1e6)
        if getattr(bc, "target_mode", "face") == "point":
            self.loc_point.setChecked(True)
            if getattr(bc, "target_node_ids", None):
                self.set_picked_node(int(bc.target_node_ids[0]))

    @property
    def picked_node_id(self) -> int | None:
        return self._picked_node_id

    def bc(self) -> BoundaryCondition:
        kind = self.kind_combo.currentData()
        name = self.name_edit.text().strip()
        face_ids = [self._face_id] if self._face_id >= 0 else []
        target_mode = "point" if self.loc_point.isChecked() and kind != "pressure" else "face"
        target_node_ids = (
            [self._picked_node_id]
            if (target_mode == "point" and self._picked_node_id is not None)
            else []
        )

        if kind == "displacement":
            import math
            base_name = name or (
                "Constraint @ point" if target_mode == "point" else f"Constraint @ face {self._face_id}"
            )
            return DisplacementConstraint(
                name=base_name,
                part_id=self._part_id,
                face_ids=face_ids,
                target_mode=target_mode,
                target_node_ids=target_node_ids,
                fix_ux=self.cb_ux.isChecked(), ux_value=self.sp_ux.value() * 1e-3,
                fix_uy=self.cb_uy.isChecked(), uy_value=self.sp_uy.value() * 1e-3,
                fix_uz=self.cb_uz.isChecked(), uz_value=self.sp_uz.value() * 1e-3,
                fix_rx=self.cb_rx.isChecked(), rx_value=math.radians(self.sp_rx.value()),
                fix_ry=self.cb_ry.isChecked(), ry_value=math.radians(self.sp_ry.value()),
                fix_rz=self.cb_rz.isChecked(), rz_value=math.radians(self.sp_rz.value()),
            )
        if kind == "force":
            base_name = name or (
                "Force @ point" if target_mode == "point" else f"Force @ face {self._face_id}"
            )
            return ForceLoad(
                name=base_name,
                part_id=self._part_id,
                face_ids=face_ids,
                target_mode=target_mode,
                target_node_ids=target_node_ids,
                fx=self.fx.value(), fy=self.fy.value(), fz=self.fz.value(),
            )
        if kind == "pressure":
            return PressureLoad(
                name=name or f"Pressure @ face {self._face_id}",
                part_id=self._part_id,
                face_ids=face_ids,
                pressure=self.pressure.value() * 1e6,
            )
        raise ValueError(f"Unknown BC kind: {kind}")
