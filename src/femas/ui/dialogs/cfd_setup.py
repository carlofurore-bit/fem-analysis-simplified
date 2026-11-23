"""CFD-lite setup dialog."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from femas.physics.fluids import PRESETS, SHAPE_CD, Fluid


class CFDSetupDialog(QDialog):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Flow Analysis (CFD-lite)")
        self.resize(440, 460)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(
            "Incompressible potential-flow panel solver. Computes the velocity "
            "field around the part and a Cd-based drag estimate. "
            "<i>Inviscid by construction — real boundary-layer drag and separation "
            "require Phase K (Navier-Stokes); flagged in KNOWN_ISSUES.</i>"
        ))

        form = QFormLayout()
        layout.addLayout(form)

        # Fluid preset
        self.preset_combo = QComboBox()
        for key, preset in PRESETS.items():
            self.preset_combo.addItem(preset.name, key)
        self.preset_combo.currentIndexChanged.connect(self._on_preset_changed)
        form.addRow("Fluid preset:", self.preset_combo)

        self.density_spin = QDoubleSpinBox()
        self.density_spin.setRange(1e-3, 2e4)
        self.density_spin.setDecimals(4)
        self.density_spin.setSuffix(" kg/m³")
        form.addRow("Density ρ:", self.density_spin)

        self.viscosity_spin = QDoubleSpinBox()
        self.viscosity_spin.setRange(1e-7, 100.0)
        self.viscosity_spin.setDecimals(7)
        self.viscosity_spin.setSuffix(" Pa·s")
        form.addRow("Dynamic viscosity μ:", self.viscosity_spin)

        # Free-stream velocity (mm/s avoidance — m/s is more standard)
        self.ux = self._vel_spin(); self.uy = self._vel_spin(); self.uz = self._vel_spin()
        self.ux.setValue(10.0)
        vrow = QHBoxLayout()
        vrow.addWidget(self.ux); vrow.addWidget(self.uy); vrow.addWidget(self.uz)
        form.addRow("Free-stream velocity:", vrow)

        # Inlet disk (optional — for streamline seeding)
        self.inlet_cx = self._mm_spin(); self.inlet_cy = self._mm_spin(); self.inlet_cz = self._mm_spin()
        irow = QHBoxLayout()
        irow.addWidget(self.inlet_cx); irow.addWidget(self.inlet_cy); irow.addWidget(self.inlet_cz)
        form.addRow("Inlet centre (mm, optional):", irow)

        self.inlet_radius = QDoubleSpinBox()
        self.inlet_radius.setRange(0.0, 1e6)
        self.inlet_radius.setDecimals(3)
        self.inlet_radius.setSingleStep(1.0)
        self.inlet_radius.setSuffix(" mm   (0 = use bbox-edge rake)")
        form.addRow("Inlet radius:", self.inlet_radius)

        self.n_seeds = QSpinBox()
        self.n_seeds.setRange(1, 200)
        self.n_seeds.setValue(40)
        form.addRow("Streamline seeds:", self.n_seeds)

        # Cd
        self.cd_combo = QComboBox()
        for key, val in SHAPE_CD.items():
            self.cd_combo.addItem(f"{key} (Cd ≈ {val:.2f})", val)
        form.addRow("Cd preset (drag estimate):", self.cd_combo)

        self.cd_spin = QDoubleSpinBox()
        self.cd_spin.setRange(0.0, 5.0)
        self.cd_spin.setDecimals(3)
        self.cd_spin.setSingleStep(0.05)
        self.cd_spin.setValue(0.7)
        form.addRow("Cd (override):", self.cd_spin)
        self.cd_combo.currentIndexChanged.connect(
            lambda _i: self.cd_spin.setValue(float(self.cd_combo.currentData()))
        )

        # Initial preset
        self._on_preset_changed(0)

        layout.addWidget(QLabel(
            "<i>The Cd value drives the drag estimate D = ½ρU²·A_frontal·Cd. "
            "Frontal area is auto-computed from the meshed surface.</i>"
        ))

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    @staticmethod
    def _vel_spin() -> QDoubleSpinBox:
        sp = QDoubleSpinBox(); sp.setRange(-1e4, 1e4); sp.setDecimals(3)
        sp.setSingleStep(0.5); sp.setSuffix(" m/s")
        return sp

    @staticmethod
    def _mm_spin() -> QDoubleSpinBox:
        sp = QDoubleSpinBox(); sp.setRange(-1e6, 1e6); sp.setDecimals(3)
        sp.setSuffix(" mm")
        return sp

    def _on_preset_changed(self, _idx: int) -> None:
        key = self.preset_combo.currentData()
        preset = PRESETS.get(key)
        if preset is None:
            return
        self.density_spin.setValue(preset.density_kg_m3)
        self.viscosity_spin.setValue(preset.dynamic_viscosity_pa_s)

    def fluid(self) -> Fluid:
        inlet_radius = float(self.inlet_radius.value()) * 1e-3
        inlet_center = None
        if inlet_radius > 0:
            inlet_center = (
                self.inlet_cx.value() * 1e-3,
                self.inlet_cy.value() * 1e-3,
                self.inlet_cz.value() * 1e-3,
            )
        return Fluid(
            name=self.preset_combo.currentText(),
            density_kg_m3=self.density_spin.value(),
            dynamic_viscosity_pa_s=self.viscosity_spin.value(),
            free_stream_velocity_m_s=(self.ux.value(), self.uy.value(), self.uz.value()),
            user_Cd=self.cd_spin.value(),
            inlet_center_m=inlet_center,
            inlet_radius_m=inlet_radius,
        )

    @property
    def num_seeds(self) -> int:
        return int(self.n_seeds.value())
