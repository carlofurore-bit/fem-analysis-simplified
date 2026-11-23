"""Custom-material editor.

Lets the user define a new IsotropicMaterial (or edit an existing one) by
typing E, ν, ρ, σ_y, σ_u, α, k, c. Optional fatigue/creep fields can be
added later (the dataclass containers exist; this v1.6 dialog covers the
mechanical and basic thermal fields, which is what most users need).

UI uses engineering units (GPa, kg/m³, MPa, ...) and converts to SI at the
boundary so internal computation stays in plain Pa / m / kg / s / K.
"""

from __future__ import annotations

from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QLabel,
    QLineEdit,
    QVBoxLayout,
    QWidget,
)

from femas.materials.isotropic import IsotropicMaterial


class CustomMaterialDialog(QDialog):
    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        existing: IsotropicMaterial | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Custom material" if existing else "New custom material")
        self._existing = existing

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(
            "Define a custom isotropic material. All values SI internally; the "
            "dialog uses engineering units for readability."
        ))

        form = QFormLayout()
        layout.addLayout(form)

        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("e.g., 'AISI 304 stainless steel'")
        form.addRow("Name:", self.name_edit)

        self.category_edit = QLineEdit()
        self.category_edit.setPlaceholderText("steel | aluminum | copper | polymer | other")
        form.addRow("Category:", self.category_edit)

        # Mechanical
        sep = QFrame(); sep.setFrameShape(QFrame.Shape.HLine); layout.addWidget(sep)
        layout.addWidget(QLabel("<b>Mechanical (required for static FEM)</b>"))
        m_form = QFormLayout(); layout.addLayout(m_form)

        self.E = QDoubleSpinBox()
        self.E.setRange(0.001, 2000.0); self.E.setDecimals(2)
        self.E.setSingleStep(1.0); self.E.setSuffix(" GPa")
        self.E.setValue(200.0)
        m_form.addRow("Young's modulus E:", self.E)

        self.nu = QDoubleSpinBox()
        self.nu.setRange(-1.0, 0.499); self.nu.setDecimals(4)
        self.nu.setSingleStep(0.01); self.nu.setValue(0.30)
        m_form.addRow("Poisson ratio ν:", self.nu)

        self.rho = QDoubleSpinBox()
        self.rho.setRange(1.0, 30000.0); self.rho.setDecimals(1)
        self.rho.setSingleStep(50.0); self.rho.setSuffix(" kg/m³")
        self.rho.setValue(7850.0)
        m_form.addRow("Density ρ:", self.rho)

        self.sigma_y = QDoubleSpinBox()
        self.sigma_y.setRange(0.0, 5000.0); self.sigma_y.setDecimals(2)
        self.sigma_y.setSingleStep(10.0); self.sigma_y.setSuffix(" MPa")
        self.sigma_y.setValue(250.0)
        m_form.addRow("Yield σ_y:", self.sigma_y)

        self.sigma_u = QDoubleSpinBox()
        self.sigma_u.setRange(0.0, 5000.0); self.sigma_u.setDecimals(2)
        self.sigma_u.setSingleStep(10.0); self.sigma_u.setSuffix(" MPa")
        self.sigma_u.setValue(400.0)
        m_form.addRow("Ultimate σ_u:", self.sigma_u)

        # Thermal (optional)
        sep2 = QFrame(); sep2.setFrameShape(QFrame.Shape.HLine); layout.addWidget(sep2)
        layout.addWidget(QLabel("<b>Thermal (required for thermal-fatigue and creep)</b>"))
        t_form = QFormLayout(); layout.addLayout(t_form)

        self.alpha = QDoubleSpinBox()
        self.alpha.setRange(0.0, 200.0); self.alpha.setDecimals(2)
        self.alpha.setSingleStep(0.5); self.alpha.setSuffix(" 10⁻⁶/K")
        self.alpha.setValue(12.0)
        t_form.addRow("CTE α:", self.alpha)

        self.k_thermal = QDoubleSpinBox()
        self.k_thermal.setRange(0.0, 500.0); self.k_thermal.setDecimals(2)
        self.k_thermal.setSingleStep(1.0); self.k_thermal.setSuffix(" W/(m·K)")
        self.k_thermal.setValue(45.0)
        t_form.addRow("Thermal conductivity k:", self.k_thermal)

        self.cp = QDoubleSpinBox()
        self.cp.setRange(0.0, 5000.0); self.cp.setDecimals(1)
        self.cp.setSingleStep(10.0); self.cp.setSuffix(" J/(kg·K)")
        self.cp.setValue(486.0)
        t_form.addRow("Specific heat cp:", self.cp)

        self.notes_edit = QLineEdit()
        self.notes_edit.setPlaceholderText("optional notes / source / lot info")
        layout.addWidget(self.notes_edit)

        layout.addWidget(QLabel(
            "<i>Fatigue (S-N curve) and creep (Larson-Miller, Norton) data can "
            "be added later by editing the saved material in code; the v1.6 "
            "dialog covers the core mechanical and thermal properties.</i>"
        ))

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        if existing is not None:
            self._populate_from(existing)

    def _populate_from(self, m: IsotropicMaterial) -> None:
        self.name_edit.setText(m.name)
        self.category_edit.setText(m.category)
        self.E.setValue(m.E / 1e9)
        self.nu.setValue(m.nu)
        self.rho.setValue(m.rho)
        if m.sigma_y is not None: self.sigma_y.setValue(m.sigma_y / 1e6)
        if m.sigma_u is not None: self.sigma_u.setValue(m.sigma_u / 1e6)
        if m.alpha is not None: self.alpha.setValue(m.alpha * 1e6)
        if m.k_thermal is not None: self.k_thermal.setValue(m.k_thermal)
        if m.cp is not None: self.cp.setValue(m.cp)
        self.notes_edit.setText(m.notes)

    def material(self) -> IsotropicMaterial:
        m = IsotropicMaterial(
            name=self.name_edit.text().strip() or "Custom material",
            category=self.category_edit.text().strip() or "other",
            E=self.E.value() * 1e9,
            nu=self.nu.value(),
            rho=self.rho.value(),
            sigma_y=self.sigma_y.value() * 1e6 if self.sigma_y.value() > 0 else None,
            sigma_u=self.sigma_u.value() * 1e6 if self.sigma_u.value() > 0 else None,
            alpha=self.alpha.value() * 1e-6 if self.alpha.value() > 0 else None,
            k_thermal=self.k_thermal.value() if self.k_thermal.value() > 0 else None,
            cp=self.cp.value() if self.cp.value() > 0 else None,
            notes=self.notes_edit.text().strip(),
        )
        # If editing an existing material, preserve its id
        if self._existing is not None:
            m.id = self._existing.id
        return m
