"""Fatigue / creep setup dialog.

Three modes — S-N, Coffin-Manson (thermal), Larson-Miller (creep) — share one
dialog with a kind dropdown that swaps the parameter form. The dialog returns
all parameters via accessor properties; orchestration happens in MainWindow.
"""

from __future__ import annotations

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)


class FatigueSetupDialog(QDialog):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Fatigue / Creep Analysis")
        self.resize(420, 340)

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(
            "Run a closed-form fatigue or creep evaluation on the most recent "
            "static stress result. Outputs a per-node N_f or rupture-time field."
        ))

        form_top = QFormLayout()
        layout.addLayout(form_top)

        self.kind_combo = QComboBox()
        self.kind_combo.addItem("S-N (high-cycle, classic)", "sn")
        self.kind_combo.addItem("Coffin-Manson (thermal / low-cycle)", "thermal")
        self.kind_combo.addItem("Larson-Miller (creep rupture)", "creep")
        form_top.addRow("Analysis kind:", self.kind_combo)

        self.stack = QStackedWidget()
        layout.addWidget(self.stack)

        # ---- S-N page -------------------------------------------------
        sn_page = QWidget()
        sn_form = QFormLayout(sn_page)

        self.sn_correction = QComboBox()
        self.sn_correction.addItem("Goodman", "goodman")
        self.sn_correction.addItem("Soderberg", "soderberg")
        self.sn_correction.addItem("Gerber", "gerber")
        self.sn_correction.addItem("None (fully reversed)", "none")
        sn_form.addRow("Mean-stress correction:", self.sn_correction)

        self.sn_mean = QDoubleSpinBox()
        self.sn_mean.setRange(-1e4, 1e4)
        self.sn_mean.setDecimals(2)
        self.sn_mean.setSuffix(" MPa")
        self.sn_mean.setValue(0.0)
        sn_form.addRow("Mean stress σ_m:", self.sn_mean)

        self.sn_design_n = QDoubleSpinBox()
        self.sn_design_n.setRange(1e3, 1e10)
        self.sn_design_n.setDecimals(0)
        self.sn_design_n.setValue(1e6)
        self.sn_design_n.setSuffix(" cycles")
        sn_form.addRow("Design life:", self.sn_design_n)

        sn_form.addRow(QLabel(
            "<i>Stress amplitude is taken from the static von Mises result.\n"
            "Multiaxial states use signed von Mises (signed by max-abs principal).</i>"
        ))
        self.stack.addWidget(sn_page)

        # ---- Coffin-Manson page ---------------------------------------
        cm_page = QWidget()
        cm_form = QFormLayout(cm_page)

        self.cm_source = QComboBox()
        self.cm_source.addItem("From current stress: Δε = σ_vm / E", "from_stress")
        self.cm_source.addItem("Uniform constrained ΔT (Δε = α · ΔT)", "uniform_dT")
        cm_form.addRow("Strain source:", self.cm_source)

        self.cm_dT = QDoubleSpinBox()
        self.cm_dT.setRange(0.0, 2000.0)
        self.cm_dT.setDecimals(2)
        self.cm_dT.setSuffix(" K")
        self.cm_dT.setValue(200.0)
        cm_form.addRow("ΔT (uniform mode):", self.cm_dT)

        cm_form.addRow(QLabel(
            "<i>v1 estimates plastic strain via the elastic field and Neuber's rule "
            "implicitly through Δε. Real cyclic plasticity is v2.</i>"
        ))
        self.stack.addWidget(cm_page)

        # ---- Creep page -----------------------------------------------
        cr_page = QWidget()
        cr_form = QFormLayout(cr_page)

        self.cr_T = QDoubleSpinBox()
        self.cr_T.setRange(-273.0, 2000.0)
        self.cr_T.setDecimals(2)
        self.cr_T.setSuffix(" °C")
        self.cr_T.setValue(540.0)
        cr_form.addRow("Operating T (uniform):", self.cr_T)

        cr_form.addRow(QLabel(
            "<i>Rupture time uses the Larson-Miller master curve.\n"
            "Larson-Miller scatter is genuinely factor-of-3 in service —\n"
            "apply ASME-style design margins externally.</i>"
        ))
        self.stack.addWidget(cr_page)

        self.kind_combo.currentIndexChanged.connect(self.stack.setCurrentIndex)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    # ---- accessors -------------------------------------------------

    @property
    def kind(self) -> str:
        return self.kind_combo.currentData()

    @property
    def sn_params(self) -> dict:
        return {
            "correction": self.sn_correction.currentData(),
            "sigma_m": self.sn_mean.value() * 1e6,
            "design_N": float(self.sn_design_n.value()),
        }

    @property
    def thermal_params(self) -> dict:
        return {
            "source": self.cm_source.currentData(),
            "delta_T": self.cm_dT.value(),
        }

    @property
    def creep_params(self) -> dict:
        return {"T_K": self.cr_T.value() + 273.15}
