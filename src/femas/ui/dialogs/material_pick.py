"""Pick a material from the library for the active part.

Includes a "+ New custom material..." entry that opens the custom-material
editor. New materials are added to the dialog's list and returned as the
selection on OK.
"""

from __future__ import annotations

from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from femas.materials.isotropic import IsotropicMaterial


class MaterialPickerDialog(QDialog):
    def __init__(
        self,
        materials: list[IsotropicMaterial],
        parent: QWidget | None = None,
        current_id: str | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Pick Material")
        self.resize(460, 420)

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Select a material, or create a custom one:"))

        self.list = QListWidget()
        layout.addWidget(self.list)

        # Hold all materials by id so we can return the chosen one
        self._materials: dict[str, IsotropicMaterial] = {}
        for m in materials:
            self._add_to_list(m)
        if current_id is not None:
            for i in range(self.list.count()):
                if self.list.item(i).data(0x0100) == current_id:
                    self.list.setCurrentRow(i)
                    break
        if self.list.currentRow() < 0 and self.list.count() > 0:
            self.list.setCurrentRow(0)

        # Action row: New / Edit
        actions = QHBoxLayout()
        new_btn = QPushButton("+ New custom material…")
        new_btn.clicked.connect(self._on_new_material)
        edit_btn = QPushButton("Edit selected…")
        edit_btn.clicked.connect(self._on_edit_material)
        actions.addWidget(new_btn)
        actions.addWidget(edit_btn)
        actions.addStretch()
        layout.addLayout(actions)

        # Selection details (small preview pane)
        self._details = QLabel("")
        self._details.setWordWrap(True)
        self._details.setStyleSheet("QLabel { color: #555; font-size: 11px; }")
        layout.addWidget(self._details)
        self.list.currentItemChanged.connect(self._refresh_details)
        self._refresh_details()

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _add_to_list(self, m: IsotropicMaterial) -> QListWidgetItem:
        item = QListWidgetItem(f"{m.name}  ({m.category})")
        item.setData(0x0100, m.id)
        self.list.addItem(item)
        self._materials[m.id] = m
        return item

    def _refresh_details(self, *_args) -> None:
        item = self.list.currentItem()
        if item is None:
            self._details.setText("")
            return
        m = self._materials.get(item.data(0x0100))
        if m is None:
            self._details.setText("")
            return
        text = (
            f"E = {m.E/1e9:.1f} GPa  •  ν = {m.nu:.3f}  •  ρ = {m.rho:.0f} kg/m³"
        )
        if m.sigma_y is not None:
            text += f"  •  σ_y = {m.sigma_y/1e6:.0f} MPa"
        if m.sigma_u is not None:
            text += f"  •  σ_u = {m.sigma_u/1e6:.0f} MPa"
        if m.alpha is not None:
            text += f"\nα = {m.alpha*1e6:.1f} ×10⁻⁶/K"
        if m.k_thermal is not None:
            text += f"  •  k = {m.k_thermal:.1f} W/(m·K)"
        if m.cp is not None:
            text += f"  •  cp = {m.cp:.0f} J/(kg·K)"
        if m.notes:
            text += f"\n{m.notes}"
        self._details.setText(text)

    def _on_new_material(self) -> None:
        from femas.ui.dialogs.material_editor import CustomMaterialDialog

        dlg = CustomMaterialDialog(self)
        if dlg.exec() != dlg.DialogCode.Accepted:
            return
        m = dlg.material()
        item = self._add_to_list(m)
        self.list.setCurrentItem(item)

    def _on_edit_material(self) -> None:
        from femas.ui.dialogs.material_editor import CustomMaterialDialog

        item = self.list.currentItem()
        if item is None:
            return
        m = self._materials.get(item.data(0x0100))
        if m is None:
            return
        dlg = CustomMaterialDialog(self, existing=m)
        if dlg.exec() != dlg.DialogCode.Accepted:
            return
        new_m = dlg.material()
        # Replace in dict; update label
        self._materials[new_m.id] = new_m
        item.setText(f"{new_m.name}  ({new_m.category})")
        self._refresh_details()

    def selected_id(self) -> str | None:
        item = self.list.currentItem()
        if item is None:
            return None
        return item.data(0x0100)

    def selected_material(self) -> IsotropicMaterial | None:
        sid = self.selected_id()
        return self._materials.get(sid) if sid else None

    @property
    def materials(self) -> dict[str, IsotropicMaterial]:
        """All materials known to the dialog (built-in + any newly added)."""
        return dict(self._materials)
