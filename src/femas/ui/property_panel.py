"""Context-sensitive property panel.

Top section: a "Display" dropdown (visible after a static solve) that lets the
user switch between contour scalars without re-solving (von Mises ↔ |U| ↔ Ux/Uy/Uz).

Middle: a warp-scale slider that lets the user dial the deformed-shape
exaggeration live, without re-running the solver. 0× shows the undeformed
geometry; the auto-scale point ('1×') corresponds to the default 5%-of-bbox
warp; the slider ranges to 100× of that.

Bottom section: a free-text label for showing whatever the tree-selected
entity wants to expose (part info, material properties, BC details, etc.).
"""

from __future__ import annotations

from typing import Callable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QSlider,
    QVBoxLayout,
    QWidget,
)


class PropertyPanel(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumWidth(280)
        layout = QVBoxLayout(self)

        # ---- Display section (hidden until a result is loaded) -------
        self._display_box = QFrame()
        df = QFormLayout(self._display_box)
        self._display_box.setFrameShape(QFrame.Shape.StyledPanel)
        self.display_combo = QComboBox()
        self.display_combo.addItem("von Mises stress (Pa, always +)", "von_mises")
        self.display_combo.addItem("|U|  — total displacement magnitude (m, always +)", "u_mag")
        self.display_combo.addItem("Ux  — signed X-component  (±)", "u_x")
        self.display_combo.addItem("Uy  — signed Y-component  (±)", "u_y")
        self.display_combo.addItem("Uz  — signed Z-component  (±)", "u_z")
        df.addRow("Display:", self.display_combo)

        # Warp-factor slider — live deformation exaggeration
        self._warp_label = QLabel("Warp scale: 1×")
        self.warp_slider = QSlider(Qt.Orientation.Horizontal)
        self.warp_slider.setRange(0, 100)
        self.warp_slider.setValue(10)   # 10 ≡ "1×" in our scaling
        warp_row = QHBoxLayout()
        warp_row.addWidget(QLabel("Warp:"))
        warp_row.addWidget(self.warp_slider, 1)
        df.addRow(self._warp_label)
        df.addRow(warp_row)
        self._display_box.setVisible(False)
        layout.addWidget(self._display_box)

        self._display_callback: Callable[[str], None] | None = None
        self._warp_callback: Callable[[float], None] | None = None
        self._warp_unit_factor: float = 0.0   # the auto-scale '1×' value

        self.display_combo.currentIndexChanged.connect(self._on_display_changed)
        self.warp_slider.valueChanged.connect(self._on_warp_changed)

        # ---- free-text label -----------------------------------------
        self._label = QLabel("Select an item in the project tree.")
        self._label.setWordWrap(True)
        layout.addWidget(self._label)
        layout.addStretch()

    def show_text(self, text: str) -> None:
        self._label.setText(text)

    def set_display_callback(self, cb: Callable[[str], None] | None) -> None:
        self._display_callback = cb

    def set_warp_callback(self, cb: Callable[[float], None] | None) -> None:
        self._warp_callback = cb

    def set_warp_unit_factor(self, unit_factor: float) -> None:
        """Tell the panel what the '1×' (auto-scale) point corresponds to.
        The slider position 10 ≡ unit_factor; 0 = no warp, 100 = 10× the unit."""
        self._warp_unit_factor = float(unit_factor)
        # Trigger an emit so the viewer state matches the slider position.
        self._on_warp_changed(self.warp_slider.value())

    def show_display_dropdown(self, enabled: bool) -> None:
        self._display_box.setVisible(enabled)

    def _on_display_changed(self, _idx: int) -> None:
        kind = self.display_combo.currentData()
        if self._display_callback is not None and kind is not None:
            self._display_callback(str(kind))

    def _on_warp_changed(self, value: int) -> None:
        # Slider 0–100 maps to 0×–10× of the auto-scale unit factor.
        scaled = (value / 10.0) * self._warp_unit_factor
        self._warp_label.setText(f"Warp scale: {value/10.0:.1f}×")
        if self._warp_callback is not None:
            self._warp_callback(float(scaled))
