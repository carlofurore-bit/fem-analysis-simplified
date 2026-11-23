"""Topology-preserve-region picker.

Users designate faces whose adjacent volume must stay solid (ρ=1) during
SIMP iteration — typical use cases: bolt-mount bosses, mating ribs, fillets
that must survive optimization.

UI flow:
- Add a region: enter a preservation depth, then add face ids (typed or
  picked from the viewer).
- Each region appears in a list with face count + depth.
- OK returns the list to MainWindow which translates them into a
  density_design_mask via `compute_design_mask`.
"""

from __future__ import annotations

from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from femas.analysis.topology.preserve import PreserveRegion


class TopologyPreserveDialog(QDialog):
    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        existing: list[PreserveRegion] | None = None,
        face_count: int = 0,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Topology preserve regions")
        self.resize(480, 420)
        self._regions: list[PreserveRegion] = list(existing) if existing else []
        self._face_count = face_count

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(
            "Designate faces whose adjacent volume must stay solid (ρ=1) "
            "during topology optimization. Useful for mounting bosses, "
            "ribs, and mating surfaces."
        ))

        # New-region form
        form = QFormLayout()
        layout.addLayout(form)

        self.face_id_spin = QSpinBox()
        self.face_id_spin.setRange(0, max(0, face_count - 1))
        self.face_id_spin.setToolTip(
            "Face index (look up via the project tree → Boundary Conditions, "
            "or the status-bar message after clicking a face in the 3D view)."
        )
        form.addRow("Face id:", self.face_id_spin)

        self.depth_spin = QDoubleSpinBox()
        self.depth_spin.setRange(0.0, 1000.0)
        self.depth_spin.setDecimals(3)
        self.depth_spin.setSingleStep(0.5)
        self.depth_spin.setSuffix(" mm")
        self.depth_spin.setValue(2.0)
        self.depth_spin.setToolTip(
            "Preservation depth: elements with centroid within this distance "
            "of any face node stay solid. 0 = preserve only elements with a "
            "node directly on the face."
        )
        form.addRow("Depth:", self.depth_spin)

        add_row = QHBoxLayout()
        add_btn = QPushButton("Add face to a new region")
        add_btn.clicked.connect(self._on_add)
        add_to_last_btn = QPushButton("Add to last region")
        add_to_last_btn.clicked.connect(self._on_add_to_last)
        add_row.addWidget(add_btn); add_row.addWidget(add_to_last_btn)
        layout.addLayout(add_row)

        self.list = QListWidget()
        layout.addWidget(self.list)
        self._refresh_list()

        rm_btn = QPushButton("Remove selected region")
        rm_btn.clicked.connect(self._on_remove)
        layout.addWidget(rm_btn)

        layout.addWidget(QLabel(
            "<i>You can add faces to the same region (sharing one depth) "
            "via 'Add to last region', or create separate regions with "
            "different depths.</i>"
        ))

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _refresh_list(self) -> None:
        self.list.clear()
        for i, r in enumerate(self._regions):
            ids = ", ".join(str(f) for f in r.face_ids)
            self.list.addItem(QListWidgetItem(
                f"Region {i+1}:  faces [{ids}]   depth = {r.depth_m*1e3:.1f} mm"
            ))

    def _on_add(self) -> None:
        fid = int(self.face_id_spin.value())
        depth = float(self.depth_spin.value()) * 1e-3
        self._regions.append(PreserveRegion(face_ids=[fid], depth_m=depth))
        self._refresh_list()

    def _on_add_to_last(self) -> None:
        if not self._regions:
            self._on_add()
            return
        fid = int(self.face_id_spin.value())
        if fid not in self._regions[-1].face_ids:
            self._regions[-1].face_ids.append(fid)
        self._refresh_list()

    def _on_remove(self) -> None:
        row = self.list.currentRow()
        if 0 <= row < len(self._regions):
            del self._regions[row]
            self._refresh_list()

    def regions(self) -> list[PreserveRegion]:
        return list(self._regions)
