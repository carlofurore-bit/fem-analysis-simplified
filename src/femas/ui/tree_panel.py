"""Project tree panel — hierarchical view of parts, materials, BCs, load cases.

v1.7.1 additions:
- Right-click → Delete on any leaf node (BC, material, load case, part)
- Or: select an item and press the Delete key
- Emits an ``item_delete_requested(category, eid)`` signal so MainWindow
  decides how to perform the deletion (e.g., cascading removal of dependent
  load cases when a part is deleted)
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QMenu, QTreeWidget, QTreeWidgetItem, QWidget

from femas.core.project import Project


# Tree category labels — used as the first element of (category, eid)
# in the delete signal so MainWindow knows which dict to remove from.
CATEGORY_PARTS = "parts"
CATEGORY_MATERIALS = "materials"
CATEGORY_BCS = "boundary_conditions"
CATEGORY_LOAD_CASES = "load_cases"


class ProjectTree(QTreeWidget):
    """Read-only tree view of the current Project. Re-populated via `set_project`."""

    item_activated = Signal(str)                       # eid
    item_delete_requested = Signal(str, str)           # (category, eid)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setHeaderLabels(["Project"])
        self.setMinimumWidth(220)
        self.itemDoubleClicked.connect(self._on_double_click)
        self._project: Project | None = None

        # Right-click menu
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._on_context_menu)

    def set_project(self, project: Project) -> None:
        self._project = project
        self.clear()

        root = QTreeWidgetItem([project.name or "Untitled"])
        self.addTopLevelItem(root)

        parts_node = QTreeWidgetItem(["Parts"])
        root.addChild(parts_node)
        for pid, part in project.parts.items():
            it = QTreeWidgetItem([part.name])
            it.setData(0, Qt.ItemDataRole.UserRole, pid)
            it.setData(0, Qt.ItemDataRole.UserRole + 1, CATEGORY_PARTS)
            parts_node.addChild(it)

        mats_node = QTreeWidgetItem(["Materials"])
        root.addChild(mats_node)
        for mid, mat in project.materials.items():
            label = getattr(mat, "name", str(mid))
            it = QTreeWidgetItem([label])
            it.setData(0, Qt.ItemDataRole.UserRole, mid)
            it.setData(0, Qt.ItemDataRole.UserRole + 1, CATEGORY_MATERIALS)
            mats_node.addChild(it)

        bcs_node = QTreeWidgetItem(["Boundary Conditions"])
        root.addChild(bcs_node)
        for bid, bc in project.boundary_conditions.items():
            label = getattr(bc, "name", str(bid))
            it = QTreeWidgetItem([label])
            it.setData(0, Qt.ItemDataRole.UserRole, bid)
            it.setData(0, Qt.ItemDataRole.UserRole + 1, CATEGORY_BCS)
            bcs_node.addChild(it)

        lc_node = QTreeWidgetItem(["Load Cases"])
        root.addChild(lc_node)
        for lid, lc in project.load_cases.items():
            it = QTreeWidgetItem([lc.name])
            it.setData(0, Qt.ItemDataRole.UserRole, lid)
            it.setData(0, Qt.ItemDataRole.UserRole + 1, CATEGORY_LOAD_CASES)
            lc_node.addChild(it)

        self.expandAll()

    def _on_double_click(self, item: QTreeWidgetItem, _column: int) -> None:
        eid = item.data(0, Qt.ItemDataRole.UserRole)
        if eid:
            self.item_activated.emit(str(eid))

    def _on_context_menu(self, pos) -> None:
        item = self.itemAt(pos)
        if item is None:
            return
        eid = item.data(0, Qt.ItemDataRole.UserRole)
        category = item.data(0, Qt.ItemDataRole.UserRole + 1)
        if not eid or not category:
            return                # category header / root — nothing to delete

        menu = QMenu(self)
        delete_act = QAction(f"Delete '{item.text(0)}'", self)
        delete_act.triggered.connect(
            lambda: self.item_delete_requested.emit(str(category), str(eid))
        )
        menu.addAction(delete_act)
        menu.exec(self.viewport().mapToGlobal(pos))

    def keyPressEvent(self, event) -> None:   # noqa: N802 (Qt naming)
        """Delete key on a selected leaf item triggers the delete signal."""
        if event.key() == Qt.Key.Key_Delete:
            item = self.currentItem()
            if item is not None:
                eid = item.data(0, Qt.ItemDataRole.UserRole)
                category = item.data(0, Qt.ItemDataRole.UserRole + 1)
                if eid and category:
                    self.item_delete_requested.emit(str(category), str(eid))
                    return
        super().keyPressEvent(event)
