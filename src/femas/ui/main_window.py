"""MainWindow — top-level shell.

Layout: tree (left) | viewer (center) | property panel (right). Menu bar with
File / Edit / View / Help. Status bar at bottom.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QFileDialog,
    QMainWindow,
    QMessageBox,
    QSplitter,
    QStatusBar,
    QWidget,
)

from femas.cad.brep import FaceInfo
from femas.core.persistence import load, save
from femas.core.project import Project
from femas.materials.library import MaterialLibrary
from femas.ui.dialogs.bc_editor import BCEditorDialog
from femas.ui.dialogs.material_pick import MaterialPickerDialog
from femas.ui.dialogs.mesh_settings import MeshSettingsDialog
from femas.ui.property_panel import PropertyPanel
from femas.ui.tree_panel import ProjectTree
from femas.ui.viewer import Viewer


def _cylindrical_decomposition(
    displacement: np.ndarray,
    nodes: np.ndarray,
    axis_origin_m: tuple[float, float, float],
    axis_direction: tuple[float, float, float],
) -> str:
    """Return a short string like ' • radial/axial/tang = 82.5/14.8/2.6%'
    describing how the displacement field decomposes in the cylindrical
    frame attached to the rotation axis.

    For a clean centrifugal solve on a rotating body, expect:
    - radial:  dominant (≥ 75%)  — outward bulge
    - axial:   Poisson contraction along the axis; scales with ν.
               ν=0.30 (steel) → ~10-12%; ν=0.36 (PLA) → ~13-16%; ν=0.40 → ~18-22%
    - tangential: ~0%, modulo numerical noise. Non-zero values >5% indicate
                  the auto-pin or constraint is asymmetric (rare).

    Material does NOT change the laws of physics, but it DOES change the
    Poisson ratio, which directly controls the axial-to-radial coupling.
    """
    d = np.asarray(axis_direction, dtype=np.float64)
    d_norm = float(np.linalg.norm(d))
    if d_norm < 1e-12:
        return ""
    d /= d_norm
    o = np.asarray(axis_origin_m, dtype=np.float64)
    rel = nodes - o
    axial_pos = rel @ d
    perp = rel - axial_pos[:, None] * d[None, :]
    r_pos = np.linalg.norm(perp, axis=1)
    nz = r_pos > 1e-12
    radial_hat = np.zeros_like(perp)
    radial_hat[nz] = perp[nz] / r_pos[nz, None]
    tang_hat = np.cross(d, radial_hat)

    u_axial = (displacement * d[None, :]).sum(axis=1)
    u_radial = (displacement * radial_hat).sum(axis=1)
    u_tang = (displacement * tang_hat).sum(axis=1)

    u_mag = np.linalg.norm(displacement, axis=1)
    if u_mag.max() <= 0:
        return ""
    mask = u_mag > u_mag.max() * 0.01
    if not mask.any():
        return ""
    total_e = float((u_mag[mask] ** 2).sum())
    if total_e <= 0:
        return ""
    radial_e = float((u_radial[mask] ** 2).sum()) / total_e
    axial_e  = float((u_axial[mask]  ** 2).sum()) / total_e
    tang_e   = float((u_tang[mask]   ** 2).sum()) / total_e
    return (
        f"  •  radial/axial/tang = "
        f"{radial_e*100:.1f}/{axial_e*100:.1f}/{tang_e*100:.1f}%"
    )


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("FEM Analysis Simplified")
        self.resize(1280, 800)

        self.project: Project = Project(name="Untitled")
        self.material_library = MaterialLibrary()
        # Pre-load all built-in materials into the project so the user can pick from them
        for mat in self.material_library.all():
            self.project.materials[mat.id] = mat
        self.active_part_id: str | None = None
        self.selected_face_id: int = -1
        self._faces_cache: dict[str, list[FaceInfo]] = {}    # part_id -> faces from BRep
        self._mesh_cache: dict = {}                          # part_id -> live MeshData
        self._last_solved_mesh = None
        self._last_static_result = None

        self.tree = ProjectTree(self)
        self.viewer = Viewer(self)
        self.props = PropertyPanel(self)
        self.props.set_display_callback(self._on_display_kind_changed)
        self.props.set_warp_callback(self._on_warp_factor_changed)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.addWidget(self.tree)
        splitter.addWidget(self.viewer)
        splitter.addWidget(self.props)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        splitter.setSizes([240, 800, 280])

        central = QWidget()
        from PySide6.QtWidgets import QHBoxLayout
        layout = QHBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(splitter)
        self.setCentralWidget(central)

        self.setStatusBar(QStatusBar(self))
        self.statusBar().showMessage("Ready")

        self._build_menus()
        self._refresh_tree()

        self.tree.item_activated.connect(self._on_tree_activated)
        self.tree.item_delete_requested.connect(self._on_tree_delete)

    # ----- menus -----

    def _build_menus(self) -> None:
        menubar = self.menuBar()

        file_menu = menubar.addMenu("&File")

        new_act = QAction("&New Project", self)
        new_act.setShortcut(QKeySequence.StandardKey.New)
        new_act.triggered.connect(self._new_project)
        file_menu.addAction(new_act)

        open_act = QAction("&Open…", self)
        open_act.setShortcut(QKeySequence.StandardKey.Open)
        open_act.triggered.connect(self._open_project)
        file_menu.addAction(open_act)

        save_act = QAction("&Save", self)
        save_act.setShortcut(QKeySequence.StandardKey.Save)
        save_act.triggered.connect(self._save_project)
        file_menu.addAction(save_act)

        save_as_act = QAction("Save &As…", self)
        save_as_act.setShortcut(QKeySequence.StandardKey.SaveAs)
        save_as_act.triggered.connect(self._save_project_as)
        file_menu.addAction(save_as_act)

        file_menu.addSeparator()

        import_act = QAction("&Import STEP…", self)
        import_act.triggered.connect(self._import_step)
        file_menu.addAction(import_act)

        file_menu.addSeparator()

        exit_act = QAction("E&xit", self)
        exit_act.setShortcut("Ctrl+Q")
        exit_act.triggered.connect(self.close)
        file_menu.addAction(exit_act)

        mesh_menu = menubar.addMenu("&Mesh")
        gen_mesh_act = QAction("&Generate Mesh…", self)
        gen_mesh_act.setShortcut("Ctrl+M")
        gen_mesh_act.triggered.connect(self._generate_mesh)
        mesh_menu.addAction(gen_mesh_act)

        physics_menu = menubar.addMenu("&Physics")
        add_bc_act = QAction("Add Boundary Condition on Selected Face…", self)
        add_bc_act.setShortcut("Ctrl+B")
        add_bc_act.triggered.connect(self._add_bc)
        physics_menu.addAction(add_bc_act)
        clear_bc_act = QAction("Clear All Boundary Conditions", self)
        clear_bc_act.triggered.connect(self._clear_bcs)
        physics_menu.addAction(clear_bc_act)
        physics_menu.addSeparator()
        assign_mat_act = QAction("Assign Material to Active Part…", self)
        assign_mat_act.triggered.connect(self._assign_material)
        physics_menu.addAction(assign_mat_act)
        set_T_act = QAction("Set Operating &Temperature…", self)
        set_T_act.triggered.connect(self._set_operating_temperature)
        physics_menu.addAction(set_T_act)
        physics_menu.addSeparator()
        add_rot_act = QAction("Add &Rotation Load…", self)
        add_rot_act.triggered.connect(self._add_rotation)
        physics_menu.addAction(add_rot_act)
        add_grav_act = QAction("Add &Gravity Load…", self)
        add_grav_act.triggered.connect(self._add_gravity)
        physics_menu.addAction(add_grav_act)
        vibr_act = QAction("&Vibration Setup (preview)…", self)
        vibr_act.triggered.connect(self._vibration_setup)
        physics_menu.addAction(vibr_act)

        solve_menu = menubar.addMenu("&Solve")
        solve_static_act = QAction("Run &Linear Static", self)
        solve_static_act.setShortcut("Ctrl+R")
        solve_static_act.triggered.connect(self._run_linear_static)
        solve_menu.addAction(solve_static_act)
        modal_act = QAction("Run &Modal Analysis…", self)
        modal_act.setShortcut("Ctrl+Shift+M")
        modal_act.triggered.connect(self._run_modal)
        solve_menu.addAction(modal_act)
        topo_act = QAction("Run &Topology Optimization…", self)
        topo_act.setShortcut("Ctrl+Shift+T")
        topo_act.triggered.connect(self._run_topology)
        solve_menu.addAction(topo_act)
        cfd_act = QAction("Run &Flow Analysis (CFD-lite)…", self)
        cfd_act.setShortcut("Ctrl+Shift+F")
        cfd_act.triggered.connect(self._run_cfd)
        solve_menu.addAction(cfd_act)
        solve_menu.addSeparator()
        fatigue_act = QAction("Run &Fatigue / Creep Analysis…", self)
        fatigue_act.setShortcut("Ctrl+F")
        fatigue_act.triggered.connect(self._run_fatigue)
        solve_menu.addAction(fatigue_act)

        view_menu = menubar.addMenu("&View")
        reset_cam_act = QAction("&Reset Camera", self)
        reset_cam_act.setShortcut("R")
        reset_cam_act.triggered.connect(self.viewer.reset_camera)
        view_menu.addAction(reset_cam_act)

        help_menu = menubar.addMenu("&Help")
        about_act = QAction("&About", self)
        about_act.triggered.connect(self._show_about)
        help_menu.addAction(about_act)

    # ----- file ops -----

    def _new_project(self) -> None:
        self.project = Project(name="Untitled")
        for mat in self.material_library.all():
            self.project.materials[mat.id] = mat
        self.viewer.clear()
        self._refresh_tree()
        self.statusBar().showMessage("New project")

    def _open_project(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open project", "", "FEM-AS project (*.femas)"
        )
        if not path:
            return
        try:
            self.project = load(path)
        except Exception as e:  # noqa: BLE001
            QMessageBox.critical(self, "Open failed", str(e))
            return
        self._refresh_tree()
        self.statusBar().showMessage(f"Loaded {Path(path).name}")

    def _save_project(self) -> None:
        if self.project.file_path is None:
            self._save_project_as()
            return
        try:
            save(self.project, self.project.file_path)
            self.statusBar().showMessage(f"Saved {self.project.file_path.name}")
        except Exception as e:  # noqa: BLE001
            QMessageBox.critical(self, "Save failed", str(e))

    def _save_project_as(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save project", "", "FEM-AS project (*.femas)"
        )
        if not path:
            return
        try:
            save(self.project, path)
            self.statusBar().showMessage(f"Saved {Path(path).name}")
        except Exception as e:  # noqa: BLE001
            QMessageBox.critical(self, "Save failed", str(e))

    def _import_step(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Import STEP", "", "STEP (*.step *.stp);;All files (*)"
        )
        if not path:
            return
        # STEP import lives in cad.importer (Phase 0 W2).
        try:
            from femas.cad.importer import import_step
        except ImportError:
            QMessageBox.warning(
                self,
                "STEP import unavailable",
                "STEP import requires PythonOCC, which is not installed.\n"
                "See README.md for the conda installation path.",
            )
            return
        try:
            part = import_step(path, self.project)
            brep = self.project.breps[part.id]
            points, triangles, face_ids = brep.tessellate()
        except Exception as e:  # noqa: BLE001
            QMessageBox.critical(self, "Import failed", str(e))
            return
        self.viewer.show_triangulated(points, triangles, face_ids)
        self.active_part_id = part.id
        self._refresh_tree()
        bbox_min, bbox_max = brep.bounding_box()
        size_mm = [(bbox_max[i] - bbox_min[i]) * 1000.0 for i in range(3)]
        self.statusBar().showMessage(
            f"Imported {Path(path).name}  •  bbox {size_mm[0]:.1f} × {size_mm[1]:.1f} × {size_mm[2]:.1f} mm  •  "
            f"{len(brep.faces())} faces  •  {len(triangles)} triangles"
        )

    def _generate_mesh(self) -> None:
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QCursor

        from femas.mesh.mesher import mesh_brep

        if self.active_part_id is None or self.active_part_id not in self.project.breps:
            QMessageBox.information(
                self, "No part loaded", "Import a STEP file before meshing."
            )
            return
        brep = self.project.breps[self.active_part_id]
        bb_min, bb_max = brep.bounding_box()
        size_mm = tuple((bb_max[i] - bb_min[i]) * 1000.0 for i in range(3))
        smallest_nonzero = min((s for s in size_mm if s > 1e-6), default=10.0)
        suggested = max(0.5, smallest_nonzero * 0.1)

        dlg = MeshSettingsDialog(self, suggested_size_mm=suggested, bbox_mm=size_mm)
        if dlg.exec() != dlg.DialogCode.Accepted:
            return

        self.statusBar().showMessage("Meshing…")
        self.setCursor(QCursor(Qt.CursorShape.WaitCursor))
        try:
            mesh = mesh_brep(
                brep,
                target_size_m=dlg.size_m,
                order=dlg.order,
                min_size_m=dlg.min_size_m,
                max_size_m=dlg.max_size_m,
                curvature_elements_per_2pi=dlg.curvature_per_2pi,
                feature_edge_dihedral_deg=dlg.feature_dihedral_deg,
                feature_edge_band_m=dlg.feature_band_m,
            )
        except Exception as e:  # noqa: BLE001
            self.unsetCursor()
            QMessageBox.critical(self, "Meshing failed", str(e))
            return
        finally:
            self.unsetCursor()

        mesh_id = self.active_part_id  # one mesh per part for v1
        self.project.meshes[mesh_id] = {
            "nodes": mesh.nodes,
            "elements": mesh.elements,
            "element_order": mesh.element_order,
            **{f"face_{fid}": grp for fid, grp in mesh.surface_groups.items()},
        }
        # also keep the live MeshData object for fast access in this session
        self.project.parts[self.active_part_id].mesh_id = mesh_id
        self._mesh_cache[mesh_id] = mesh

        self.viewer.show_mesh_surface(mesh)
        self.viewer.enable_face_picking(self._on_face_picked)
        self.statusBar().showMessage(
            f"Mesh: {mesh.num_nodes} nodes • {mesh.num_elements} TET{mesh.elements.shape[1]}"
            "  •  click a face to select; drag to orbit; Ctrl+B to add a BC"
        )

    def _on_face_picked(self, face_id: int) -> None:
        self.selected_face_id = face_id
        if self.active_part_id is None:
            return
        faces = self._faces_cache.get(self.active_part_id)
        if faces is None:
            faces = self.project.breps[self.active_part_id].faces()
            self._faces_cache[self.active_part_id] = faces
        face_info = next((f for f in faces if f.index == face_id), None)
        if face_info is not None:
            area_mm2 = face_info.area * 1e6
            n = face_info.avg_normal
            self.statusBar().showMessage(
                f"Selected face {face_id}  •  area {area_mm2:.1f} mm²  •  "
                f"normal ({n[0]:.2f}, {n[1]:.2f}, {n[2]:.2f})  •  Ctrl+B to add a BC"
            )
            self.props.show_text(
                f"Selected face: {face_id}\n"
                f"Area: {area_mm2:.1f} mm²\n"
                f"Normal: ({n[0]:.3f}, {n[1]:.3f}, {n[2]:.3f})\n\n"
                f"Press Ctrl+B (or use the Physics menu) to add a boundary condition."
            )

    def _add_bc(self) -> None:
        if self.active_part_id is None:
            QMessageBox.information(self, "No part", "Import and mesh a part first.")
            return
        if self.selected_face_id < 0:
            QMessageBox.information(
                self,
                "No face selected",
                "Click a face in the 3D view to select it, then try again.",
            )
            return
        self._open_bc_dialog(self.selected_face_id, existing=None)

    def _open_bc_dialog(self, face_id: int, *, existing=None) -> None:
        """Open the BC editor for a given face, looping across point-pick round-trips.

        The dialog can return three codes: Accepted (commit BC), Rejected
        (cancel), and PICK_POINT_REQUEST (close to let the user click the point
        in the 3D view, then re-open with state restored).
        """
        from femas.ui.dialogs.bc_editor import BCEditorDialog

        faces = self._faces_cache.get(self.active_part_id) or []
        face_info = next((f for f in faces if f.index == face_id), None)
        area_mm2 = face_info.area * 1e6 if face_info else None

        # Initial dialog
        dlg = BCEditorDialog(
            self,
            face_id=face_id,
            face_area_mm2=area_mm2,
            part_id=self.active_part_id or "",
            existing=existing,
        )
        saved_state: dict | None = None

        while True:
            if saved_state is not None:
                dlg.restore_state(saved_state)
                saved_state = None

            result = dlg.exec()
            if result == dlg.DialogCode.Accepted:
                bc = dlg.bc()
                if existing is not None:
                    # In-place edit: keep the same id
                    bc.id = existing.id
                self.project.boundary_conditions[bc.id] = bc
                self.viewer.clear_point_marker()
                self._refresh_tree()
                self._refresh_bc_glyphs()
                self.statusBar().showMessage(
                    f"{'Updated' if existing else 'Added'} BC: {bc.name}"
                )
                return
            if result == BCEditorDialog.PICK_POINT_REQUEST:
                # Save state, arm point pick, re-open after pick
                saved_state = dlg.snapshot_state()
                dlg.deleteLater()
                # Highlight the face so the user has a clear target
                self.viewer.highlight_face(face_id)
                self.statusBar().showMessage(
                    f"Click a point on face {face_id} to set the BC location  •  "
                    "press Esc to cancel"
                )

                def _on_picked(node_id: int) -> None:
                    # Stuff the picked node into the saved state so it's
                    # restored when we recreate the dialog below.
                    saved_state["picked_node_id"] = node_id   # type: ignore[index]
                    # Quit the QEventLoop so we proceed
                    self._point_pick_loop.quit()

                from PySide6.QtCore import QEventLoop
                self._point_pick_loop = QEventLoop()
                self.viewer.enable_point_picking(_on_picked, restrict_to_face_id=face_id)
                self._point_pick_loop.exec()

                # Build a fresh dialog and loop again
                dlg = BCEditorDialog(
                    self,
                    face_id=face_id,
                    face_area_mm2=area_mm2,
                    part_id=self.active_part_id or "",
                    existing=existing,
                )
                continue
            # Rejected
            self.viewer.clear_point_marker()
            return

    def _clear_bcs(self) -> None:
        self.project.boundary_conditions.clear()
        self.viewer.clear_bc_glyphs()
        self._refresh_tree()
        self.statusBar().showMessage("Cleared boundary conditions")

    def _refresh_bc_glyphs(self) -> None:
        if self.active_part_id is None:
            return
        faces = self._faces_cache.get(self.active_part_id) or []
        info_map = {f.index: (f.area, f.centroid) for f in faces}
        self.viewer.show_bcs(self.project.boundary_conditions.values(), info_map)

    # ----- result display -----

    def _update_display_dropdown(self, enabled: bool) -> None:
        self.props.show_display_dropdown(enabled)

    def _on_display_kind_changed(self, kind: str) -> None:
        if self._last_solved_mesh is None or self._last_static_result is None:
            return
        # Apply the slider's CURRENT factor explicitly. Don't let the rebuild
        # auto-rescale (that's the bug that caused the geometry to blow up
        # when a user toggled the display kind after dragging the slider —
        # the unit-factor would silently shift).
        slider_pos = self.props.warp_slider.value() / 10.0
        unit = float(self.props._warp_unit_factor or 0.0)
        current_warp = slider_pos * unit if unit > 0 else 0.0
        self.viewer.change_scalar_kind(
            self._last_solved_mesh, kind, warp_factor=current_warp,
        )

    def _on_warp_factor_changed(self, factor: float) -> None:
        if self._last_solved_mesh is None:
            return
        self.viewer.update_warp_factor(factor)

    def _sync_warp_slider_to_current_view(self, mesh) -> None:
        """Read the viewer's current auto-computed warp factor (set by the
        last `show_result` call from a static OR modal display) and tell the
        slider's '1×' position to match it. Without this, the slider keeps
        its previous unit factor across analyses and ends up multiplying the
        new displayed field by a wildly wrong scale — producing the
        "everything I do shows a distorted/diagonal mesh" symptom the user
        hit after running modal on top of a previous static solve.
        """
        wf = float(getattr(self.viewer, "_warp_factor_current", 0.0) or 0.0)
        if wf <= 0:
            return
        self.props.warp_slider.blockSignals(True)
        self.props.warp_slider.setValue(10)         # 10 = '1×'
        self.props.warp_slider.blockSignals(False)
        self.props.set_warp_unit_factor(wf)
        # Always know which mesh the slider/Display dropdown will operate on
        self._last_solved_mesh = mesh

    # ----- material / solve -----

    def _add_gravity(self) -> None:
        from PySide6.QtWidgets import QInputDialog
        from femas.physics.dynamics import GravityLoad

        if self.active_part_id is None:
            QMessageBox.information(self, "No part", "Import a part first.")
            return
        # Direction: ask via QInputDialog text (e.g., "0,0,-1" for downward)
        text, ok = QInputDialog.getText(
            self, "Gravity direction",
            "Direction (x, y, z) — unit vector:",
            text="0, 0, -1",
        )
        if not ok:
            return
        try:
            parts = [float(x.strip()) for x in text.split(",")]
            if len(parts) != 3:
                raise ValueError
        except Exception:
            QMessageBox.warning(self, "Bad input", "Enter three comma-separated numbers.")
            return
        g, ok = QInputDialog.getDouble(
            self, "Gravity magnitude",
            "Magnitude (m/s²):",
            value=9.81, minValue=0.0, maxValue=1e6, decimals=3,
        )
        if not ok:
            return
        bc = GravityLoad(
            name=f"Gravity {g:.2f} m/s²",
            part_id=self.active_part_id,
            direction=(parts[0], parts[1], parts[2]),
            magnitude_m_s2=g,
        )
        self.project.boundary_conditions[bc.id] = bc
        self._refresh_tree()
        self.statusBar().showMessage(f"Added: {bc.name}")

    def _add_rotation(self) -> None:
        """Rotation-load entry point.

        Flow (v1.7.2 — simplified):
        1. Ask user: pick axis on a curved face, or enter manually?
        2. If pick: arm the viewer's face picker with a one-shot callback.
           When the user clicks a face, we derive the axis from B-rep geometry
           and open the dialog with axis pre-filled.
        3. If manual: open the dialog with default axis (you can type values).

        The previous version tried to do the pick from INSIDE the dialog by
        hiding it during selection — that's fragile across Qt versions and
        was the root cause of the "axis-pick never returns" bug. The new flow
        keeps picking and dialog mutually exclusive in time.
        """
        if self.active_part_id is None:
            QMessageBox.information(self, "No part", "Import a part first.")
            return
        if self.active_part_id not in self._mesh_cache:
            QMessageBox.information(
                self, "Mesh required",
                "Generate a mesh first (Tools → Mesh)."
            )
            return

        choice = QMessageBox.question(
            self, "Rotation axis",
            "Define the rotation axis by clicking a curved face?\n\n"
            "• Yes — click a cylindrical, conical, spherical, or other curved "
            "face in the 3D view. The app derives the axis from the geometry "
            "and opens the rotation dialog.\n"
            "• No — open the dialog with default axis (you can type origin "
            "and direction by hand).",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if choice == QMessageBox.StandardButton.Yes:
            self._begin_axis_face_pick_then_open_rotation()
        else:
            self._open_rotation_dialog(initial_origin_m=None, initial_direction=None,
                                       initial_kind="manual")

    def _begin_axis_face_pick_then_open_rotation(self) -> None:
        """Arm a one-shot face picker. On click, derive the axis from the
        picked face's geometry and open the rotation dialog."""
        brep = self.project.breps.get(self.active_part_id)
        if brep is None:
            self._open_rotation_dialog(None, None, "manual")
            return

        self.statusBar().showMessage(
            "Click a curved face (cylinder / cone / sphere / fillet) to set the "
            "rotation axis…  (Esc cancels — opens dialog with default axis)"
        )

        main = self

        def _on_axis_face_picked(face_id: int) -> None:
            # Disarm THIS callback first by re-installing the regular one,
            # so subsequent clicks behave normally regardless of what
            # happens below.
            try:
                main.viewer.enable_face_picking(main._on_face_picked)
            except Exception:
                pass

            origin_m = None
            direction = None
            kind = "manual"
            try:
                origin_m, direction, _radius, kind = brep.axis_from_face(face_id)
                main.viewer.show_axis_gizmo(origin_m, direction)
                main.statusBar().showMessage(
                    f"Axis derived from face {face_id} ({kind}). Confirm rpm "
                    f"in the dialog."
                )
            except Exception as exc:
                QMessageBox.information(
                    main, "Axis pick",
                    f"Could not derive an axis from face {face_id}:\n{exc}\n\n"
                    f"Opening the dialog with default axis — type origin and "
                    f"direction by hand, or cancel and try a different face."
                )
                origin_m = None
                direction = None

            # Defer the dialog to the next event loop tick so we exit the
            # mouse-event handler cleanly before opening another modal.
            from PySide6.QtCore import QTimer
            QTimer.singleShot(0, lambda: main._open_rotation_dialog(
                origin_m, direction, kind
            ))

        self.viewer.enable_face_picking(_on_axis_face_picked)

    def _open_rotation_dialog(
        self,
        origin_m: tuple[float, float, float] | None,
        direction: tuple[float, float, float] | None,
        kind: str,
    ) -> None:
        """Open the (pure-form) rotation dialog; apply BCs if accepted."""
        from femas.physics.boundary import DisplacementConstraint
        from femas.physics.dynamics import auto_pin_nodes_for_rotation
        from femas.ui.dialogs.rotation_setup import RotationSetupDialog

        dlg = RotationSetupDialog(
            self, part_id=self.active_part_id,
            initial_origin_m=origin_m,
            initial_direction=direction,
            initial_kind=kind,
        )
        accepted = dlg.exec() == dlg.DialogCode.Accepted
        # Whatever happened, restore the main face-pick callback so future
        # clicks select BCs normally.
        try:
            self.viewer.enable_face_picking(self._on_face_picked)
        except Exception:
            pass
        if not accepted:
            try:
                self.viewer.clear_axis_gizmo()
            except Exception:
                pass
            return

        rot = dlg.rotation()
        self.project.boundary_conditions[rot.id] = rot
        g = dlg.gravity()
        if g is not None:
            self.project.boundary_conditions[g.id] = g

        # Auto-pin: if the part has NO existing displacement constraints,
        # pin a hub-like cluster of nodes near the rotation axis. This kills
        # all 6 rigid-body modes without biasing centrifugal stress (the
        # cluster sits at r≈0 where ρω²r → 0). User can right-click → Delete
        # to remove and use their own constraints.
        auto_pin_msg = ""
        existing_dc = [
            bc for bc in self.project.boundary_conditions.values()
            if isinstance(bc, DisplacementConstraint)
            and bc.part_id == self.active_part_id
        ]
        mesh = self._mesh_cache.get(self.active_part_id)
        if not existing_dc and mesh is not None:
            node_ids, r_pin = auto_pin_nodes_for_rotation(
                mesh.nodes, rot.axis_origin_m, rot.axis_direction,
            )
            if node_ids:
                pin = DisplacementConstraint(
                    name="Auto-pin (rotation rigid-body)",
                    part_id=self.active_part_id,
                    fix_ux=True, fix_uy=True, fix_uz=True,
                    target_mode="point",
                    target_node_ids=list(node_ids),
                )
                self.project.boundary_conditions[pin.id] = pin
                auto_pin_msg = (
                    f"  +  auto-pinned {len(node_ids)} hub node(s) within "
                    f"{r_pin*1e3:.2f} mm of axis (delete '{pin.name}' from "
                    f"the tree to use your own constraints)"
                )

        self._refresh_tree()
        self.statusBar().showMessage(
            f"Added rotation: {rot.name} (ω = {rot.omega_rad_s:.2f} rad/s)"
            + (" + gravity" if g is not None else "")
            + auto_pin_msg
        )

    def _vibration_setup(self) -> None:
        """Open the vibration-setup dialog.

        v1.7 ships this as a *preview* tool: it lets the user pick an axis +
        a projection face, choose amplitude and frequency, and animate the
        resulting linear oscillation. The motion is purely a preview — there
        is no automatic translation into a HarmonicForce BC yet (that's a
        Phase D follow-on). For now the dialog just lets the user verify
        their axis + projection-line choices look right.
        """
        if self.active_part_id is None:
            QMessageBox.information(self, "No part", "Import a part first.")
            return
        if self.active_part_id not in self._mesh_cache:
            QMessageBox.information(
                self, "Mesh required",
                "Generate a mesh first (Tools → Mesh)."
            )
            return
        brep = self.project.breps.get(self.active_part_id)
        if brep is None:
            QMessageBox.information(self, "No BRep", "Cannot find geometry.")
            return

        self.statusBar().showMessage(
            "Step 1 of 2: click a curved face to define the vibration AXIS…"
        )
        main = self

        def _on_axis_face_picked(face_id: int) -> None:
            try:
                main.viewer.enable_face_picking(main._on_face_picked)
            except Exception:
                pass
            try:
                origin_m, direction, _r, _k = brep.axis_from_face(face_id)
            except Exception as exc:
                QMessageBox.information(
                    main, "Vibration axis",
                    f"Could not derive axis from face {face_id}:\n{exc}"
                )
                return
            try:
                main.viewer.show_axis_gizmo(origin_m, direction)
            except Exception:
                pass
            main.statusBar().showMessage(
                "Step 2 of 2: click a flat face whose plane the oscillation "
                "should lie parallel to…"
            )

            def _on_proj_face_picked(proj_face_id: int) -> None:
                try:
                    main.viewer.enable_face_picking(main._on_face_picked)
                except Exception:
                    pass
                try:
                    faces = brep.faces()
                    f = next(face for face in faces if face.index == proj_face_id)
                    normal = tuple(float(c) for c in f.avg_normal)
                except Exception as exc:
                    QMessageBox.information(
                        main, "Vibration projection",
                        f"Could not read face {proj_face_id}:\n{exc}"
                    )
                    return
                from PySide6.QtCore import QTimer
                QTimer.singleShot(0, lambda: main._open_vibration_dialog(
                    origin_m, direction, normal,
                ))

            main.viewer.enable_face_picking(_on_proj_face_picked)

        self.viewer.enable_face_picking(_on_axis_face_picked)

    def _open_vibration_dialog(
        self,
        axis_origin_m: tuple[float, float, float],
        axis_direction: tuple[float, float, float],
        face_normal: tuple[float, float, float],
    ) -> None:
        from femas.ui.dialogs.vibration_setup import VibrationSetupDialog

        dlg = VibrationSetupDialog(
            self,
            axis_origin_m=axis_origin_m,
            axis_direction=axis_direction,
            face_normal=face_normal,
        )
        accepted = dlg.exec() == dlg.DialogCode.Accepted
        try:
            self.viewer.clear_axis_gizmo()
        except Exception:
            pass
        try:
            self.viewer.enable_face_picking(self._on_face_picked)
        except Exception:
            pass
        if not accepted:
            return
        setup = dlg.setup()
        if setup is None:
            return
        proj = setup.projection_direction()
        self.statusBar().showMessage(
            f"Vibration preview confirmed:  axis = "
            f"({setup.axis_direction[0]:.3f}, {setup.axis_direction[1]:.3f}, "
            f"{setup.axis_direction[2]:.3f})  projection = "
            f"({proj[0]:.3f}, {proj[1]:.3f}, {proj[2]:.3f})  "
            f"amp = {setup.amplitude_m * 1e3:.3f} mm  freq = {setup.frequency_hz:.2f} Hz"
        )

    def _get_or_create_default_load_case(self) -> str | None:
        """Return the id of the default LoadCase for the active part, creating one if absent."""
        if self.active_part_id is None:
            return None
        for lid, lc in self.project.load_cases.items():
            if lc.part_id == self.active_part_id:
                return lid
        from femas.core.project import LoadCase
        lc = LoadCase(name="Default", part_id=self.active_part_id, analysis_kind="linear_static")
        self.project.load_cases[lc.id] = lc
        return lc.id

    def _set_operating_temperature(self) -> None:
        from PySide6.QtWidgets import QInputDialog

        if self.active_part_id is None:
            QMessageBox.information(self, "No part", "Import a part first.")
            return
        lc_id = self._get_or_create_default_load_case()
        if lc_id is None:
            return
        lc = self.project.load_cases[lc_id]
        current_C = (lc.temperature_K - 273.15) if lc.temperature_K is not None else 25.0
        T_C, ok = QInputDialog.getDouble(
            self, "Operating Temperature",
            "Operating temperature for fatigue and creep analyses (°C):",
            value=current_C, minValue=-273.0, maxValue=2000.0, decimals=2,
        )
        if not ok:
            return
        lc.temperature_K = T_C + 273.15
        self.statusBar().showMessage(
            f"Operating temperature set to {T_C:.1f} °C ({lc.temperature_K:.2f} K) on '{lc.name}'"
        )
        self._refresh_tree()

    def _assign_material(self) -> None:
        if self.active_part_id is None:
            QMessageBox.information(self, "No part", "Import a part first.")
            return
        part = self.project.parts[self.active_part_id]
        # Combine built-in materials with any custom ones already on the project.
        all_materials = list(self.material_library.all())
        existing_ids = {m.id for m in all_materials}
        for mid, mat in self.project.materials.items():
            if mid not in existing_ids and hasattr(mat, "name"):
                all_materials.append(mat)

        dlg = MaterialPickerDialog(all_materials, self, current_id=part.material_id)
        if dlg.exec() != dlg.DialogCode.Accepted:
            return
        # Persist any new/edited materials onto the project so save/load works.
        for mid, mat in dlg.materials.items():
            self.project.materials[mid] = mat
        sel = dlg.selected_id()
        if sel is None:
            return
        part.material_id = sel
        mat = dlg.selected_material()
        self._refresh_tree()
        self.statusBar().showMessage(f"Assigned material: {mat.name if mat else sel}")

    def _run_linear_static(self) -> None:
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QCursor

        from femas.analysis.linear_static import run_linear_static
        from femas.solvers.calculix.runner import CalculixNotFound

        if self.active_part_id is None:
            QMessageBox.information(self, "No part", "Import a part first.")
            return
        part = self.project.parts[self.active_part_id]

        mesh = self._mesh_cache.get(self.active_part_id)
        if mesh is None:
            QMessageBox.information(self, "No mesh", "Generate a mesh first (Mesh → Generate Mesh).")
            return

        if part.material_id is None:
            QMessageBox.information(
                self,
                "No material",
                "Assign a material first (Physics → Assign Material to Active Part).",
            )
            return
        material_ref = self.project.materials.get(part.material_id)
        if material_ref is None:
            QMessageBox.warning(self, "Material missing", "Assigned material not found in project.")
            return

        # Apply temperature-dependent material properties.
        # If any active LoadCase for this part has a non-None temperature_K,
        # the material is adjusted via material.at_temperature(T_K) which
        # applies the standard linear knockdown (and polymer Tg collapse).
        # See KNOWN_ISSUES.md "Temperature dependence" section for citations.
        load_case_T_K = None
        for lc in self.project.load_cases.values():
            if lc.part_id == self.active_part_id and lc.temperature_K is not None:
                load_case_T_K = float(lc.temperature_K)
                break
        try:
            material = material_ref.at_temperature(load_case_T_K)
        except ValueError as exc:
            QMessageBox.warning(
                self,
                "Material above melt temperature",
                str(exc),
            )
            return
        T_msg = ""
        if load_case_T_K is not None:
            T_C = load_case_T_K - 273.15
            E_ratio = material.E / material_ref.E if material_ref.E > 0 else 1.0
            T_msg = (
                f"  •  T = {T_C:+.0f} °C  →  E = {material.E/1e9:.2f} GPa "
                f"({E_ratio*100:.0f}% of room-T)"
            )

        bcs = [
            bc for bc in self.project.boundary_conditions.values()
            if bc.part_id == self.active_part_id
        ]
        # Constraint check — accept the new "displacement" kind (post Phase A)
        # plus the legacy "fixed" / "prescribed_displacement" kinds for
        # compatibility with v1 saved files.
        constraint_kinds = {"displacement", "fixed", "prescribed_displacement"}
        if not any(bc.kind in constraint_kinds for bc in bcs):
            QMessageBox.warning(
                self,
                "Missing constraint",
                "At least one displacement constraint (fixed or prescribed) is required, "
                "otherwise the model is free-floating and the solve will diverge.",
            )
            return
        # Load check — accept force, pressure, rotation (centrifugal), or gravity
        load_kinds = {"force", "pressure", "rotation", "gravity"}
        if not any(bc.kind in load_kinds for bc in bcs):
            QMessageBox.warning(
                self, "Missing load",
                "Add at least one load (Force, Pressure, or Rotation) before solving.",
            )
            return

        # Rigid-body-mode pre-check. A rigid body has 6 modes (3 translation +
        # 3 rotation); if the total locked DOFs across all constraints is < 6
        # the stiffness matrix is rank-deficient. Counting rules:
        #   - face-mode lock with N DOFs locked → contributes N to the count
        #     (any single face-mode translation lock kills the matching
        #     translation rigid-body mode AND removes one rotation mode by
        #     pinning many nodes' coordinates in that direction)
        #   - point-mode lock with N DOFs locked + rotation lock(s) → contributes
        #     N (the *RIGID BODY MPC makes rotation locks meaningful at the
        #     reference point)
        #   - point-mode lock without rotation → DOFs only kill translation
        from femas.physics.boundary import DisplacementConstraint
        face_lock_count = 0
        point_dof_locks = 0
        rigid_body_locks = 0     # locks via *RIGID BODY MPC (each can be 1-6)
        for bc in bcs:
            if not isinstance(bc, DisplacementConstraint):
                continue
            n_dof = bc.total_locked_dofs
            if bc.has_rotation_lock:
                rigid_body_locks += n_dof
            elif bc.target_mode == "face":
                face_lock_count += n_dof
            else:
                # Point-mode: counted DOFs = locked-DOF-count × number of
                # target nodes. Two or more non-collinear pinned nodes with
                # 3 DOFs each (e.g., the rotation auto-pin's hub cluster)
                # kills all 6 rigid-body modes on its own. We cap the
                # contribution at 6 so a single very-multi-node point pin
                # doesn't dominate the heuristic.
                n_targets = max(1, len(bc.target_node_ids))
                point_dof_locks += min(6, n_dof * n_targets)
        # A whole-face translation lock pins the body in N translation DOFs *and*
        # removes the matching rotation rigid-body mode (N>=2 face locks pin two
        # translation directions for many nodes ⇒ rotations are also eliminated).
        # A *RIGID BODY 6-DOF point lock is sufficient on its own.
        sufficient = (
            rigid_body_locks >= 6
            or face_lock_count >= 2          # two-DOF whole-face lock pins all rotations
            or face_lock_count + point_dof_locks >= 6
        )
        if not sufficient:
            r = QMessageBox.warning(
                self, "Likely under-constrained",
                "The combined rigid-body lock count looks insufficient. A 3D rigid "
                "body has 6 modes (3 translations + 3 rotations); with fewer locks "
                "CalculiX's direct solver will crash on the singular stiffness "
                "matrix.\n\nRecommended: lock all 6 DOFs at one point with the "
                "'Lock all 6 (incastro)' preset (uses a *RIGID BODY MPC under the "
                "hood), or use a whole-face fixed support.\n\nContinue anyway?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if r != QMessageBox.StandardButton.Yes:
                return

        # Auto solver-method selection. CalculiX's direct solver (SPOOLES) is
        # RAM-bound; on a typical 16 GB workstation 100k+ nodes risks OOM on
        # a TET10 model. The iterative-Cholesky CG uses ~10x less memory at
        # the cost of slower convergence. Switch automatically.
        solver_method = "direct"
        if mesh.num_nodes > 100_000:
            solver_method = "iterative_cholesky"
        if mesh.num_nodes > 250_000:
            r = QMessageBox.warning(
                self, "Very large mesh",
                f"This mesh has {mesh.num_nodes} nodes ({mesh.num_elements} elements). "
                f"Even with the iterative solver the solve will be slow and may "
                f"struggle. Recommended: re-mesh with a larger element edge size.\n\n"
                f"Continue with the iterative solver?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes,
            )
            if r != QMessageBox.StandardButton.Yes:
                return

        self.statusBar().showMessage("Solving…")
        self.setCursor(QCursor(Qt.CursorShape.WaitCursor))
        try:
            result = run_linear_static(
                mesh=mesh,
                material=material,
                boundary_conditions=bcs,
                job_name=f"static_{part.name}",
                solver_method=solver_method,
            )
        except CalculixNotFound as e:
            self.unsetCursor()
            QMessageBox.critical(self, "CalculiX not found", str(e))
            return
        except Exception as e:  # noqa: BLE001
            self.unsetCursor()
            QMessageBox.critical(self, "Solve failed", str(e))
            return
        finally:
            self.unsetCursor()

        # Cache and visualize
        rid = self.active_part_id
        self.project.results[rid] = {
            "displacement": result.displacement,
            "von_mises_nodal": result.von_mises_nodal,
        }
        if result.stress_tensor_nodal is not None:
            self.project.results[rid]["stress_tensor_nodal"] = result.stress_tensor_nodal

        self.viewer.show_static_result(
            mesh,
            displacement=result.displacement,
            von_mises=result.von_mises_nodal,
            scalar_kind="von_mises",
        )
        # Cache for the display dropdown so the user can switch fields
        self._last_solved_mesh = mesh
        self._last_static_result = result
        self._update_display_dropdown(enabled=True)
        # Tell the warp slider what the auto-computed '1×' factor was. Use the
        # shared helper so the modal + static paths stay in sync.
        self._sync_warp_slider_to_current_view(mesh)

        max_vm = float(result.von_mises_nodal.max())
        max_disp = float(np.linalg.norm(result.displacement, axis=1).max())
        # Choose units that give a readable number: mm if > 0.01 mm, else μm or nm
        if max_disp >= 1e-5:
            disp_str = f"{max_disp*1e3:.4f} mm"
        elif max_disp >= 1e-8:
            disp_str = f"{max_disp*1e6:.3f} um"
        else:
            disp_str = f"{max_disp*1e9:.2f} nm"
        sf = (
            f"  •  SF={material.sigma_y / max_vm:.2f}"
            if material.sigma_y is not None and max_vm > 0
            else ""
        )
        # Compute warp ratio: how much we amplify the deformation for visibility
        wf = float(getattr(self.viewer, "_warp_factor_current", 0.0) or 0.0)
        warp_str = f"  •  warp x{wf:.0f}" if wf > 0 else ""

        # If there's a rotation load, decompose the displacement in cylindrical
        # coordinates about its axis. The user can then verify by-numbers that
        # the deformation is centrifugal-dominated (radial >> axial, tangential)
        # rather than relying on the warped visualization. Material-dependent
        # axial contribution is genuine Poisson contraction — for ν=0.36 (PLA)
        # the axial fraction is larger than for ν=0.30 (steel).
        from femas.physics.dynamics import RotationLoad
        rot_bc = next((bc for bc in bcs if isinstance(bc, RotationLoad)), None)
        cyl_str = ""
        if rot_bc is not None:
            cyl_str = _cylindrical_decomposition(
                result.displacement, mesh.nodes,
                rot_bc.axis_origin_m, rot_bc.axis_direction,
            )

        self.statusBar().showMessage(
            f"Solved [{material.name}].  "
            f"max sigma_vM = {max_vm/1e6:.1f} MPa  •  max |U| = {disp_str}"
            f"{sf}{T_msg}{warp_str}{cyl_str}"
        )

    def _run_cfd(self) -> None:
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QCursor

        from femas.analysis.cfd import (
            disk_seeds,
            estimate_drag,
            line_seeds,
            solve_panel_flow,
            trace_streamlines,
        )
        from femas.ui.dialogs.cfd_setup import CFDSetupDialog

        if self.active_part_id is None:
            QMessageBox.information(self, "No part", "Import a part first.")
            return
        mesh = self._mesh_cache.get(self.active_part_id)
        if mesh is None:
            QMessageBox.information(
                self, "No mesh",
                "Generate a mesh first — the CFD-lite panel solver uses the "
                "surface tessellation as panels.",
            )
            return

        dlg = CFDSetupDialog(self)
        if dlg.exec() != dlg.DialogCode.Accepted:
            return
        fluid = dlg.fluid()
        n_seeds = dlg.num_seeds

        self.statusBar().showMessage("Solving panel flow…")
        self.setCursor(QCursor(Qt.CursorShape.WaitCursor))
        try:
            sol = solve_panel_flow(
                mesh,
                free_stream=fluid.free_stream_velocity_m_s,
                density=fluid.density_kg_m3,
            )
        except Exception as e:  # noqa: BLE001
            self.unsetCursor()
            QMessageBox.critical(self, "CFD solve failed", str(e))
            return
        finally:
            self.unsetCursor()

        # Seed streamlines
        bbox_min = mesh.nodes.min(axis=0)
        bbox_max = mesh.nodes.max(axis=0)
        # Inflate the streamline bbox so streamlines have room to travel
        diag = float(np.linalg.norm(bbox_max - bbox_min))
        bbox_min = bbox_min - 1.0 * diag
        bbox_max = bbox_max + 1.0 * diag

        if fluid.inlet_radius_m > 0 and fluid.inlet_center_m is not None:
            normal = fluid.free_stream_velocity_m_s
            seeds = disk_seeds(
                fluid.inlet_center_m, normal, fluid.inlet_radius_m, n_seeds=n_seeds,
            )
        else:
            # Default: rake of seeds upstream of the part, perpendicular to U.
            U = np.asarray(fluid.free_stream_velocity_m_s, dtype=np.float64)
            U_dir = U / max(float(np.linalg.norm(U)), 1e-12)
            # Pick two in-plane axes perpendicular to U
            if abs(U_dir[0]) < 0.9:
                helper = np.array([1.0, 0.0, 0.0])
            else:
                helper = np.array([0.0, 1.0, 0.0])
            e1 = helper - U_dir * np.dot(helper, U_dir)
            e1 /= max(float(np.linalg.norm(e1)), 1e-12)
            center = (bbox_min + bbox_max) * 0.5 - U_dir * (diag * 0.6)
            seeds = line_seeds(
                tuple(center - e1 * (diag * 0.4)),
                tuple(center + e1 * (diag * 0.4)),
                n_seeds=n_seeds,
            )

        self.statusBar().showMessage(f"Tracing {len(seeds)} streamlines…")
        self.setCursor(QCursor(Qt.CursorShape.WaitCursor))
        try:
            polylines = trace_streamlines(
                sol.velocity_at, seeds, bbox_min, bbox_max,
                step_size=diag * 0.005, max_steps=600,
            )
        finally:
            self.unsetCursor()

        # Per-point velocity magnitudes for tube colouring
        velocities = []
        for poly in polylines:
            if poly.shape[0] >= 1:
                u = sol.velocity_at(poly)
                velocities.append(np.linalg.norm(u, axis=1))
            else:
                velocities.append(np.zeros(0))

        # Drag estimate
        drag = estimate_drag(
            sol.centroids, sol.normals, sol.areas,
            free_stream=fluid.free_stream_velocity_m_s,
            density=fluid.density_kg_m3,
            Cd=fluid.user_Cd if fluid.user_Cd is not None else 0.7,
            viscosity=fluid.dynamic_viscosity_pa_s,
            bbox_diag=diag,
        )

        self.viewer.show_streamlines(mesh, polylines, velocities)

        u_mag = float(np.linalg.norm(fluid.free_stream_velocity_m_s))
        Re_str = f", Re ≈ {drag.reynolds:.0f}" if drag.reynolds is not None else ""
        self.statusBar().showMessage(
            f"Flow done. {len(polylines)} streamlines  •  "
            f"frontal area {drag.frontal_area_m2*1e4:.1f} cm²  •  "
            f"D ≈ {drag.drag_force_n:.3f} N at U={u_mag:.1f} m/s, Cd={drag.Cd_used:.2f}"
            f"{Re_str}"
        )

    def _run_topology(self) -> None:
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QCursor

        from femas.analysis.topology import (
            PreserveRegion,
            SimpInputs,
            compute_design_mask,
            project_bcs_to_simp_inputs,
            run_simp,
        )
        from femas.ui.dialogs.topology_preserve import TopologyPreserveDialog
        from femas.ui.dialogs.topology_setup import TopologySetupDialog

        if self.active_part_id is None:
            QMessageBox.information(self, "No part", "Import a part first.")
            return
        part = self.project.parts[self.active_part_id]
        mesh = self._mesh_cache.get(self.active_part_id)
        if mesh is None:
            QMessageBox.information(self, "No mesh", "Generate a mesh first.")
            return
        if part.material_id is None:
            QMessageBox.information(self, "No material", "Assign a material first.")
            return
        material = self.project.materials.get(part.material_id)

        bcs = [
            bc for bc in self.project.boundary_conditions.values()
            if bc.part_id == self.active_part_id
        ]
        if not bcs:
            QMessageBox.information(
                self, "No BCs",
                "Topology optimization needs at least one displacement constraint "
                "and one force load. Add BCs first.",
            )
            return

        dlg = TopologySetupDialog(self)
        if dlg.exec() != dlg.DialogCode.Accepted:
            return

        # Optional preserve regions — dialog is skippable (Cancel = no
        # preserved regions, full design domain).
        face_count = len(self._faces_cache.get(self.active_part_id) or [])
        preserve_dlg = TopologyPreserveDialog(self, face_count=face_count)
        regions: list[PreserveRegion] = []
        if preserve_dlg.exec() == preserve_dlg.DialogCode.Accepted:
            regions = preserve_dlg.regions()
        design_mask = compute_design_mask(mesh, regions) if regions else None
        if design_mask is not None:
            preserved = int((~design_mask).sum())
            total = int(design_mask.size)
            if preserved >= 0.95 * total:
                QMessageBox.warning(
                    self, "Almost everything preserved",
                    f"{preserved} of {total} elements would be forced solid "
                    f"({preserved/total*100:.1f}%). The optimizer has no design "
                    "freedom — reduce the depth or pick fewer faces.",
                )
                return
            self.statusBar().showMessage(
                f"Preserve regions: {preserved}/{total} elements forced solid "
                f"({preserved/total*100:.1f}%)"
            )

        try:
            fixed_dofs, fixed_values, F = project_bcs_to_simp_inputs(bcs, mesh)
        except Exception as e:  # noqa: BLE001
            QMessageBox.critical(self, "BC translation failed", str(e))
            return

        # Pre-flight validation: surface every common cause of a topology
        # crash with a clear message instead of letting SIMP detonate inside
        # the spsolve call.
        n_constraints = len(fixed_dofs)
        f_mag = float(np.linalg.norm(F))
        n_elements = int(mesh.num_elements)
        problems: list[str] = []
        if n_constraints == 0:
            problems.append(
                "  • No displacement constraints found. SIMP needs at least one "
                "fixed/prescribed BC to remove the rigid-body modes."
            )
        elif n_constraints < 6:
            problems.append(
                f"  • Only {n_constraints} DOF(s) constrained. A 3-D rigid body "
                "has 6 modes (3 translation + 3 rotation); fewer constraints "
                "leave the stiffness matrix rank-deficient and the linear solve "
                "produces garbage. Add a whole-face fixed support."
            )
        if f_mag == 0.0:
            problems.append(
                "  • No force load found. Topology optimization minimises "
                "compliance under load — without one, every density gives "
                "zero compliance and the optimizer has no signal. "
                "(Pressure and gravity body loads are NOT yet translated to "
                "SIMP inputs — use a force load on a face for now.)"
            )
        if n_elements > 100_000:
            problems.append(
                f"  • Mesh has {n_elements} elements. SIMP iterates O(100) "
                "linear solves; expect tens of minutes per run. Re-mesh "
                "coarser or commit to a long wait."
            )
        if problems:
            QMessageBox.warning(
                self, "Topology setup not solveable",
                "Cannot run topology optimization yet:\n\n"
                + "\n".join(problems)
                + "\n\nFix the issue(s) above and try again.",
            )
            return

        inputs = SimpInputs(
            fixed_dofs=fixed_dofs,
            fixed_values=fixed_values,
            forces=F,
            volume_fraction=dlg.volume_fraction,
            max_iterations=dlg.max_iterations,
            p_penalty=dlg.p,
            filter_radius_m=dlg.filter_radius_m,
            move_limit=dlg.move,
            density_design_mask=design_mask,
        )

        self.statusBar().showMessage(
            f"Topology: V_f={dlg.volume_fraction:.2f}, max_iter={dlg.max_iterations}…"
        )
        self.setCursor(QCursor(Qt.CursorShape.WaitCursor))

        last_msg: list[str] = [""]

        def progress(it, comp, vol):
            last_msg[0] = (
                f"Iter {it}: compliance={comp:.3e}, V_f={vol:.3f}"
            )
            self.statusBar().showMessage(last_msg[0])

        try:
            res = run_simp(
                mesh=mesh, material=material, inputs=inputs, progress_cb=progress
            )
        except Exception as e:  # noqa: BLE001
            import traceback
            self.unsetCursor()
            tb = traceback.format_exc()
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.Critical)
            box.setWindowTitle("Topology optimization failed")
            box.setText(
                f"SIMP raised an exception during iteration {len(last_msg[0])}.\n\n"
                f"{type(e).__name__}: {e}\n\n"
                "Common causes:\n"
                "  • Rigid-body modes left free → singular sparse matrix\n"
                "  • Filter radius too small → checkerboarding & numerical noise\n"
                "  • Volume fraction extreme (< 0.05 or > 0.95) → solver instability\n"
                "  • Out of memory on the in-process spsolve\n"
                "Try a fresh mesh + a fixed-support face + at least one force load."
            )
            box.setDetailedText(tb)
            box.exec()
            return
        finally:
            self.unsetCursor()

        # Cache + visualise
        self.viewer.show_density(mesh, res.rho, threshold=0.5)
        self.statusBar().showMessage(
            f"Topology done. {res.n_iterations} iters; compliance "
            f"{res.compliance_history[0]:.2e} → {res.compliance_history[-1]:.2e} "
            f"(–{(1 - res.compliance_history[-1]/res.compliance_history[0])*100:.1f}%)"
        )

    def _run_modal(self) -> None:
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QCursor
        from PySide6.QtWidgets import QInputDialog

        from femas.analysis.modal import run_modal
        from femas.solvers.calculix.runner import CalculixNotFound
        from femas.ui.dialogs.modal_setup import ModalSetupDialog

        if self.active_part_id is None:
            QMessageBox.information(self, "No part", "Import a part first.")
            return
        part = self.project.parts[self.active_part_id]
        mesh = self._mesh_cache.get(self.active_part_id)
        if mesh is None:
            QMessageBox.information(self, "No mesh", "Generate a mesh first.")
            return
        if part.material_id is None:
            QMessageBox.information(self, "No material", "Assign a material first.")
            return
        material = self.project.materials.get(part.material_id)
        bcs = [
            bc for bc in self.project.boundary_conditions.values()
            if bc.part_id == self.active_part_id
            and bc.kind in {"displacement", "fixed", "prescribed_displacement"}
        ]
        if not bcs:
            QMessageBox.warning(
                self, "Missing constraint",
                "Modal analysis needs at least one displacement constraint to "
                "remove rigid-body modes from the spectrum.",
            )
            return

        dlg = ModalSetupDialog(self)
        if dlg.exec() != dlg.DialogCode.Accepted:
            return
        n_modes = dlg.num_modes

        self.statusBar().showMessage(f"Solving for {n_modes} modes…")
        self.setCursor(QCursor(Qt.CursorShape.WaitCursor))
        try:
            modal = run_modal(
                mesh=mesh,
                material=material,
                boundary_conditions=bcs,
                n_modes=n_modes,
                job_name=f"modal_{part.name}",
            )
        except CalculixNotFound as e:
            self.unsetCursor()
            QMessageBox.critical(self, "CalculiX not found", str(e))
            return
        except Exception as e:  # noqa: BLE001
            self.unsetCursor()
            QMessageBox.critical(self, "Modal solve failed", str(e))
            return
        finally:
            self.unsetCursor()

        # Cache and display
        self._last_modal_mesh = mesh
        self._last_modal = modal
        # Show first mode immediately
        self.viewer.show_mode_shape(mesh, modal.mode_shapes[0], float(modal.frequencies_hz[0]), 1)
        # Sync the warp slider's unit factor to this mode's scale so that
        # subsequent slider movements scale the mode shape correctly. Without
        # this, the slider still uses the previous static-solve scale, which
        # for a unit-normalised mode shape (values ~1) times a static factor
        # (often ~10k+) produces wildly distorted, tilted-looking displays.
        self._sync_warp_slider_to_current_view(mesh)
        # Reset static caches — display dropdown should NOT show the previous
        # static result as if it were the current view, and the warp slider
        # should not silently pull in the static displacement.
        self._last_solved_mesh = mesh
        self._last_static_result = None
        self._update_display_dropdown(enabled=False)

        # Let the user pick a mode by index
        freq_lines = "\n".join(
            f"  Mode {i+1}:  {f:>10.2f} Hz" for i, f in enumerate(modal.frequencies_hz)
        )
        idx, ok = QInputDialog.getInt(
            self, "Modal results",
            f"Found {n_modes} modes:\n{freq_lines}\n\nWhich mode to display?",
            value=1, minValue=1, maxValue=n_modes, step=1,
        )
        if ok:
            self.viewer.show_mode_shape(
                mesh,
                modal.mode_shapes[idx - 1],
                float(modal.frequencies_hz[idx - 1]),
                idx,
            )
            # Re-sync the slider for the new mode's scale (each mode has its
            # own |U|max, hence its own auto-warp factor).
            self._sync_warp_slider_to_current_view(mesh)
            self.statusBar().showMessage(
                f"Mode {idx}: {modal.frequencies_hz[idx-1]:.2f} Hz"
            )

    def _run_fatigue(self) -> None:
        from femas.analysis.fatigue.creep import evaluate_creep
        from femas.analysis.fatigue.sn import evaluate_sn, signed_von_mises
        from femas.analysis.fatigue.thermal import (
            constrained_thermal_strain,
            evaluate_coffin_manson,
        )
        from femas.ui.dialogs.fatigue_setup import FatigueSetupDialog

        if self.active_part_id is None:
            QMessageBox.information(self, "No part", "Import a part first.")
            return
        part = self.project.parts[self.active_part_id]

        result_blob = self.project.results.get(self.active_part_id)
        if result_blob is None or "von_mises_nodal" not in result_blob:
            QMessageBox.information(
                self,
                "No static result",
                "Run a linear static analysis first (Solve → Run Linear Static).",
            )
            return
        if part.material_id is None:
            QMessageBox.information(self, "No material", "Assign a material first.")
            return
        material = self.project.materials.get(part.material_id)
        mesh = self._mesh_cache.get(self.active_part_id)
        if mesh is None:
            QMessageBox.information(self, "No mesh", "Generate a mesh first.")
            return

        dlg = FatigueSetupDialog(self)
        if dlg.exec() != dlg.DialogCode.Accepted:
            return

        kind = dlg.kind
        vm = result_blob["von_mises_nodal"]
        stress_tensor = result_blob.get("stress_tensor_nodal")

        try:
            if kind == "sn":
                if material.sn_curve is None:
                    QMessageBox.warning(
                        self, "Missing data",
                        f"Material '{material.name}' has no S-N curve."
                    )
                    return
                # Use signed von Mises if we have the stress tensor; else fall back to vM.
                sigma_a = signed_von_mises(stress_tensor) if stress_tensor is not None else vm
                params = dlg.sn_params
                res = evaluate_sn(
                    sigma_a=sigma_a,
                    sigma_m=params["sigma_m"],
                    material=material,
                    correction=params["correction"],
                    design_N=params["design_N"],
                )
                # Visualize log10(N_f); inf nodes get 99 (plot legend extreme).
                Nf = np.where(np.isfinite(res.cycles_to_failure), res.cycles_to_failure, 1e99)
                logN = np.log10(np.maximum(Nf, 1.0))
                self.viewer.show_result(mesh, logN, scalar_name="log10 N_f (S-N)")
                self.statusBar().showMessage(
                    f"S-N done. Min N_f = {res.cycles_to_failure.min():.2e} cycles "
                    f"({params['correction']}); min SF = {res.safety_factor.min():.2f}"
                )

            elif kind == "thermal":
                if material.coffin_manson is None:
                    QMessageBox.warning(
                        self, "Missing data",
                        f"Material '{material.name}' has no Coffin-Manson parameters."
                    )
                    return
                params = dlg.thermal_params
                if params["source"] == "uniform_dT":
                    if material.alpha is None:
                        QMessageBox.warning(
                            self, "Missing data",
                            f"Material '{material.name}' has no thermal expansion α; "
                            "cannot compute Δε from ΔT.",
                        )
                        return
                    de = constrained_thermal_strain(params["delta_T"], material.alpha)
                    de = np.full(vm.shape, float(de[0]))
                else:
                    de = vm / material.E
                res = evaluate_coffin_manson(de, material)
                Nf = np.where(np.isfinite(res.cycles_to_failure), res.cycles_to_failure, 1e99)
                logN = np.log10(np.maximum(Nf, 1.0))
                self.viewer.show_result(mesh, logN, scalar_name="log10 N_f (Coffin-Manson)")
                self.statusBar().showMessage(
                    f"Coffin-Manson done. Min N_f = {res.cycles_to_failure.min():.2e} cycles"
                )

            elif kind == "creep":
                if material.larson_miller is None:
                    QMessageBox.warning(
                        self, "Missing data",
                        f"Material '{material.name}' has no Larson-Miller parameters."
                    )
                    return
                params = dlg.creep_params
                # If a default LoadCase has a temperature set, prefer it over
                # the dialog input (the user explicitly committed it via
                # Physics → Set Operating Temperature).
                lc_id = next(
                    (lid for lid, lc in self.project.load_cases.items()
                     if lc.part_id == self.active_part_id and lc.temperature_K is not None),
                    None,
                )
                if lc_id is not None:
                    T_K = float(self.project.load_cases[lc_id].temperature_K)
                else:
                    T_K = params["T_K"]
                # Use vm as the stress driver; positive only (creep on tensile)
                stress_creep = np.maximum(vm, 1.0)
                res = evaluate_creep(stress_creep, T_K, material)
                # Visualize log10(t_rupture in hours).
                t_h = res.t_rupture_hours
                log_t = np.log10(np.maximum(t_h, 1e-3))
                self.viewer.show_result(mesh, log_t, scalar_name="log10 t_rupture (h)")
                self.statusBar().showMessage(
                    f"Creep done. Min t_rupture = {res.t_rupture_hours.min():.2e} h "
                    f"at T = {T_K - 273.15:.1f} °C"
                )

        except Exception as e:  # noqa: BLE001
            QMessageBox.critical(self, "Fatigue analysis failed", str(e))

    # ----- tree ops -----

    def _refresh_tree(self) -> None:
        self.tree.set_project(self.project)

    def _on_tree_activated(self, eid: str) -> None:
        if eid in self.project.parts:
            p = self.project.parts[eid]
            self.props.show_text(f"Part: {p.name}\nSource: {p.source_path}")
        elif eid in self.project.materials:
            m = self.project.materials[eid]
            text = (
                f"Material: {m.name}\n"
                f"Category: {m.category}\n"
                f"E = {m.E/1e9:.1f} GPa\n"
                f"ν = {m.nu:.3f}\n"
                f"ρ = {m.rho:.0f} kg/m³"
            )
            if m.sigma_y is not None:
                text += f"\nσ_y = {m.sigma_y/1e6:.0f} MPa"
            if m.sigma_u is not None:
                text += f"\nσ_u = {m.sigma_u/1e6:.0f} MPa"
            self.props.show_text(text)
        elif eid in self.project.boundary_conditions:
            # Double-click on a BC opens the editor with the existing BC pre-filled,
            # so the user can change DOF locks, switch face/point mode, or re-pick
            # the point.
            bc = self.project.boundary_conditions[eid]
            face_id = bc.face_ids[0] if bc.face_ids else self.selected_face_id
            if face_id < 0:
                self.props.show_text(f"BC: {bc.name}\n(no face_id stored — cannot edit)")
                return
            self._open_bc_dialog(face_id, existing=bc)

    def _on_tree_delete(self, category: str, eid: str) -> None:
        """Right-click → Delete (or Delete key) on the project tree.

        Cascading rules:
        - Deleting a Part wipes its dependent BCs and load cases.
        - Deleting a Material only succeeds if no Part references it; otherwise
          we show a message naming the dependent parts.
        - BCs and load cases delete in isolation (no cascade).
        """
        from femas.ui.tree_panel import (
            CATEGORY_BCS,
            CATEGORY_LOAD_CASES,
            CATEGORY_MATERIALS,
            CATEGORY_PARTS,
        )

        if category == CATEGORY_BCS:
            bc = self.project.boundary_conditions.get(eid)
            if bc is None:
                return
            r = QMessageBox.question(
                self, "Delete BC",
                f"Delete boundary condition '{bc.name}'?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if r != QMessageBox.StandardButton.Yes:
                return
            del self.project.boundary_conditions[eid]
            self.statusBar().showMessage(f"Deleted BC: {bc.name}")

        elif category == CATEGORY_LOAD_CASES:
            lc = self.project.load_cases.get(eid)
            if lc is None:
                return
            r = QMessageBox.question(
                self, "Delete Load Case",
                f"Delete load case '{lc.name}'?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if r != QMessageBox.StandardButton.Yes:
                return
            del self.project.load_cases[eid]
            self.statusBar().showMessage(f"Deleted load case: {lc.name}")

        elif category == CATEGORY_MATERIALS:
            mat = self.project.materials.get(eid)
            if mat is None:
                return
            # Refuse if a Part references it
            dependents = [
                p.name for p in self.project.parts.values()
                if getattr(p, "material_id", None) == eid
            ]
            if dependents:
                QMessageBox.warning(
                    self, "Material in use",
                    f"Cannot delete material '{mat.name}' — it is assigned to:\n"
                    + "\n".join(f"  • {n}" for n in dependents)
                    + "\n\nReassign or delete those parts first."
                )
                return
            r = QMessageBox.question(
                self, "Delete Material",
                f"Delete material '{mat.name}'?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if r != QMessageBox.StandardButton.Yes:
                return
            del self.project.materials[eid]
            self.statusBar().showMessage(f"Deleted material: {mat.name}")

        elif category == CATEGORY_PARTS:
            part = self.project.parts.get(eid)
            if part is None:
                return
            n_bcs = sum(
                1 for bc in self.project.boundary_conditions.values()
                if bc.part_id == eid
            )
            n_lcs = sum(
                1 for lc in self.project.load_cases.values()
                if lc.part_id == eid
            )
            r = QMessageBox.question(
                self, "Delete Part",
                f"Delete part '{part.name}'?\n\n"
                f"This will also remove {n_bcs} BC(s) and {n_lcs} load case(s) "
                f"that reference this part.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if r != QMessageBox.StandardButton.Yes:
                return
            # Cascade
            for bid in [b.id for b in list(self.project.boundary_conditions.values())
                        if b.part_id == eid]:
                del self.project.boundary_conditions[bid]
            for lid in [l.id for l in list(self.project.load_cases.values())
                        if l.part_id == eid]:
                del self.project.load_cases[lid]
            # Drop the part itself
            del self.project.parts[eid]
            # Drop caches
            self._faces_cache.pop(eid, None)
            self._mesh_cache.pop(eid, None)
            self.project.breps.pop(eid, None)
            if hasattr(self.project, "meshes"):
                self.project.meshes.pop(eid, None)
            if self.active_part_id == eid:
                self.active_part_id = None
                self.viewer.clear()
            self.statusBar().showMessage(f"Deleted part: {part.name}")

        self._refresh_tree()

    # ----- misc -----

    def _show_about(self) -> None:
        QMessageBox.information(
            self,
            "About",
            "FEM Analysis Simplified\nv0.1.0 — early development\n\n"
            "Linear static + fatigue on imported CAD parts.",
        )
