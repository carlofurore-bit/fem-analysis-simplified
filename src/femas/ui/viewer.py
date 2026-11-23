"""3D viewer wrapper around pyvistaqt.

For v1 the viewer exposes:
- show_triangulated / show_mesh_surface / show_result hooks
- face picking via plain left-click (Qt event filter on the QtInteractor)
- BC glyph overlay (arrows for force, anchors for fixed)
- camera reset
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtWidgets import QVBoxLayout, QWidget
from pyvistaqt import QtInteractor


class Viewer(QWidget):
    """Embeddable 3D viewer."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.plotter = QtInteractor(self)
        layout.addWidget(self.plotter.interactor)

        self.plotter.set_background("white")
        self.plotter.show_axes()
        self.plotter.add_text(
            "Drop a STEP file or use File > Import…",
            position="upper_edge",
            font_size=10,
            color="gray",
        )

        self._face_pick_callback: Callable[[int], None] | None = None
        self._point_pick_callback: Callable[[int], None] | None = None
        self._point_pick_restrict_face_id: int | None = None
        self._point_marker_actor = None          # small sphere showing the snapped point
        self._current_mesh = None                # the active MeshData, for picking + BC glyphs
        self._highlight_actor = None             # face highlight overlay
        self._bc_actors: list = []               # actors representing BC glyphs
        self._axis_gizmo_actors: list = []       # actors for the rotation-axis arrow
        self._animation_timer = None             # QTimer used for motion preview
        self._animation_actor = None             # the displaced mesh actor during preview
        self._animation_base_points: np.ndarray | None = None   # rest-state node coords
        self._animation_polydata = None          # the PolyData whose .points we update in-place

    def reset_camera(self) -> None:
        self.plotter.reset_camera()

    def clear(self) -> None:
        self.plotter.clear()
        self.plotter.show_axes()
        self._current_mesh = None
        self._highlight_actor = None
        self._bc_actors = []
        self._axis_gizmo_actors = []
        # If an animation was in progress, drop the references; the timer
        # callback will short-circuit on next tick (polydata is None).
        if self._animation_timer is not None:
            try:
                self._animation_timer.stop()
            except Exception:
                pass
            self._animation_timer = None
        self._animation_actor = None
        self._animation_polydata = None
        self._animation_base_points = None

    def show_triangulated(self, points, triangles, face_ids=None) -> None:
        """Display a triangulated B-rep surface (used for visualizing imported CAD).

        Args:
            points: (P, 3) node coordinates in metres.
            triangles: (T, 3) connectivity into points.
            face_ids: optional (T,) integer scalar for coloring by source face.
        """
        import numpy as np
        import pyvista as pv

        n_tri = triangles.shape[0]
        faces_pv = np.hstack(
            [np.full((n_tri, 1), 3, dtype=np.int64), triangles.astype(np.int64)]
        ).flatten()
        surf = pv.PolyData(points, faces_pv)
        if face_ids is not None:
            surf["face_id"] = face_ids

        self.plotter.clear()
        self.plotter.show_axes()
        self.plotter.add_mesh(
            surf,
            color="lightsteelblue" if face_ids is None else None,
            scalars="face_id" if face_ids is not None else None,
            show_edges=False,
            smooth_shading=True,
        )
        self.plotter.reset_camera()

    def show_mesh_surface(self, mesh) -> None:
        """Display the surface of a tet mesh, colored by source-face id.

        Args:
            mesh: a `femas.mesh.mesh_data.MeshData` instance.
        """
        import pyvista as pv

        if not mesh.surface_groups:
            return
        tris = []
        face_ids = []
        for fid, group in mesh.surface_groups.items():
            # group is (T, 3) for TRI3 or (T, 6) for TRI6 — corner nodes are the first 3.
            corner_tris = group[:, :3]
            tris.append(corner_tris)
            face_ids.append(np.full(corner_tris.shape[0], fid, dtype=np.int32))
        tris_arr = np.vstack(tris).astype(np.int64)
        face_id_arr = np.concatenate(face_ids)

        n_tri = tris_arr.shape[0]
        faces_pv = np.hstack([np.full((n_tri, 1), 3, dtype=np.int64), tris_arr]).flatten()
        surf = pv.PolyData(mesh.nodes, faces_pv)
        surf["face_id"] = face_id_arr

        self.plotter.clear()
        self.plotter.show_axes()
        self._current_mesh = mesh
        self._surface_polydata = surf
        self._highlight_actor = None
        self._bc_actors = []
        self.plotter.add_mesh(
            surf,
            scalars="face_id",
            show_edges=True,
            edge_color="black",
            line_width=0.3,
            cmap="tab20",
            show_scalar_bar=False,
        )
        self.plotter.reset_camera()

    # ---- face picking & highlight -----------------------------------

    def enable_face_picking(self, callback: Callable[[int], None]) -> None:
        """Click a face with the left mouse button to select it.

        A single left-click picks the cell under the cursor; left-drag still
        rotates the camera. We **monkey-patch** ``mousePressEvent`` and
        ``mouseReleaseEvent`` on the QtInteractor widget — Qt calls these
        methods directly on the widget, with no event-filter chain to navigate
        and no chance for pyvistaqt's internal event routing to swallow them.
        After our hook runs we always invoke the original method, so VTK's
        camera-orbit handler remains in charge of dragging.

        Click vs drag is distinguished by a 5 px movement threshold between
        press and release. The picker uses the render window's actual pixel
        size for the Qt → VTK y-flip (DPI scaling can desync widget.height()
        from the OpenGL viewport size, which would deflect the pick ray to
        the wrong place).
        """
        from vtkmodules.vtkRenderingCore import vtkCellPicker

        self._face_pick_callback = callback
        if not hasattr(self, "_cell_picker"):
            self._cell_picker = vtkCellPicker()
            self._cell_picker.SetTolerance(0.0025)

        widget: QWidget = self.plotter

        # Restore any previously-installed monkey patch
        for attr in ("_orig_mousePressEvent", "_orig_mouseReleaseEvent"):
            saved = getattr(self, attr, None)
            if saved is not None:
                target = "mousePressEvent" if "Press" in attr else "mouseReleaseEvent"
                setattr(widget, target, saved)
                setattr(self, attr, None)

        viewer = self
        viewer._press_pos: tuple[float, float] | None = None
        DRAG_THRESHOLD = 5.0

        # Capture originals so we can chain to them
        orig_press = widget.mousePressEvent
        orig_release = widget.mouseReleaseEvent
        self._orig_mousePressEvent = orig_press
        self._orig_mouseReleaseEvent = orig_release

        def _new_press(ev):
            if ev.button() == Qt.MouseButton.LeftButton:
                p = ev.position()
                viewer._press_pos = (p.x(), p.y())
            orig_press(ev)

        def _new_release(ev):
            if ev.button() == Qt.MouseButton.LeftButton:
                press = viewer._press_pos
                viewer._press_pos = None
                if press is not None:
                    p = ev.position()
                    if (
                        abs(p.x() - press[0]) <= DRAG_THRESHOLD
                        and abs(p.y() - press[1]) <= DRAG_THRESHOLD
                    ):
                        viewer._do_face_pick(int(p.x()), int(p.y()))
            orig_release(ev)

        # Bind the closures as bound methods on the widget instance.
        widget.mousePressEvent = _new_press
        widget.mouseReleaseEvent = _new_release

    def _to_device_coords(self, qt_x: int, qt_y: int) -> tuple[int, int]:
        """Translate Qt logical pixels to VTK device pixels (flipping y).

        On high-DPI displays, Qt reports logical pixels (e.g. 800 px) but VTK
        uses the OpenGL viewport's device pixels (e.g. 1600 px) — they differ
        by `devicePixelRatio`. Picking with the wrong scale silently misses
        the intended target by up to 2x.
        """
        renderer = self.plotter.renderer
        win = renderer.GetRenderWindow()
        vw, vh = win.GetSize()
        ratio = float(self.plotter.devicePixelRatio()) or 1.0
        device_x = int(round(qt_x * ratio))
        device_y = vh - int(round(qt_y * ratio))
        device_x = max(0, min(vw - 1, device_x))
        device_y = max(0, min(vh - 1, device_y))
        return device_x, device_y

    def _do_face_pick(self, qt_x: int, qt_y: int) -> None:
        """Cell-pick at Qt screen coordinates and dispatch the face_id callback.

        If the viewer is in point-pick mode (``_point_pick_callback`` set), the
        click is routed to the point picker instead so the same left-click does
        the right thing in both modes.
        """
        if self._point_pick_callback is not None:
            self._do_point_pick(qt_x, qt_y)
            return
        device_x, device_y = self._to_device_coords(qt_x, qt_y)
        self._cell_picker.Pick(device_x, device_y, 0, self.plotter.renderer)
        cell_id = self._cell_picker.GetCellId()
        if cell_id < 0:
            return
        actor = self._cell_picker.GetActor()
        if actor is None:
            return
        mapper = actor.GetMapper()
        if mapper is None:
            return
        polydata = mapper.GetInput()
        if polydata is None:
            return
        arr = polydata.GetCellData().GetArray("face_id")
        if arr is None:
            return
        try:
            face_id = int(arr.GetValue(cell_id))
        except Exception:
            return
        self.highlight_face(face_id)
        cb = self._face_pick_callback
        if cb is not None:
            cb(face_id)

    def highlight_face(self, face_id: int, color: str = "red", opacity: float = 0.6) -> None:
        """Overlay the chosen face in red on top of the meshed surface.

        The overlay actor is **not pickable** — otherwise it would shadow the
        underlying mesh and subsequent clicks would always hit the overlay
        (which has no `face_id` cell data), producing intermittent failures.
        """
        import pyvista as pv

        if self._current_mesh is None:
            return
        group = self._current_mesh.surface_groups.get(face_id)
        if group is None:
            return
        if self._highlight_actor is not None:
            try:
                self.plotter.remove_actor(self._highlight_actor)
            except Exception:
                pass
            self._highlight_actor = None

        corner_tris = group[:, :3].astype(np.int64)
        n_tri = corner_tris.shape[0]
        faces_pv = np.hstack([np.full((n_tri, 1), 3, dtype=np.int64), corner_tris]).flatten()
        sub = pv.PolyData(self._current_mesh.nodes, faces_pv)
        self._highlight_actor = self.plotter.add_mesh(
            sub, color=color, opacity=opacity, show_edges=False, lighting=False
        )
        try:
            self._highlight_actor.SetPickable(False)
        except Exception:
            pass

    def clear_highlight(self) -> None:
        if self._highlight_actor is not None:
            try:
                self.plotter.remove_actor(self._highlight_actor)
            except Exception:
                pass
            self._highlight_actor = None

    # ---- point picking ----------------------------------------------

    def enable_point_picking(
        self,
        callback: Callable[[int], None],
        restrict_to_face_id: int | None = None,
    ) -> None:
        """Arm a one-shot point-pick mode.

        The next left-click is interpreted as a point pick: we cast a cell
        pick at the click coordinates, identify the nearest mesh node on the
        clicked surface (optionally constrained to a single face), draw a small
        sphere at that node, and call `callback(node_id)`.

        After the callback fires, the viewer reverts to face-pick mode (so a
        subsequent click again selects faces).
        """
        self._point_pick_callback = callback
        self._point_pick_restrict_face_id = restrict_to_face_id

    def cancel_point_picking(self) -> None:
        """Abort the armed point-pick without selecting a node."""
        self._point_pick_callback = None
        self._point_pick_restrict_face_id = None

    def show_point_marker(self, node_id: int, radius_factor: float = 0.012) -> None:
        """Draw a small sphere at the given mesh node."""
        import pyvista as pv

        if self._current_mesh is None:
            return
        if self._point_marker_actor is not None:
            try:
                self.plotter.remove_actor(self._point_marker_actor)
            except Exception:
                pass
            self._point_marker_actor = None
        coord = tuple(float(c) for c in self._current_mesh.nodes[node_id])
        bbox = self._current_mesh.nodes.max(axis=0) - self._current_mesh.nodes.min(axis=0)
        radius = float(np.linalg.norm(bbox)) * radius_factor
        sphere = pv.Sphere(radius=radius, center=coord)
        self._point_marker_actor = self.plotter.add_mesh(
            sphere, color="dodgerblue", lighting=True
        )
        try:
            self._point_marker_actor.SetPickable(False)
        except Exception:
            pass

    def clear_point_marker(self) -> None:
        if self._point_marker_actor is not None:
            try:
                self.plotter.remove_actor(self._point_marker_actor)
            except Exception:
                pass
            self._point_marker_actor = None

    def _do_point_pick(self, qt_x: int, qt_y: int) -> None:
        """Resolve a click to the nearest mesh node and invoke the callback."""
        if self._current_mesh is None:
            self._point_pick_callback = None
            return
        device_x, device_y = self._to_device_coords(qt_x, qt_y)
        renderer = self.plotter.renderer
        # Re-use the cell picker (already constructed in enable_face_picking)
        if not hasattr(self, "_cell_picker"):
            from vtkmodules.vtkRenderingCore import vtkCellPicker
            self._cell_picker = vtkCellPicker()
            self._cell_picker.SetTolerance(0.0025)
        self._cell_picker.Pick(device_x, device_y, 0, renderer)
        cell_id = self._cell_picker.GetCellId()
        if cell_id < 0:
            return
        actor = self._cell_picker.GetActor()
        if actor is None:
            return
        mapper = actor.GetMapper()
        if mapper is None:
            return
        polydata = mapper.GetInput()
        if polydata is None:
            return
        # Pick gives the world-coordinate hit point; find nearest node
        hit = self._cell_picker.GetPickPosition()
        nodes = self._current_mesh.nodes

        if self._point_pick_restrict_face_id is not None:
            grp = self._current_mesh.surface_groups.get(self._point_pick_restrict_face_id)
            if grp is None:
                return
            candidate_node_ids = np.unique(grp[:, :3].ravel())
            # Validate the picked cell's face_id matches if there's a face_id array
            face_arr = polydata.GetCellData().GetArray("face_id")
            if face_arr is not None:
                hit_face = int(face_arr.GetValue(cell_id))
                if hit_face != self._point_pick_restrict_face_id:
                    # Click landed on a different face — ignore
                    return
        else:
            candidate_node_ids = np.arange(len(nodes), dtype=np.int64)

        candidate_coords = nodes[candidate_node_ids]
        d2 = np.sum((candidate_coords - np.array(hit)) ** 2, axis=1)
        nearest = int(candidate_node_ids[np.argmin(d2)])

        # Disarm BEFORE invoking the callback so a re-arm inside the callback works
        cb = self._point_pick_callback
        self._point_pick_callback = None
        self._point_pick_restrict_face_id = None

        self.show_point_marker(nearest)
        if cb is not None:
            cb(nearest)

    # ---- BC glyphs --------------------------------------------------

    def clear_bc_glyphs(self) -> None:
        for actor in self._bc_actors:
            try:
                self.plotter.remove_actor(actor)
            except Exception:
                pass
        self._bc_actors = []

    def show_bcs(self, bcs, faces_info: dict[int, tuple[float, tuple[float, float, float]]]) -> None:
        """Draw glyphs for a collection of BCs.

        Args:
            bcs: iterable of BoundaryCondition.
            faces_info: maps face_id -> (area_m2, centroid_m). Centroid is used
                as the glyph anchor point.
        """
        import pyvista as pv

        from femas.physics.boundary import DisplacementConstraint, ForceLoad, PressureLoad

        self.clear_bc_glyphs()
        if self._current_mesh is None:
            return
        bbox = self._current_mesh.nodes.max(axis=0) - self._current_mesh.nodes.min(axis=0)
        scale = float(np.linalg.norm(bbox)) * 0.05    # 5% of diagonal

        for bc in bcs:
            # Choose anchor: face centroid OR the picked node, depending on mode
            anchors: list[tuple[float, float, float]] = []
            if getattr(bc, "target_mode", "face") == "point" and getattr(bc, "target_node_ids", []):
                node_id = int(bc.target_node_ids[0])
                if 0 <= node_id < len(self._current_mesh.nodes):
                    anchors.append(tuple(float(c) for c in self._current_mesh.nodes[node_id]))
            else:
                for fid in bc.face_ids:
                    info = faces_info.get(fid)
                    if info is None:
                        continue
                    _area, c = info
                    anchors.append(c)

            for c in anchors:
                actor = None
                if isinstance(bc, DisplacementConstraint):
                    sphere = pv.Sphere(radius=scale * 0.3, center=c)
                    actor = self.plotter.add_mesh(sphere, color="seagreen")
                elif isinstance(bc, ForceLoad):
                    mag = bc.magnitude()
                    if mag <= 0:
                        continue
                    direction = (bc.fx / mag, bc.fy / mag, bc.fz / mag)
                    arrow = pv.Arrow(
                        start=(c[0] - direction[0] * scale,
                               c[1] - direction[1] * scale,
                               c[2] - direction[2] * scale),
                        direction=direction,
                        scale=scale,
                    )
                    actor = self.plotter.add_mesh(arrow, color="crimson")
                elif isinstance(bc, PressureLoad):
                    arrow = pv.Arrow(
                        start=(c[0], c[1], c[2]),
                        direction=(0, 0, -1),
                        scale=scale * 0.7,
                    )
                    actor = self.plotter.add_mesh(arrow, color="goldenrod")
                if actor is not None:
                    # Glyphs must not be pickable — they sit in front of the
                    # mesh and would shadow the face the BC was applied to.
                    try:
                        actor.SetPickable(False)
                    except Exception:
                        pass
                    self._bc_actors.append(actor)

    def show_streamlines(
        self,
        mesh,
        polylines: list,
        velocities: list,
        tube_radius_factor: float = 0.005,
        show_part: bool = True,
    ) -> None:
        """Display streamlines as colored tubes over the (translucent) part.

        Args:
            mesh: MeshData (for the part outline)
            polylines: list of (M_i, 3) numpy arrays — streamline point sequences
            velocities: list of (M_i,) numpy arrays — |u| along each streamline
                        (used to colour the tubes)
            tube_radius_factor: tube radius as a fraction of bbox diagonal
            show_part: render the part as a translucent grey surface beneath
        """
        import pyvista as pv

        self.plotter.clear()
        self.plotter.show_axes()
        self._current_mesh = mesh
        self._highlight_actor = None
        self._bc_actors = []

        bbox = mesh.nodes.max(axis=0) - mesh.nodes.min(axis=0)
        diag = float(np.linalg.norm(bbox))
        tube_radius = max(diag * tube_radius_factor, 1e-6)

        if show_part and mesh.surface_groups:
            tris = []
            for fid, grp in mesh.surface_groups.items():
                tris.append(grp[:, :3])
            tris_arr = np.vstack(tris).astype(np.int64)
            n_tri = tris_arr.shape[0]
            faces_pv = np.hstack(
                [np.full((n_tri, 1), 3, dtype=np.int64), tris_arr]
            ).flatten()
            part = pv.PolyData(mesh.nodes, faces_pv)
            self.plotter.add_mesh(
                part, color="lightsteelblue", opacity=0.45, smooth_shading=True,
                show_edges=False,
            )

        # Render each streamline. We collect them into a single PolyData with
        # a 'velocity' point-data scalar so pyvista can use a unified scalar bar.
        all_pts: list[np.ndarray] = []
        all_lines: list[int] = []
        all_vmag: list[float] = []
        offset = 0
        for pts, vels in zip(polylines, velocities):
            n = pts.shape[0]
            if n < 2:
                continue
            all_pts.append(pts)
            # VTK polyline format: [n, p0, p1, ..., p_{n-1}]
            all_lines.append(n)
            for k in range(n):
                all_lines.append(offset + k)
            all_vmag.extend(vels.tolist())
            offset += n

        if not all_pts:
            self.plotter.reset_camera()
            return

        all_pts_arr = np.vstack(all_pts).astype(np.float64)
        lines_arr = np.asarray(all_lines, dtype=np.int64)
        vel_arr = np.asarray(all_vmag, dtype=np.float64)

        poly = pv.PolyData()
        poly.points = all_pts_arr
        poly.lines = lines_arr
        poly["|u| (m/s)"] = vel_arr

        try:
            tubes = poly.tube(radius=tube_radius)
            self.plotter.add_mesh(
                tubes,
                scalars="|u| (m/s)",
                cmap="jet",
                show_edges=False,
                scalar_bar_args={"title": "|u| (m/s)", "n_labels": 5, "fmt": "%.2f"},
            )
        except Exception:
            # Fallback: lines instead of tubes
            self.plotter.add_mesh(
                poly, scalars="|u| (m/s)", cmap="jet", line_width=2,
            )

        self.plotter.reset_camera()

    def show_density(
        self,
        mesh,
        rho_per_element: np.ndarray,
        threshold: float = 0.5,
        show_isosurface: bool = True,
    ) -> None:
        """Display a SIMP density field.

        Renders the meshed surface, colored by per-element density via
        nearest-element lookup at each surface triangle. Optionally overlays
        an iso-surface at `threshold` (the implicit "boundary" of the
        optimized geometry — what you'd extract for re-meshing).
        """
        import pyvista as pv

        if not mesh.surface_groups:
            return
        # Build a UnstructuredGrid representing the volume mesh so we can
        # color cells by density.
        n_per_cell = mesh.elements.shape[1]
        if n_per_cell >= 4:
            corner = mesh.elements[:, :4].astype(np.int64)
        else:
            corner = mesh.elements.astype(np.int64)
        n_cells = corner.shape[0]
        cells_pv = np.hstack(
            [np.full((n_cells, 1), 4, dtype=np.int64), corner]
        ).flatten()
        cell_types = np.full(n_cells, pv.CellType.TETRA, dtype=np.uint8)
        grid = pv.UnstructuredGrid(cells_pv, cell_types, mesh.nodes)
        grid["density"] = rho_per_element

        self.plotter.clear()
        self.plotter.show_axes()
        self._current_mesh = mesh
        self._highlight_actor = None
        self._bc_actors = []

        # Surface coloured by density (extract the outer surface via the
        # existing per-face triangulation so we don't repeat the cell-shading)
        self.plotter.add_mesh(
            grid.threshold([threshold, 1.0], scalars="density"),
            scalars="density",
            cmap="viridis",
            clim=[0.0, 1.0],
            show_edges=False,
            scalar_bar_args={"title": f"density (threshold ≥ {threshold:.2f})"},
        )
        if show_isosurface:
            try:
                contour = grid.contour(isosurfaces=[threshold], scalars="density")
                if contour.n_points > 0:
                    self.plotter.add_mesh(
                        contour, color="goldenrod", opacity=0.4, lighting=True,
                    )
            except Exception:
                pass
        self.plotter.reset_camera()

    def show_mode_shape(
        self,
        mesh,
        mode_shape: np.ndarray,
        frequency_hz: float,
        mode_index: int,
    ) -> None:
        """Display a mode shape: |U| as scalar over the deformed geometry.

        Mode shapes are unit-normalized by CalculiX; we auto-warp to ~10% of
        the bbox diagonal so the deformation is visible.
        """
        u_mag = np.linalg.norm(mode_shape, axis=1)
        bbox = mesh.nodes.max(axis=0) - mesh.nodes.min(axis=0)
        diag = float(np.linalg.norm(bbox))
        max_disp = float(u_mag.max())
        warp = (0.1 * diag / max_disp) if max_disp > 0 else 0.0
        self.show_result(
            mesh,
            u_mag,
            scalar_name=f"Mode {mode_index} — {frequency_hz:.2f} Hz  (|U| normalized)",
            warp_displacement=mode_shape,
            warp_factor=warp,
            cmap="jet",
        )

    def show_static_result(
        self,
        mesh,
        displacement: np.ndarray,
        von_mises: np.ndarray,
        scalar_kind: str = "von_mises",
        warp_factor: float = 0.0,
    ) -> None:
        """Display a linear-static result with a switchable scalar field.

        Args:
            mesh: MeshData
            displacement: (N, 3) per-node displacement vector (m)
            von_mises: (N,) per-node von Mises stress (Pa)
            scalar_kind: one of "von_mises", "u_mag", "u_x", "u_y", "u_z"
            warp_factor: scale applied to the displacement for the deformed
                shape. 0 = auto (5% of bbox diagonal).

        Caches `displacement` and `von_mises` on the viewer so the user can
        switch the scalar (via `change_scalar_kind`) without a re-solve.
        """
        self._last_displacement = displacement
        self._last_von_mises = von_mises
        self._last_warp_factor = warp_factor
        scalars, scalar_name, cmap = self._scalars_for_kind(scalar_kind, displacement, von_mises)
        self.show_result(
            mesh,
            scalars,
            scalar_name=scalar_name,
            warp_displacement=displacement,
            warp_factor=warp_factor,
            cmap=cmap,
        )

    def change_scalar_kind(
        self, mesh, scalar_kind: str, warp_factor: float | None = None
    ) -> None:
        """Switch the displayed scalar without re-running the solver.

        `warp_factor` overrides the cached auto-warp; passing the slider's
        current factor here keeps the deformed-shape exaggeration stable
        across scalar-kind changes (otherwise the rebuild would auto-rescale,
        and the slider's notion of '1×' would silently shift).
        """
        if not hasattr(self, "_last_displacement") or not hasattr(self, "_last_von_mises"):
            return
        scalars, scalar_name, cmap = self._scalars_for_kind(
            scalar_kind, self._last_displacement, self._last_von_mises
        )
        wf = self._last_warp_factor if warp_factor is None else float(warp_factor)
        self.show_result(
            mesh,
            scalars,
            scalar_name=scalar_name,
            warp_displacement=self._last_displacement,
            warp_factor=wf,
            cmap=cmap,
        )

    @staticmethod
    def _scalars_for_kind(kind: str, disp: np.ndarray, vm: np.ndarray) -> tuple[np.ndarray, str, str]:
        if kind == "von_mises":
            return vm, "von Mises (Pa)", "jet"
        if kind == "u_mag":
            return np.linalg.norm(disp, axis=1), "|U| (m)", "jet"
        if kind == "u_x":
            return disp[:, 0], "Ux (m)", "coolwarm"
        if kind == "u_y":
            return disp[:, 1], "Uy (m)", "coolwarm"
        if kind == "u_z":
            return disp[:, 2], "Uz (m)", "coolwarm"
        raise ValueError(f"Unknown scalar_kind: {kind}")

    def show_result(
        self,
        mesh,
        scalars,
        scalar_name: str = "von Mises (Pa)",
        warp_displacement=None,
        warp_factor: float = 0.0,
        cmap: str = "jet",
        show_ghost: bool = True,
    ) -> None:
        """Display a result field on the surface of a tet mesh.

        When `warp_displacement` is given, the deformed surface is shown with
        the scalar contour overlaid. With `show_ghost=True` (default), a
        semi-transparent grey wireframe of the **undeformed** geometry is
        drawn behind it — the COMSOL-style "see the contour AND the deformed
        shape AND the original" view.

        For TET10 meshes we subdivide each surface TRI6 (6 nodes — 3 corners
        + 3 mid-edge) into 4 sub-triangles connecting the midside nodes. This
        captures the quadratic-element curvature when the deformation has a
        bending component — without it, the rendering uses only corner nodes
        and bending is invisible (the surface looks like a faceted prism even
        though the underlying field has C¹ continuity).

        Args:
            mesh: MeshData.
            scalars: (N,) per-node scalar field.
            scalar_name: label for the scalar bar.
            warp_displacement: optional (N, 3) displacement field for warping.
            warp_factor: scale applied to warp_displacement for visualization
                (0 = auto, 5% of bbox diagonal).
            cmap: matplotlib-style colormap name.
            show_ghost: overlay the undeformed geometry as a grey wireframe.
        """
        import pyvista as pv

        if not mesh.surface_groups:
            return
        tris_list = []
        for fid, group in mesh.surface_groups.items():
            tris_list.append(group)
        tris_full = np.vstack(tris_list).astype(np.int64)
        # If TET10 (6 cols per surface tri = corners + 3 midsides), subdivide
        # each TRI6 into 4 linear sub-triangles using the midside nodes.
        # Layout convention (gmsh TRI6): cols [c0, c1, c2, m01, m12, m20].
        # The 4 sub-triangles are:
        #   (c0,  m01, m20)
        #   (c1,  m12, m01)
        #   (c2,  m20, m12)
        #   (m01, m12, m20)
        if tris_full.shape[1] >= 6:
            c0 = tris_full[:, 0]; c1 = tris_full[:, 1]; c2 = tris_full[:, 2]
            m01 = tris_full[:, 3]; m12 = tris_full[:, 4]; m20 = tris_full[:, 5]
            tris_arr = np.vstack([
                np.column_stack([c0, m01, m20]),
                np.column_stack([c1, m12, m01]),
                np.column_stack([c2, m20, m12]),
                np.column_stack([m01, m12, m20]),
            ])
        else:
            tris_arr = tris_full[:, :3]

        n_tri = tris_arr.shape[0]
        faces_pv = np.hstack([np.full((n_tri, 1), 3, dtype=np.int64), tris_arr]).flatten()

        original_nodes = mesh.nodes
        nodes = original_nodes
        if warp_displacement is not None:
            if warp_factor <= 0:
                bbox_diag = float(np.linalg.norm(nodes.max(axis=0) - nodes.min(axis=0)))
                max_disp = float(np.linalg.norm(warp_displacement, axis=1).max())
                warp_factor = (0.05 * bbox_diag / max_disp) if max_disp > 0 else 0.0
            nodes = original_nodes + warp_displacement * warp_factor

        # Cache state for the live warp slider; same triangulation stays valid
        # when only `warp_factor` changes.
        self._warp_displacement = warp_displacement
        self._warp_unit_factor = (
            warp_factor / max(1.0, abs(warp_factor)) if warp_displacement is not None else 0.0
        )
        self._warp_factor_current = warp_factor
        self._warp_scalar_name = scalar_name
        self._warp_scalars = scalars
        self._warp_cmap = cmap
        self._warp_faces_pv = faces_pv
        self._warp_original_nodes = original_nodes

        self.plotter.clear()
        self.plotter.show_axes()
        self._current_mesh = mesh
        self._highlight_actor = None
        self._bc_actors = []
        self._warp_main_actor = None
        self._warp_ghost_actor = None

        # Ghost original (undeformed): drawn FIRST so it appears behind.
        if show_ghost and warp_displacement is not None and warp_factor > 0:
            ghost = pv.PolyData(original_nodes, faces_pv)
            self._warp_ghost_actor = self.plotter.add_mesh(
                ghost,
                style="wireframe",
                color="lightgray",
                opacity=0.35,
                line_width=0.5,
                lighting=False,
            )
            try:
                self._warp_ghost_actor.SetPickable(False)
            except Exception:
                pass

        # Deformed surface with the scalar contour
        surf = pv.PolyData(nodes, faces_pv)
        surf[scalar_name] = scalars
        self._warp_main_polydata = surf
        self._warp_main_actor = self.plotter.add_mesh(
            surf,
            scalars=scalar_name,
            cmap=cmap,
            show_edges=False,
            scalar_bar_args={"title": scalar_name, "n_labels": 5, "fmt": "%.2e"},
        )
        self.plotter.reset_camera()

    def update_warp_factor(self, factor: float) -> None:
        """Live-update the deformed shape without rebuilding the scene.

        Used by the warp slider in the property panel. Only the cached
        PolyData's vertex positions are mutated; the scalar contour, ghost
        outline, and camera all stay put.
        """
        if not hasattr(self, "_warp_main_polydata") or self._warp_main_polydata is None:
            return
        if self._warp_displacement is None or self._warp_original_nodes is None:
            return
        new_pts = self._warp_original_nodes + self._warp_displacement * factor
        self._warp_main_polydata.points = new_pts
        self._warp_factor_current = factor
        self.plotter.render()

    def show_mesh(self, points, cells, scalars=None, scalar_name: str | None = None) -> None:
        """Display a tetrahedral mesh from raw arrays.

        Args:
            points: (N, 3) node coordinates.
            cells: (M, k) connectivity (TET4 or TET10).
            scalars: optional per-node scalar field (e.g., von Mises).
            scalar_name: label for the scalar bar.
        """
        import numpy as np
        import pyvista as pv

        n_per_cell = cells.shape[1]
        if n_per_cell == 4:
            cell_type = pv.CellType.TETRA
        elif n_per_cell == 10:
            cell_type = pv.CellType.QUADRATIC_TETRA
        else:
            raise ValueError(f"Unsupported cell connectivity width: {n_per_cell}")

        n_cells = cells.shape[0]
        cells_pv = np.hstack([np.full((n_cells, 1), n_per_cell, dtype=np.int64), cells]).flatten()
        cell_types = np.full(n_cells, cell_type, dtype=np.uint8)

        grid = pv.UnstructuredGrid(cells_pv, cell_types, points)
        if scalars is not None and scalar_name is not None:
            grid[scalar_name] = scalars

        self.plotter.clear()
        self.plotter.show_axes()
        self.plotter.add_mesh(
            grid,
            scalars=scalar_name,
            show_edges=True,
            edge_color="gray",
            line_width=0.5,
        )
        self.plotter.reset_camera()

    # ---- axis gizmo + motion-preview animation (Phases M/N/O) -------

    def show_axis_gizmo(
        self,
        origin_m: tuple[float, float, float],
        direction: tuple[float, float, float],
        *,
        length_m: float | None = None,
        color: str = "gold",
        opacity: float = 0.85,
    ) -> None:
        """Draw a translucent arrow through the part along (origin, direction).

        The arrow's full length defaults to ~1.4 × the mesh bbox diagonal so
        it's visible whether the axis goes through the centre or off to one
        side. Cylinder radius is auto-scaled to bbox/40 for legibility.

        Call ``clear_axis_gizmo()`` to remove.
        """
        import pyvista as pv

        self.clear_axis_gizmo()
        if self._current_mesh is not None:
            bbox = self._current_mesh.nodes.max(axis=0) - self._current_mesh.nodes.min(axis=0)
            diag = float(np.linalg.norm(bbox))
        else:
            diag = 0.1
        if length_m is None:
            length_m = diag * 1.4
        radius = max(diag / 80.0, 1e-6)

        d = np.asarray(direction, dtype=np.float64)
        d_norm = float(np.linalg.norm(d))
        if d_norm < 1e-12:
            return
        d_unit = d / d_norm
        o = np.asarray(origin_m, dtype=np.float64)
        # Draw a CYLINDER through origin spanning ±length/2 along direction
        cyl = pv.Cylinder(
            center=tuple(o),
            direction=tuple(d_unit),
            radius=radius,
            height=float(length_m),
        )
        a1 = self.plotter.add_mesh(cyl, color=color, opacity=opacity, lighting=True)
        try:
            a1.SetPickable(False)
        except Exception:
            pass
        self._axis_gizmo_actors.append(a1)

        # Add an arrow-head at the +direction end to indicate orientation
        head = pv.Arrow(
            start=tuple(o + d_unit * length_m * 0.5),
            direction=tuple(d_unit),
            scale=length_m * 0.12,
        )
        a2 = self.plotter.add_mesh(head, color=color, opacity=opacity, lighting=True)
        try:
            a2.SetPickable(False)
        except Exception:
            pass
        self._axis_gizmo_actors.append(a2)

    def clear_axis_gizmo(self) -> None:
        for a in self._axis_gizmo_actors:
            try:
                self.plotter.remove_actor(a)
            except Exception:
                pass
        self._axis_gizmo_actors = []

    def _begin_animation(self, on_done: Callable[[], None] | None = None) -> None:
        """Common setup: capture a PolyData copy of the current mesh surface and
        prepare it for in-place vertex updates so subsequent animation frames
        only need to write to ``polydata.points``.
        """
        import pyvista as pv

        if self._current_mesh is None:
            if on_done is not None:
                on_done()
            return

        # Build a surface PolyData from the current mesh's surface groups (these
        # are the same triangles used for face-pick highlighting — small and
        # cheap to animate even on large volumes).
        mesh = self._current_mesh
        if not mesh.surface_groups:
            if on_done is not None:
                on_done()
            return

        tris = np.vstack([grp[:, :3] for grp in mesh.surface_groups.values()]).astype(
            np.int64
        )
        n_tri = tris.shape[0]
        faces_pv = np.hstack(
            [np.full((n_tri, 1), 3, dtype=np.int64), tris]
        ).flatten()
        # Snapshot rest-state nodes so we can compute (R · X) or (X + sin·d)
        base = mesh.nodes.copy()
        poly = pv.PolyData(base, faces_pv)

        # Hide the static rendered mesh; add our animatable copy on top
        # (We don't actually clear, just add — the user sees both, but the
        # animatable one is drawn with full opacity and the rest fades into
        # the background since vertices match. Good enough for preview.)
        actor = self.plotter.add_mesh(
            poly, color="lightsteelblue", opacity=1.0, smooth_shading=True
        )
        try:
            actor.SetPickable(False)
        except Exception:
            pass
        self._animation_actor = actor
        self._animation_polydata = poly
        self._animation_base_points = base

    def stop_animation(self) -> None:
        """Stop any in-progress animation and remove the animated overlay actor."""
        if self._animation_timer is not None:
            try:
                self._animation_timer.stop()
            except Exception:
                pass
            self._animation_timer = None
        if self._animation_actor is not None:
            try:
                self.plotter.remove_actor(self._animation_actor)
            except Exception:
                pass
            self._animation_actor = None
        self._animation_polydata = None
        self._animation_base_points = None

    def animate_rotation(
        self,
        axis_origin_m: tuple[float, float, float],
        axis_direction: tuple[float, float, float],
        omega_rad_s: float,
        *,
        duration_s: float = 5.0,
        fps: int = 30,
        on_done: Callable[[], None] | None = None,
    ) -> None:
        """Animate one full revolution of the part about the given axis.

        Implementation: a QTimer at 30 Hz multiplies the rest-state vertex
        positions by Rodrigues' rotation matrix about the chosen axis,
        writing the result back in-place to the displayed PolyData's points.

        IMPORTANT — this is a *visual* preview, not a real-time simulation:
        the animation always covers ONE FULL REVOLUTION over ``duration_s``
        seconds regardless of the actual ω value. For ω = 3000 rpm the real
        period is 20 ms — far too fast to see — so we map one revolution to
        ``duration_s`` (default 5 s). The sign of ω still picks the
        rotation direction, so the user can verify orientation.
        """
        from PySide6.QtCore import QTimer

        # Direction of rotation (+1 / -1) — ω = 0 still animates at the
        # default rate so the user can preview axis orientation. We treat
        # negative ω as reversed-direction preview.
        direction_sign = 1.0 if omega_rad_s >= 0 else -1.0
        total_s = max(0.5, float(duration_s))

        self.stop_animation()
        self._begin_animation()
        if self._animation_polydata is None:
            if on_done is not None:
                on_done()
            return

        d = np.asarray(axis_direction, dtype=np.float64)
        d_norm = float(np.linalg.norm(d))
        if d_norm < 1e-12:
            self.stop_animation()
            if on_done is not None:
                on_done()
            return
        d_unit = d / d_norm
        o = np.asarray(axis_origin_m, dtype=np.float64)
        base = self._animation_base_points
        poly = self._animation_polydata

        # Pre-shift rest points to axis-local coordinates
        local = base - o
        # Precompute Rodrigues' components: K skew-symmetric, K² for speed
        ux, uy, uz = float(d_unit[0]), float(d_unit[1]), float(d_unit[2])
        K = np.array(
            [[0, -uz, uy], [uz, 0, -ux], [-uy, ux, 0]], dtype=np.float64
        )
        K2 = K @ K
        I = np.eye(3, dtype=np.float64)

        viewer = self
        frame_interval_ms = int(1000.0 / fps)
        n_frames = max(1, int(total_s * fps))
        # iteration state
        state = {"i": 0}

        timer = QTimer(self)
        timer.setInterval(frame_interval_ms)
        self._animation_timer = timer

        def _step():
            i = state["i"]
            if i >= n_frames or viewer._animation_polydata is None:
                try:
                    timer.stop()
                except Exception:
                    pass
                viewer.stop_animation()
                if on_done is not None:
                    on_done()
                return
            # Visual time fraction over one full revolution (0 → 1)
            frac = (i + 1) / n_frames
            theta = direction_sign * 2.0 * np.pi * frac
            # Rodrigues: R = I + sin θ K + (1 − cos θ) K²
            R = I + np.sin(theta) * K + (1.0 - np.cos(theta)) * K2
            rotated = local @ R.T + o
            poly.points = rotated.astype(np.float64)
            viewer.plotter.render()
            state["i"] = i + 1

        timer.timeout.connect(_step)
        timer.start()

    def animate_translation(
        self,
        direction: tuple[float, float, float],
        amplitude_m: float,
        freq_hz: float,
        *,
        duration_s: float = 5.0,
        fps: int = 30,
        on_done: Callable[[], None] | None = None,
    ) -> None:
        """Animate one full sinusoidal oscillation along the given direction.

        Visual-only preview: one full cycle in ``duration_s`` seconds,
        decoupled from the real frequency (which would typically be tens of
        Hz — periods of milliseconds, too fast to see). The amplitude IS
        the user-set displacement (in m), so the visual stroke length is
        physically meaningful.
        """
        from PySide6.QtCore import QTimer

        if amplitude_m <= 0:
            if on_done is not None:
                on_done()
            return
        total_s = max(0.5, float(duration_s))

        self.stop_animation()
        self._begin_animation()
        if self._animation_polydata is None:
            if on_done is not None:
                on_done()
            return

        d = np.asarray(direction, dtype=np.float64)
        d_norm = float(np.linalg.norm(d))
        if d_norm < 1e-12:
            self.stop_animation()
            if on_done is not None:
                on_done()
            return
        d_unit = d / d_norm
        base = self._animation_base_points
        poly = self._animation_polydata

        viewer = self
        frame_interval_ms = int(1000.0 / fps)
        n_frames = max(1, int(total_s * fps))
        state = {"i": 0}

        timer = QTimer(self)
        timer.setInterval(frame_interval_ms)
        self._animation_timer = timer

        def _step():
            i = state["i"]
            if i >= n_frames or viewer._animation_polydata is None:
                try:
                    timer.stop()
                except Exception:
                    pass
                viewer.stop_animation()
                if on_done is not None:
                    on_done()
                return
            # Visual fraction over one full cycle (0 → 1)
            frac = (i + 1) / n_frames
            phase = 2.0 * np.pi * frac
            displ = amplitude_m * np.sin(phase) * d_unit
            poly.points = (base + displ[None, :]).astype(np.float64)
            viewer.plotter.render()
            state["i"] = i + 1

        timer.timeout.connect(_step)
        timer.start()

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        self.stop_animation()
        self.plotter.close()
        super().closeEvent(event)
