"""Lightweight BRep wrapper around an OCP TopoDS_Shape.

Uses the `cadquery-ocp` PyPI package (pybind11 bindings to OpenCASCADE).
The class itself is import-safe; OCP is only imported inside method bodies
so non-CAD code paths keep working when OCP isn't available.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class FaceInfo:
    """Geometric fingerprint of a B-rep face.

    Used for stable identification across re-opens of the same STEP file
    (OpenCASCADE face indices are not stable across loads).
    """

    index: int
    area: float                                       # m^2
    centroid: tuple[float, float, float]              # m
    avg_normal: tuple[float, float, float]            # unit


class BRep:
    """Wrapper around an OCP `TopoDS_Shape`.

    Parameters
    ----------
    shape : OCP.TopoDS.TopoDS_Shape
    unit_to_m : float
        Multiplier from the file unit into metres. STEP commonly stores mm,
        in which case the importer passes `1e-3`. We store the shape in its
        native units and apply the multiplier only when extracting numeric
        values (areas, coordinates, normals).
    """

    def __init__(self, shape, unit_to_m: float = 1.0) -> None:
        self.shape = shape
        self.unit_to_m = float(unit_to_m)

    # ---- enumeration ------------------------------------------------

    def faces(self) -> list[FaceInfo]:
        """Enumerate faces with their geometric fingerprints."""
        from OCP.BRep import BRep_Tool
        from OCP.BRepAdaptor import BRepAdaptor_Surface
        from OCP.BRepGProp import BRepGProp
        from OCP.GeomLProp import GeomLProp_SLProps
        from OCP.GProp import GProp_GProps
        from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
        from OCP.TopExp import TopExp_Explorer
        from OCP.TopoDS import TopoDS

        out: list[FaceInfo] = []
        explorer = TopExp_Explorer(self.shape, TopAbs_FACE)
        idx = 0
        u_to_m = self.unit_to_m
        u2_to_m2 = u_to_m * u_to_m
        while explorer.More():
            face = TopoDS.Face_s(explorer.Current())

            props = GProp_GProps()
            BRepGProp.SurfaceProperties_s(face, props)
            area = props.Mass() * u2_to_m2
            c = props.CentreOfMass()
            centroid = (c.X() * u_to_m, c.Y() * u_to_m, c.Z() * u_to_m)

            adaptor = BRepAdaptor_Surface(face)
            u_mid = 0.5 * (adaptor.FirstUParameter() + adaptor.LastUParameter())
            v_mid = 0.5 * (adaptor.FirstVParameter() + adaptor.LastVParameter())

            surf = BRep_Tool.Surface_s(face)
            slp = GeomLProp_SLProps(surf, u_mid, v_mid, 1, 1e-6)
            if slp.IsNormalDefined():
                n = slp.Normal()
                if face.Orientation() == TopAbs_REVERSED:
                    nx, ny, nz = -n.X(), -n.Y(), -n.Z()
                else:
                    nx, ny, nz = n.X(), n.Y(), n.Z()
            else:
                nx, ny, nz = 0.0, 0.0, 1.0

            out.append(
                FaceInfo(
                    index=idx,
                    area=area,
                    centroid=centroid,
                    avg_normal=(nx, ny, nz),
                )
            )
            idx += 1
            explorer.Next()
        return out

    def bounding_box(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        from OCP.Bnd import Bnd_Box
        from OCP.BRepBndLib import BRepBndLib

        bbox = Bnd_Box()
        BRepBndLib.Add_s(self.shape, bbox)
        xmin, ymin, zmin, xmax, ymax, zmax = bbox.Get()
        u = self.unit_to_m
        return (xmin * u, ymin * u, zmin * u), (xmax * u, ymax * u, zmax * u)

    # ---- axis-from-face (cylindrical / curved) ---------------------

    def axis_from_face(self, face_index: int) -> tuple[
        tuple[float, float, float],     # axis origin (m)
        tuple[float, float, float],     # axis unit direction
        float,                          # radius of curvature (m); inf for planar
        str,                            # surface type: "cylinder", "cone", "sphere", "torus", "general"
    ]:
        """Auto-derive a rotation/vibration axis from the picked face.

        For analytic surface types (cylinder, cone, sphere of revolution,
        torus, surface of revolution) OCP exposes the exact axis directly —
        we use it. For general curved faces (NURBS, B-spline) we fall back
        to a local-curvature fit at the face centroid:
            origin    = centroid + (1/k_mean) · normal      (centre of curvature)
            direction = principal direction of MIN curvature  (generator)
            radius    = 1 / k_mean                           (radius of curvature)

        For nearly-flat faces (|k_mean| < 1e-3 / m) the local fit is
        ill-conditioned; we raise instead of silently returning a
        nonsensical axis at infinity.
        """
        from OCP.BRep import BRep_Tool
        from OCP.BRepAdaptor import BRepAdaptor_Surface
        from OCP.GeomAbs import (
            GeomAbs_Cone,
            GeomAbs_Cylinder,
            GeomAbs_Sphere,
            GeomAbs_SurfaceOfRevolution,
            GeomAbs_Torus,
        )
        from OCP.GeomLProp import GeomLProp_SLProps
        from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
        from OCP.TopExp import TopExp_Explorer
        from OCP.TopoDS import TopoDS

        # Walk faces to find the requested index (matches BRep.faces()'s order)
        explorer = TopExp_Explorer(self.shape, TopAbs_FACE)
        idx = 0
        face = None
        while explorer.More():
            if idx == face_index:
                face = TopoDS.Face_s(explorer.Current())
                break
            idx += 1
            explorer.Next()
        if face is None:
            raise ValueError(f"Face index {face_index} not found in B-rep")

        adaptor = BRepAdaptor_Surface(face)
        gtype = adaptor.GetType()
        u = self.unit_to_m

        # Fast paths for analytic surfaces of revolution
        if gtype == GeomAbs_Cylinder:
            cyl = adaptor.Cylinder()
            ax = cyl.Axis()
            origin = ax.Location()
            direction = ax.Direction()
            return (
                (origin.X() * u, origin.Y() * u, origin.Z() * u),
                (direction.X(), direction.Y(), direction.Z()),
                float(cyl.Radius()) * u,
                "cylinder",
            )
        if gtype == GeomAbs_Cone:
            cone = adaptor.Cone()
            ax = cone.Axis()
            origin = ax.Location()
            direction = ax.Direction()
            # Mean radius at the face's parametric centre
            v_mid = 0.5 * (adaptor.FirstVParameter() + adaptor.LastVParameter())
            radius = float(cone.RefRadius() + v_mid * (1.0 if cone.SemiAngle() else 0.0))
            return (
                (origin.X() * u, origin.Y() * u, origin.Z() * u),
                (direction.X(), direction.Y(), direction.Z()),
                abs(radius) * u,
                "cone",
            )
        if gtype == GeomAbs_Sphere:
            sphere = adaptor.Sphere()
            origin = sphere.Location()
            # Sphere axis isn't unique; use the +Z direction of its local frame
            position = sphere.Position()
            zd = position.Direction()
            return (
                (origin.X() * u, origin.Y() * u, origin.Z() * u),
                (zd.X(), zd.Y(), zd.Z()),
                float(sphere.Radius()) * u,
                "sphere",
            )
        if gtype == GeomAbs_Torus:
            tor = adaptor.Torus()
            ax = tor.Axis()
            origin = ax.Location()
            direction = ax.Direction()
            return (
                (origin.X() * u, origin.Y() * u, origin.Z() * u),
                (direction.X(), direction.Y(), direction.Z()),
                float(tor.MajorRadius()) * u,
                "torus",
            )
        if gtype == GeomAbs_SurfaceOfRevolution:
            srev = adaptor.AxeOfRevolution()
            origin = srev.Location()
            direction = srev.Direction()
            return (
                (origin.X() * u, origin.Y() * u, origin.Z() * u),
                (direction.X(), direction.Y(), direction.Z()),
                float("inf"),
                "revolution",
            )

        # General-curvature fallback: sample mean & principal curvatures at the centroid.
        u_mid = 0.5 * (adaptor.FirstUParameter() + adaptor.LastUParameter())
        v_mid = 0.5 * (adaptor.FirstVParameter() + adaptor.LastVParameter())
        surf = BRep_Tool.Surface_s(face)
        slp = GeomLProp_SLProps(surf, u_mid, v_mid, 2, 1e-6)
        if not slp.IsNormalDefined() or not slp.IsCurvatureDefined():
            raise ValueError(
                "Face has undefined curvature at the centroid; cannot derive axis. "
                "Use the manual two-click axis pick instead."
            )
        k_mean = float(slp.MeanCurvature())
        if abs(k_mean) < 1e-3:
            raise ValueError(
                "Face is essentially planar (|mean curvature| < 1e-3 / m); no "
                "canonical rotation axis exists. Use the manual two-click axis pick."
            )
        radius = 1.0 / abs(k_mean)
        # Sample point and normal
        p = slp.Value()
        n = slp.Normal()
        nx, ny, nz = n.X(), n.Y(), n.Z()
        if face.Orientation() == TopAbs_REVERSED:
            nx, ny, nz = -nx, -ny, -nz
        # Centre of curvature: along inward normal at distance R
        sign = -1.0 if k_mean > 0 else 1.0
        cx = (p.X() + sign * radius * nx) * u
        cy = (p.Y() + sign * radius * ny) * u
        cz = (p.Z() + sign * radius * nz) * u
        # Axis direction: the principal direction of MIN absolute curvature
        # (the generator). slp.CurvatureDirections returns gp_Dir for MAX/MIN.
        from OCP.gp import gp_Dir
        max_dir = gp_Dir(); min_dir = gp_Dir()
        slp.CurvatureDirections(max_dir, min_dir)
        return (
            (cx, cy, cz),
            (min_dir.X(), min_dir.Y(), min_dir.Z()),
            radius * u,
            "general",
        )

    # ---- feature-edge detection ------------------------------------

    def feature_edge_midpoints(
        self, dihedral_threshold_deg: float = 150.0
    ) -> list[tuple[float, float, float]]:
        """Return midpoint coordinates (in metres) of every B-rep edge whose
        adjacent faces meet at a dihedral angle sharper than the threshold.

        A "sharp" edge is one where the angle between the two adjacent face
        normals is **less** than `dihedral_threshold_deg` (i.e., the surfaces
        kink rather than smoothly continue). 150° is conservative — it picks
        up 90° corners and tighter; 170° picks up gentle creases too.

        Returned in metres so the mesher can build a gmsh Distance field
        directly on these points.
        """
        from OCP.BRep import BRep_Tool
        from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
        from OCP.GeomLProp import GeomLProp_SLProps
        from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED
        from OCP.TopExp import TopExp
        from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape
        from OCP.TopoDS import TopoDS

        import math

        edge_face_map = TopTools_IndexedDataMapOfShapeListOfShape()
        TopExp.MapShapesAndAncestors_s(
            self.shape, TopAbs_EDGE, TopAbs_FACE, edge_face_map,
        )

        out: list[tuple[float, float, float]] = []
        threshold_rad = math.radians(dihedral_threshold_deg)
        u = self.unit_to_m

        for i in range(1, edge_face_map.Size() + 1):
            edge = TopoDS.Edge_s(edge_face_map.FindKey(i))
            face_list = edge_face_map.FindFromIndex(i)
            # Solid bodies: every edge has exactly 2 adjacent faces. Open
            # surfaces or non-manifold edges may have 1 or 3+; skip those.
            # OCP's TopTools_ListOfShape exposes First/Last/Size — no STL
            # iterator, so we read the two endpoints directly.
            if face_list.Size() != 2:
                continue
            f1 = TopoDS.Face_s(face_list.First())
            f2 = TopoDS.Face_s(face_list.Last())

            # Edge midpoint
            try:
                curve_adaptor = BRepAdaptor_Curve(edge)
                t_mid = 0.5 * (curve_adaptor.FirstParameter() + curve_adaptor.LastParameter())
                p_mid = curve_adaptor.Value(t_mid)
                mid_native = (p_mid.X(), p_mid.Y(), p_mid.Z())
            except Exception:
                continue

            # Sample face normals at the edge midpoint
            def _face_normal_at(face, x, y, z) -> tuple[float, float, float] | None:
                try:
                    surf = BRep_Tool.Surface_s(face)
                    adaptor = BRepAdaptor_Surface(face)
                    u_mid = 0.5 * (adaptor.FirstUParameter() + adaptor.LastUParameter())
                    v_mid = 0.5 * (adaptor.FirstVParameter() + adaptor.LastVParameter())
                    slp = GeomLProp_SLProps(surf, u_mid, v_mid, 1, 1e-6)
                    if not slp.IsNormalDefined():
                        return None
                    n = slp.Normal()
                    nx, ny, nz = n.X(), n.Y(), n.Z()
                    if face.Orientation() == TopAbs_REVERSED:
                        nx, ny, nz = -nx, -ny, -nz
                    return (nx, ny, nz)
                except Exception:
                    return None

            n1 = _face_normal_at(f1, *mid_native)
            n2 = _face_normal_at(f2, *mid_native)
            if n1 is None or n2 is None:
                continue
            dot = max(-1.0, min(1.0, n1[0] * n2[0] + n1[1] * n2[1] + n1[2] * n2[2]))
            angle = math.acos(dot)
            # If the "outside" angle between normals is small (≈0), the surfaces
            # are tangent ⇒ flat. If large (≈π), they form a sharp 90° crease.
            # User-friendly: dihedral < 150° = sharp = include.
            # In normal-vector-angle terms, that's normals separated by > 30°.
            normal_separation = angle
            # Flatness threshold — convert: dihedral 150° ↔ normal sep 30°
            sharp_normal_sep_threshold = math.pi - threshold_rad
            if normal_separation > sharp_normal_sep_threshold:
                out.append((mid_native[0] * u, mid_native[1] * u, mid_native[2] * u))

        return out

    # ---- serialization ---------------------------------------------

    def to_step_bytes(self) -> bytes:
        """Re-export the shape to a STEP byte string for persistence."""
        import contextlib
        import os
        import tempfile

        from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

        @contextlib.contextmanager
        def _silence():
            saved = os.dup(1)
            devnull = os.open(os.devnull, os.O_WRONLY)
            try:
                os.dup2(devnull, 1)
                yield
            finally:
                os.dup2(saved, 1)
                os.close(devnull)
                os.close(saved)

        tmp = tempfile.NamedTemporaryFile(suffix=".step", delete=False)
        tmp.close()
        try:
            writer = STEPControl_Writer()
            with _silence():
                writer.Transfer(self.shape, STEPControl_AsIs)
                writer.Write(tmp.name)
            with open(tmp.name, "rb") as f:
                return f.read()
        finally:
            try:
                os.unlink(tmp.name)
            except OSError:
                pass

    @classmethod
    def from_step_bytes(cls, data: bytes, unit_to_m: float = 1e-3) -> "BRep":
        """Reconstruct a BRep from saved STEP bytes."""
        import os
        import tempfile

        from OCP.IFSelect import IFSelect_RetDone
        from OCP.STEPControl import STEPControl_Reader

        tmp = tempfile.NamedTemporaryFile(suffix=".step", delete=False)
        tmp.write(data)
        tmp.close()
        try:
            reader = STEPControl_Reader()
            status = reader.ReadFile(tmp.name)
            if status != IFSelect_RetDone:
                raise RuntimeError("STEP re-read failed during load")
            reader.TransferRoots()
            return cls(reader.OneShape(), unit_to_m=unit_to_m)
        finally:
            try:
                os.unlink(tmp.name)
            except OSError:
                pass

    # ---- tessellation for viewing ----------------------------------

    def tessellate(
        self,
        linear_deflection: float = 0.5,
        angular_deflection: float = 0.5,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Triangulate every face and return concatenated arrays.

        `linear_deflection` is in the file's native units (mm if STEP came
        from SolidWorks). Default 0.5 gives a smooth-enough view for typical parts.

        Returns
        -------
        points : (P, 3) float64, in metres
        triangles : (T, 3) int32, indexing into points
        face_id_per_tri : (T,) int32, which face each triangle came from
        """
        from OCP.BRep import BRep_Tool
        from OCP.BRepMesh import BRepMesh_IncrementalMesh
        from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
        from OCP.TopExp import TopExp_Explorer
        from OCP.TopLoc import TopLoc_Location
        from OCP.TopoDS import TopoDS

        # In-place mesh on the shape; OCC stores per-face Poly_Triangulation.
        BRepMesh_IncrementalMesh(self.shape, linear_deflection, False, angular_deflection, True)

        all_points: list[np.ndarray] = []
        all_tris: list[np.ndarray] = []
        all_face_ids: list[np.ndarray] = []
        offset = 0

        explorer = TopExp_Explorer(self.shape, TopAbs_FACE)
        face_idx = 0
        u_to_m = self.unit_to_m
        while explorer.More():
            face = TopoDS.Face_s(explorer.Current())
            loc = TopLoc_Location()
            tri = BRep_Tool.Triangulation_s(face, loc)
            if tri is None:
                face_idx += 1
                explorer.Next()
                continue

            transform = loc.Transformation()
            n_nodes = tri.NbNodes()
            pts = np.empty((n_nodes, 3), dtype=np.float64)
            for i in range(1, n_nodes + 1):
                p = tri.Node(i).Transformed(transform)
                pts[i - 1, 0] = p.X() * u_to_m
                pts[i - 1, 1] = p.Y() * u_to_m
                pts[i - 1, 2] = p.Z() * u_to_m

            n_tri = tri.NbTriangles()
            tris = np.empty((n_tri, 3), dtype=np.int32)
            reversed_orientation = face.Orientation() == TopAbs_REVERSED
            for j in range(1, n_tri + 1):
                t = tri.Triangle(j)
                a, b, c = t.Get()
                # OCC triangulation is 1-indexed; convert and apply offset
                if reversed_orientation:
                    tris[j - 1, 0] = a - 1 + offset
                    tris[j - 1, 1] = c - 1 + offset
                    tris[j - 1, 2] = b - 1 + offset
                else:
                    tris[j - 1, 0] = a - 1 + offset
                    tris[j - 1, 1] = b - 1 + offset
                    tris[j - 1, 2] = c - 1 + offset

            all_points.append(pts)
            all_tris.append(tris)
            all_face_ids.append(np.full(n_tri, face_idx, dtype=np.int32))
            offset += n_nodes
            face_idx += 1
            explorer.Next()

        if not all_points:
            return (
                np.zeros((0, 3), dtype=np.float64),
                np.zeros((0, 3), dtype=np.int32),
                np.zeros(0, dtype=np.int32),
            )

        points = np.vstack(all_points)
        triangles = np.vstack(all_tris)
        face_ids = np.concatenate(all_face_ids)
        return points, triangles, face_ids
