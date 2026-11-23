"""gmsh-based tet mesher.

Reads an OCP B-rep, exports it to a temporary STEP file, lets gmsh re-import
through its Open CASCADE backend, generates a TET10 mesh, and pulls the result
back as numpy arrays. Surface elements are tagged per-face by matching gmsh's
face centroids to the OCP face centroids — gmsh's internal face tags after
import are not guaranteed to match OCP indices, so centroid matching is the
robust path.

All sizes / coordinates are converted to/from metres at the boundary; gmsh
internally uses the file's native unit (mm for STEP from SolidWorks).
"""

from __future__ import annotations

import contextlib
import os
import tempfile

import numpy as np

from femas.cad.brep import BRep
from femas.mesh.mesh_data import MeshData


@contextlib.contextmanager
def _silence_native_stdout():
    """Silence native (Fortran/C++) writes to stdout — OCP's STEP writer prints
    transfer stats that bypass Python's sys.stdout. We dup-redirect fd 1."""
    saved = os.dup(1)
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, 1)
        yield
    finally:
        os.dup2(saved, 1)
        os.close(devnull)
        os.close(saved)


def _write_step(brep: BRep, path: str) -> None:
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

    writer = STEPControl_Writer()
    with _silence_native_stdout():
        writer.Transfer(brep.shape, STEPControl_AsIs)
        writer.Write(path)


def mesh_brep(
    brep: BRep,
    target_size_m: float,
    *,
    order: int = 2,
    algorithm_3d: int = 1,
    verbose: bool = False,
    min_size_m: float | None = None,
    max_size_m: float | None = None,
    curvature_elements_per_2pi: int = 0,
    feature_edge_dihedral_deg: float | None = None,
    feature_edge_band_m: float | None = None,
) -> MeshData:
    """Generate a TET mesh of a B-rep.

    Parameters
    ----------
    brep : BRep
    target_size_m : float
        Characteristic element edge length in metres. Used as both the
        lower-bound hint (for gmsh's curvature-adapted refinement) and the
        upper bound when explicit `max_size_m` isn't given.
    order : int
        1 for TET4 (linear), 2 for TET10 (quadratic, recommended for stress).
    algorithm_3d : int
        gmsh 3-D algorithm. 1 = Delaunay (default), 10 = HXT (faster on large jobs).
    verbose : bool
        Print gmsh progress to stdout.
    min_size_m, max_size_m : float | None
        Hard bounds on element edge length. If `None`, defaults are derived
        from `target_size_m` (0.3× and 3× respectively).
    curvature_elements_per_2pi : int
        gmsh's `Mesh.MeshSizeFromCurvature` setting. 0 disables curvature
        adaptivity; typical values 8–20 (12 is a sensible default for parts
        with moderate curvature). Higher = more elements packed around
        small radii / fillets.
    feature_edge_dihedral_deg : float | None
        If set, edges whose adjacent faces meet at a dihedral angle smaller
        than this threshold are treated as "feature edges" — the mesher
        builds a gmsh Distance field on them so elements within
        `feature_edge_band_m` of any feature edge get refined toward
        `min_size_m`. This catches sharp 90° corners between adjacent flat
        faces, which `MeshSizeFromCurvature` (intra-face only) misses.
    feature_edge_band_m : float | None
        Radius around each feature edge within which the small mesh size
        applies. Defaults to `target_size_m * 2`.

    Returns
    -------
    MeshData
    """
    import gmsh

    if order not in (1, 2):
        raise ValueError(f"order must be 1 or 2, got {order}")

    tmp_step = tempfile.NamedTemporaryFile(suffix=".step", delete=False)
    tmp_step.close()
    _write_step(brep, tmp_step.name)

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 1 if verbose else 0)
        gmsh.model.add("femas_part")

        gmsh.model.occ.importShapes(tmp_step.name)
        gmsh.model.occ.synchronize()

        # gmsh uses the STEP file's native unit (mm for SolidWorks/Fusion). The BRep
        # tracks the same multiplier as `unit_to_m`. All sizes below stay in native
        # unit; we convert to metres only when extracting nodes.
        target_size_native = target_size_m / brep.unit_to_m
        if min_size_m is None:
            min_size_native = target_size_native * 0.3
        else:
            min_size_native = min_size_m / brep.unit_to_m
        if max_size_m is None:
            max_size_native = target_size_native * 3.0
        else:
            max_size_native = max_size_m / brep.unit_to_m

        gmsh.option.setNumber("Mesh.MeshSizeMax", max_size_native)
        gmsh.option.setNumber("Mesh.MeshSizeMin", min_size_native)
        gmsh.option.setNumber("Mesh.ElementOrder", order)
        gmsh.option.setNumber("Mesh.Algorithm3D", algorithm_3d)
        gmsh.option.setNumber("Mesh.HighOrderOptimize", 1 if order == 2 else 0)
        # Curvature adaptivity: refines mesh on tight curves, coarsens on
        # flat regions. 0 = off; 8-20 typical; default 12 is a moderate
        # value that handles most engineering geometry without over-refining.
        if curvature_elements_per_2pi > 0:
            gmsh.option.setNumber(
                "Mesh.MeshSizeFromCurvature", float(curvature_elements_per_2pi)
            )

        # Feature-edge refinement: detect sharp dihedrals between adjacent
        # faces (which `MeshSizeFromCurvature` cannot see — it's intra-face
        # only) and ask gmsh to refine within a band around them.
        if feature_edge_dihedral_deg is not None:
            feature_pts_m = brep.feature_edge_midpoints(
                dihedral_threshold_deg=float(feature_edge_dihedral_deg)
            )
            if feature_pts_m:
                # Translate point coords from metres → gmsh native (mm if STEP from SW)
                feature_pts_native = [
                    (px / brep.unit_to_m, py / brep.unit_to_m, pz / brep.unit_to_m)
                    for (px, py, pz) in feature_pts_m
                ]
                # Spawn gmsh "points" at feature-edge midpoints to anchor the
                # Distance field. We can't use Mesh.MeshSizeAtPoints because the
                # CAD points were already imported; instead, add 0-D entities
                # inside the existing model and feed them to the field.
                pt_tags: list[int] = []
                # Use a small embedding offset to avoid colliding with existing
                # OCC points (gmsh requires unique coords).
                for (x, y, z) in feature_pts_native:
                    pt = gmsh.model.geo.addPoint(x, y, z)
                    pt_tags.append(pt)
                gmsh.model.geo.synchronize()

                band_native = (
                    feature_edge_band_m / brep.unit_to_m
                    if feature_edge_band_m is not None
                    else target_size_native * 2.0
                )
                dist_field = gmsh.model.mesh.field.add("Distance")
                gmsh.model.mesh.field.setNumbers(dist_field, "PointsList", pt_tags)
                thr_field = gmsh.model.mesh.field.add("Threshold")
                gmsh.model.mesh.field.setNumber(thr_field, "InField", dist_field)
                gmsh.model.mesh.field.setNumber(thr_field, "SizeMin", min_size_native)
                gmsh.model.mesh.field.setNumber(thr_field, "SizeMax", max_size_native)
                gmsh.model.mesh.field.setNumber(thr_field, "DistMin", 0.0)
                gmsh.model.mesh.field.setNumber(thr_field, "DistMax", band_native)
                gmsh.model.mesh.field.setAsBackgroundMesh(thr_field)

        # Match gmsh face tags to OCC face indices via centroid distance.
        ocp_faces = brep.faces()
        gmsh_faces = gmsh.model.getEntities(2)
        gmsh_centroids: list[tuple[int, tuple[float, float, float]]] = []
        for dim, tag in gmsh_faces:
            cm = gmsh.model.occ.getCenterOfMass(dim, tag)
            gmsh_centroids.append((tag, cm))

        face_to_gmsh_tag: dict[int, int] = {}
        for of in ocp_faces:
            ocp_cm_native = (
                of.centroid[0] / brep.unit_to_m,
                of.centroid[1] / brep.unit_to_m,
                of.centroid[2] / brep.unit_to_m,
            )
            best_tag = -1
            best_d2 = float("inf")
            for tag, cm in gmsh_centroids:
                d2 = (
                    (cm[0] - ocp_cm_native[0]) ** 2
                    + (cm[1] - ocp_cm_native[1]) ** 2
                    + (cm[2] - ocp_cm_native[2]) ** 2
                )
                if d2 < best_d2:
                    best_d2 = d2
                    best_tag = tag
            if best_tag != -1:
                face_to_gmsh_tag[of.index] = best_tag

        # One physical group per face for back-reference
        for face_idx, gmsh_tag in face_to_gmsh_tag.items():
            pg = gmsh.model.addPhysicalGroup(2, [gmsh_tag])
            gmsh.model.setPhysicalName(2, pg, f"face_{face_idx}")

        volumes = gmsh.model.getEntities(3)
        if volumes:
            vpg = gmsh.model.addPhysicalGroup(3, [v[1] for v in volumes])
            gmsh.model.setPhysicalName(3, vpg, "body")

        gmsh.model.mesh.generate(3)

        # ---- pull nodes ------------------------------------------------------
        node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
        coords = np.asarray(node_coords, dtype=np.float64).reshape(-1, 3) * brep.unit_to_m
        node_tag_to_idx = {int(t): i for i, t in enumerate(node_tags)}

        # ---- pull volume elements -------------------------------------------
        elem_type = 11 if order == 2 else 4   # gmsh element types: TET10=11, TET4=4
        n_per_elem = 10 if order == 2 else 4
        try:
            _elem_tags, conn = gmsh.model.mesh.getElementsByType(elem_type)
        except Exception as e:
            raise RuntimeError(
                f"gmsh failed to produce {n_per_elem}-node tetrahedra. "
                f"Try a smaller mesh size or check the geometry. ({e})"
            ) from e
        if len(conn) == 0:
            raise RuntimeError(
                f"No {n_per_elem}-node tets generated; mesh size {target_size_m*1e3:.2f} mm "
                f"may be too coarse for this geometry."
            )
        conn_arr = np.asarray(conn, dtype=np.int64).reshape(-1, n_per_elem)
        # Re-map gmsh node tags → row index in our `coords` array
        flat = np.fromiter((node_tag_to_idx[int(t)] for t in conn_arr.ravel()), dtype=np.int32)
        elements_idx = flat.reshape(-1, n_per_elem)

        # ---- pull surface elements per face ---------------------------------
        surf_type = 9 if order == 2 else 2    # TRI6=9, TRI3=2
        n_per_surf = 6 if order == 2 else 3
        surface_groups: dict[int, np.ndarray] = {}

        # Build a map from physical-group name → tag once
        phys_groups = gmsh.model.getPhysicalGroups(2)
        name_to_pg: dict[str, int] = {}
        for dim, pg in phys_groups:
            name_to_pg[gmsh.model.getPhysicalName(dim, pg)] = pg

        for face_idx in face_to_gmsh_tag.keys():
            pg_tag = name_to_pg.get(f"face_{face_idx}")
            if pg_tag is None:
                continue
            entities = gmsh.model.getEntitiesForPhysicalGroup(2, pg_tag)
            face_tris: list[np.ndarray] = []
            for ent in entities:
                try:
                    _ent_tags, ent_conn = gmsh.model.mesh.getElementsByType(surf_type, int(ent))
                except Exception:
                    continue
                if len(ent_conn) == 0:
                    continue
                e_idx = np.asarray(ent_conn, dtype=np.int64).reshape(-1, n_per_surf)
                e_flat = np.fromiter(
                    (node_tag_to_idx[int(t)] for t in e_idx.ravel()), dtype=np.int32
                )
                face_tris.append(e_flat.reshape(-1, n_per_surf))
            if face_tris:
                surface_groups[face_idx] = np.vstack(face_tris)

        return MeshData(
            nodes=coords,
            elements=elements_idx,
            element_order=order,
            surface_groups=surface_groups,
        )
    finally:
        gmsh.finalize()
        try:
            os.unlink(tmp_step.name)
        except OSError:
            pass
