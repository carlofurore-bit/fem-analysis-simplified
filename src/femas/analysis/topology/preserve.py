"""Topology-optimization preserve-region computation.

User picks a set of faces + a "preservation depth" in metres. Every element
whose centroid is within the depth from any node of any picked face becomes
NON-DESIGN — i.e., its density stays at ρ=1 throughout the SIMP iteration
and the optimizer cannot remove it. Used for mounting bosses, ribs, mating
surfaces, anything that must be kept.

Output: a per-element bool array `design_mask` where True = optimizable,
False = forced solid. Passed to `SimpInputs.density_design_mask`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class PreserveRegion:
    """One designation: a list of face ids and a preservation depth (m)."""

    face_ids: list[int] = field(default_factory=list)
    depth_m: float = 0.0       # 0 = preserve only elements with a node ON the face


def compute_design_mask(
    mesh, regions: list[PreserveRegion]
) -> np.ndarray:
    """Build a (n_elements,) bool design mask from a list of preserve regions.

    Element e is FORCED SOLID (mask=False) if its centroid lies within
    `region.depth_m` of any node of any face in any region. The check uses
    a KD-tree on face nodes for O((n_elem + n_face_nodes) log n) time.
    """
    n_elem = mesh.elements.shape[0]
    if not regions:
        return np.ones(n_elem, dtype=bool)

    # Element centroids (use TET4 corners — first 4 columns)
    corners = mesh.elements[:, :4]
    centroids = mesh.nodes[corners].mean(axis=1)   # (n_elem, 3)

    # Gather all preserved face-node coords with their per-face depth
    preserved_pts: list[np.ndarray] = []
    depths: list[float] = []
    for region in regions:
        for fid in region.face_ids:
            grp = mesh.surface_groups.get(fid)
            if grp is None:
                continue
            unique_nodes = np.unique(grp.ravel())
            preserved_pts.append(mesh.nodes[unique_nodes])
            depths.extend([float(region.depth_m)] * len(unique_nodes))
    if not preserved_pts:
        return np.ones(n_elem, dtype=bool)

    pts = np.vstack(preserved_pts)
    depth_per_pt = np.asarray(depths, dtype=np.float64)

    # KD-tree distance: for each centroid, distance to nearest preserved point
    try:
        from scipy.spatial import cKDTree
        tree = cKDTree(pts)
        max_depth = float(depth_per_pt.max())
        if max_depth == 0.0:
            # depth=0 → mark elements that share AT LEAST ONE node with any
            # preserved face. Use a simpler set-intersection test.
            preserved_node_set = set()
            for region in regions:
                for fid in region.face_ids:
                    grp = mesh.surface_groups.get(fid)
                    if grp is None:
                        continue
                    preserved_node_set.update(int(n) for n in np.unique(grp.ravel()))
            mask = np.ones(n_elem, dtype=bool)
            for e in range(n_elem):
                for k in range(corners.shape[1]):
                    if int(corners[e, k]) in preserved_node_set:
                        mask[e] = False
                        break
            return mask
        # Find each centroid's nearest preserved point and its depth
        d, idx = tree.query(centroids, k=1)
        # An element is preserved if its centroid distance <= the depth associated
        # with that nearest point.
        forced = d <= depth_per_pt[idx]
        return ~forced
    except ImportError:
        # Fallback: dense pairwise (slow but correct for small meshes)
        diff = centroids[:, None, :] - pts[None, :, :]
        d2 = np.sum(diff * diff, axis=2)
        d = np.sqrt(d2)
        forced = (d <= depth_per_pt[None, :]).any(axis=1)
        return ~forced
