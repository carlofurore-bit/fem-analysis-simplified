"""Streamline integration via RK4.

Given a velocity field (callable point → velocity), integrate seed points
forward in time until they leave a bounding box. Returns a list of polylines
(one per seed) that the viewer can render as colored tubes.
"""

from __future__ import annotations

from typing import Callable

import numpy as np


def trace_streamlines(
    velocity_fn: Callable[[np.ndarray], np.ndarray],
    seeds: np.ndarray,            # (S, 3)
    bbox_min: np.ndarray,         # (3,)
    bbox_max: np.ndarray,         # (3,)
    *,
    step_size: float = 0.0,       # 0 → auto (1% of bbox diagonal)
    max_steps: int = 1000,
    integrate_backward: bool = False,
) -> list[np.ndarray]:
    """Forward (or backward) RK4 integration of seed points through the field.

    Each returned polyline is an (M, 3) array of points along the streamline,
    starting at the seed. Streamlines that exit the bounding box are
    truncated; streamlines that hit a stagnation point (|u| → 0) are stopped.
    """
    if step_size <= 0:
        step_size = 0.01 * float(np.linalg.norm(bbox_max - bbox_min))

    sign = -1.0 if integrate_backward else 1.0
    polylines: list[np.ndarray] = []
    for seed in seeds:
        pts = [seed.copy()]
        x = seed.copy()
        for _ in range(max_steps):
            # RK4
            k1 = velocity_fn(x[None, :])[0]
            if np.linalg.norm(k1) < 1e-9:
                break
            k2 = velocity_fn((x + 0.5 * step_size * sign * k1)[None, :])[0]
            k3 = velocity_fn((x + 0.5 * step_size * sign * k2)[None, :])[0]
            k4 = velocity_fn((x + step_size * sign * k3)[None, :])[0]
            x = x + (sign * step_size / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            if np.any(x < bbox_min) or np.any(x > bbox_max):
                pts.append(x.copy())
                break
            pts.append(x.copy())
        polylines.append(np.asarray(pts, dtype=np.float64))
    return polylines


def disk_seeds(
    center: tuple[float, float, float],
    normal: tuple[float, float, float],
    radius: float,
    n_seeds: int = 24,
) -> np.ndarray:
    """Generate `n_seeds` points evenly distributed on a circular disk.

    Used to seed streamlines from a user-defined inlet patch.
    """
    c = np.asarray(center, dtype=np.float64)
    n = np.asarray(normal, dtype=np.float64)
    n /= max(float(np.linalg.norm(n)), 1e-12)
    # Build two orthonormal in-plane axes
    if abs(n[0]) < 0.9:
        u = np.array([1.0, 0.0, 0.0])
    else:
        u = np.array([0.0, 1.0, 0.0])
    e1 = u - n * np.dot(u, n)
    e1 /= max(float(np.linalg.norm(e1)), 1e-12)
    e2 = np.cross(n, e1)
    # Polar lattice (rings of seeds)
    rings = max(2, int(np.sqrt(n_seeds)))
    pts = []
    for r_idx in range(1, rings + 1):
        r = (r_idx / rings) * radius
        n_on_ring = max(1, int(2 * np.pi * r / (radius / rings)))
        for k in range(n_on_ring):
            t = (k / n_on_ring) * 2 * np.pi
            pts.append(c + r * (np.cos(t) * e1 + np.sin(t) * e2))
            if len(pts) >= n_seeds:
                break
        if len(pts) >= n_seeds:
            break
    return np.asarray(pts[:n_seeds], dtype=np.float64)


def line_seeds(
    p_start: tuple[float, float, float],
    p_end: tuple[float, float, float],
    n_seeds: int,
) -> np.ndarray:
    """Linear array of seeds between two points (useful for a free-stream
    inlet rake when the user hasn't specified an inlet disk)."""
    p0 = np.asarray(p_start, dtype=np.float64)
    p1 = np.asarray(p_end, dtype=np.float64)
    t = np.linspace(0.0, 1.0, n_seeds)[:, None]
    return p0 + t * (p1 - p0)
