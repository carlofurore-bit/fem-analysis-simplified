"""CFD-lite: 3D potential-flow panel solver + streamlines + drag estimate."""

from femas.analysis.cfd.drag import DragEstimate, estimate_drag, frontal_area
from femas.analysis.cfd.panel_solver import PanelSolution, solve_panel_flow
from femas.analysis.cfd.streamlines import disk_seeds, line_seeds, trace_streamlines

__all__ = [
    "PanelSolution",
    "solve_panel_flow",
    "DragEstimate",
    "estimate_drag",
    "frontal_area",
    "trace_streamlines",
    "disk_seeds",
    "line_seeds",
]
