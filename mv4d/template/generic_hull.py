"""
M6.1 - Generic template: the smoothed visual hull of the rest frame.

Always available, works for any object. It is too fat in hollows (the hull's
limitation), but it is in the right place and roughly the right shape, which is
what the tracker needs. Specialised adapters replace it with a better shape.
"""
from __future__ import annotations

import numpy as np
from skimage import measure
from scipy import ndimage

from ..io import Capture
from ..measure.hull import VoxelGrid
from .base import Template, TemplateAdapter, largest_component, taubin_smooth


def mesh_from_grid(g: VoxelGrid, target_faces: int = 8000, sigma: float = 1.2):
    """Marching cubes with a step chosen so the mesh has about `target_faces` triangles."""
    vol = ndimage.gaussian_filter(np.pad(g.occ.astype(np.float32), 3), sigma)
    best = None
    for step in (1, 2, 3, 4, 5, 6):
        v, f, _, _ = measure.marching_cubes(vol, level=0.5, step_size=step)
        best = (v, f)
        if len(f) <= target_faces * 1.3:
            break
    v, f = best
    v = (v - 3) * g.voxel + g.origin
    return v, f[:, ::-1].astype(np.int64)


class GenericHullAdapter(TemplateAdapter):
    name = "generic_hull"

    def __init__(self, target_faces: int = 8000, smooth_iters: int = 15):
        self.target_faces = target_faces
        self.smooth_iters = smooth_iters

    def build(self, capture: Capture, rest_frame: int) -> Template:
        g = VoxelGrid.load(capture.measure_dir / f"grid_{rest_frame:05d}.npz")
        v, f = mesh_from_grid(g, self.target_faces)
        v, f = largest_component(v, f)
        v = taubin_smooth(v, f, self.smooth_iters)
        return Template(v, f, motion="graph", rest_frame=rest_frame, adapter=self.name)
