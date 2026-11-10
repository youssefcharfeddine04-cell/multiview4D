"""
M6.2 - Rigid objects: shape-from-silhouette across time (Cheung, Baker, Kanade).

A rigid object that moves and turns shows different sides to the 4 cameras at
different times. If we know its motion, we can express every frame's cameras in
the OBJECT's own frame: 4 cameras x T frames become 4T "virtual cameras" all
looking at the same still object. Carving with all of them gives a much tighter
hull than any single frame.

Loop (2 rounds by default):
  1. track the current template with the rigid motion model (M7)
  2. carve one hull from all frames' masks using the tracked poses
  3. this hull becomes the new template
"""
from __future__ import annotations

import numpy as np

from ..cameras import Camera
from ..geometry import axis_angle_to_matrix
from ..io import Capture
from ..measure.hull import carve
from .base import Template, TemplateAdapter, largest_component, taubin_smooth
from .generic_hull import GenericHullAdapter, mesh_from_grid


def virtual_cameras(cams: list[Camera], R_t: np.ndarray, T_t: np.ndarray, centre: np.ndarray) -> list[Camera]:
    """Cameras of one frame expressed in the object's rest frame.

    Object motion: X_t = R_t (X_rest - c) + c + T_t
    Camera:        x_cam = R X_t + t   ->   x_cam = (R R_t) X_rest + R (c - R_t c + T_t) + t
    """
    out = []
    for cam in cams:
        R = cam.R @ R_t
        t = cam.R @ (centre - R_t @ centre + T_t) + cam.t
        out.append(Camera(cam.name, cam.width, cam.height, cam.K, R, t))
    return out


def carve_across_time(capture: Capture, rots: np.ndarray, trans: np.ndarray, centre: np.ndarray,
                      resolution: int = 128, tolerance_frac: float = 0.03, frames=None):
    cams = capture.cameras()
    T = len(rots)
    frames = frames if frames is not None else range(T)
    vcams, vmasks = [], []
    for t in frames:
        vcams += virtual_cameras(cams, axis_angle_to_matrix(rots[t]), trans[t], centre)
        vmasks += capture.read_masks(t)
    # box: rest-frame hull box with a margin
    from ..measure.hull import VoxelGrid
    g0 = VoxelGrid.load(capture.measure_dir / f"grid_{0:05d}.npz")
    idx = np.argwhere(g0.occ)
    lo = g0.origin + idx.min(0) * g0.voxel - 0.05
    hi = g0.origin + idx.max(0) * g0.voxel + 0.05
    tol = int(np.ceil(tolerance_frac * len(vcams)))   # survive small pose and mask errors
    return carve(vcams, vmasks, lo, hi, float((hi - lo).max() / resolution), tolerance=tol)


class RigidFusionAdapter(TemplateAdapter):
    name = "rigid_fusion"

    def __init__(self, rounds: int = 2, resolution: int = 128, target_faces: int = 8000, track_cfg=None):
        self.rounds, self.resolution, self.target_faces = rounds, resolution, target_faces
        self.track_cfg = track_cfg

    def build(self, capture: Capture, rest_frame: int) -> Template:
        from ..track.tracker import Tracker
        tpl = GenericHullAdapter(self.target_faces).build(capture, rest_frame)
        tpl.motion = "rigid"
        for r in range(self.rounds):
            res = Tracker(capture, tpl, self.track_cfg).run()
            rots = np.stack([res["params"][t]["rot"].cpu().numpy() for t in range(len(res["params"]))])
            trans = np.stack([res["params"][t]["trans"].cpu().numpy() for t in range(len(res["params"]))])
            centre = tpl.verts.mean(0)
            # bring every frame's cameras into the rest frame (the rest frame's pose is the identity
            # only if rest_frame's parameters are zero, which the tracker guarantees)
            g = carve_across_time(capture, rots, trans, centre, self.resolution)
            g.origin = g.origin  # carved directly in rest-frame coordinates
            v, f = mesh_from_grid(g, self.target_faces)
            v, f = largest_component(v, f)
            v = taubin_smooth(v, f, 10)
            tpl = Template(v, f, motion="rigid", rest_frame=rest_frame, adapter=self.name,
                           data={"round": np.array(r + 1)})
        return tpl
