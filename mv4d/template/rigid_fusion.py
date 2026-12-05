"""
M6.2 - Rigid objects: shape-from-silhouette across time (Cheung, Baker, Kanade).

A rigid object that moves and turns shows different sides to the 4 cameras at
different times. If we know its motion, we can express every frame's cameras in
the OBJECT's own frame: 4 cameras x T frames become 4T "virtual cameras" all
looking at the same still object. Carving with all of them gives a much tighter
hull than any single frame.

With several objects, pixels covered by ANOTHER object are "unknown" for this
one (it may be hidden there): they do not vote. Because the occluder moves
differently from this object, the hidden parts are seen in other frames, and
carving across time fills them in.

Loop (2 rounds by default):
  0. start from the object's visual hull at the rest frame
  1. track the current template with the rigid motion model (M7)
  2. carve one hull from all frames' masks using the tracked poses
  3. this hull becomes the new template
"""
from __future__ import annotations

import numpy as np

from ..cameras import Camera
from ..geometry import axis_angle_to_matrix
from ..io import Capture
from ..measure.hull import VoxelGrid, carve
from .base import Template, TemplateAdapter, hull_template, largest_component, mesh_from_grid, taubin_smooth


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


def carve_across_time(capture: Capture, obj: int, rest_frame: int, rots: np.ndarray, trans: np.ndarray,
                      centre: np.ndarray, resolution: int = 128, tolerance_frac: float = 0.03, frames=None):
    """One hull of object `obj` from all frames: 4 x T virtual cameras, occluded pixels abstain."""
    cams = capture.cameras()
    T = len(rots)
    frames = frames if frames is not None else range(T)
    vcams, vmasks, vunknown = [], [], []
    for t in frames:
        vcams += virtual_cameras(cams, axis_angle_to_matrix(rots[t]), trans[t], centre)
        for c in cams:
            lab = capture.read_labels(c.name, t)
            vmasks.append(lab == obj)
            vunknown.append((lab > 0) & (lab != obj))       # another object in front: no vote
    # box: the object's rest-frame hull box, with a margin
    g0 = VoxelGrid.load(Capture.obj_dir(capture.measure_dir, obj) / f"grid_{rest_frame:05d}.npz")
    idx = np.argwhere(g0.occ)
    lo = g0.origin + idx.min(0) * g0.voxel - 0.05
    hi = g0.origin + idx.max(0) * g0.voxel + 0.05
    tol = int(np.ceil(tolerance_frac * len(vcams)))   # survive small pose and mask errors
    return carve(vcams, vmasks, lo, hi, float((hi - lo).max() / resolution), tolerance=tol,
                 unknown=vunknown, min_support=2)


class RigidFusionAdapter(TemplateAdapter):
    name = "rigid_fusion"

    def __init__(self, rounds: int = 2, resolution: int = 128, target_faces: int = 8000, track_cfg=None):
        self.rounds, self.resolution, self.target_faces = rounds, resolution, target_faces
        self.track_cfg = track_cfg

    def build(self, capture: Capture, obj: int, rest_frame: int) -> Template:
        from ..track.tracker import Tracker
        v, f = hull_template(capture, obj, rest_frame, self.target_faces)
        tpl = Template(v, f, motion="rigid", obj=obj, rest_frame=rest_frame, adapter=self.name)
        for r in range(self.rounds):
            res = Tracker(capture, tpl, self.track_cfg).run()
            rots = np.stack([res["params"][t]["rot"].cpu().numpy() for t in range(len(res["params"]))])
            trans = np.stack([res["params"][t]["trans"].cpu().numpy() for t in range(len(res["params"]))])
            centre = tpl.verts.mean(0)
            # every frame's cameras, in the rest frame (the tracker keeps the rest pose at identity)
            g = carve_across_time(capture, obj, rest_frame, rots, trans, centre, self.resolution)
            v, f = mesh_from_grid(g, self.target_faces)
            v, f = largest_component(v, f)
            v = taubin_smooth(v, f, 10)
            tpl = Template(v, f, motion="rigid", obj=obj, rest_frame=rest_frame, adapter=self.name,
                           data={"round": np.array(r + 1)})
        return tpl
