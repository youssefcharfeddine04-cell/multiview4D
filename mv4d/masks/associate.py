"""
M4b - Matching objects across the 4 cameras.

SAM 3 gives every object an identity that is stable over time, but only within
one camera: "instance 2" in cam_00 is not necessarily "instance 2" in cam_02.
We match them with geometry, using the calibration:

1. Pick a reference frame where every camera sees the same number N of objects
   (the capture protocol starts with the objects apart, so the rest frame works).
2. Carve the visual hull of ALL objects together (union of the instance masks).
   Objects that stand apart give N separate 3D blobs (connected components).
3. Project each blob's voxels into each camera and count how many land on each
   instance mask: an overlap matrix (blobs x instances) per camera.
4. Solve the assignment (Hungarian algorithm) that maximises the total overlap:
   blob b <-> instance i in that camera. Blob b becomes global object id b + 1.

Because SAM 3 keeps identities over time, one reference frame fixes the mapping
for the whole video. Instances that appear later (not present at the reference
frame) get label 255: "foreground, unknown object".
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from ..cameras import Camera
from ..measure.hull import auto_box, carve


def blobs_3d(cams: list[Camera], fg_masks: list[np.ndarray], voxel: float = 0.015, min_frac: float = 0.15):
    """3D connected components of the union visual hull.

    Returns (voxel centres of each blob, list of arrays), keeping blobs at least `min_frac`
    of the largest one (smaller ones are "ghosts": places where cones cross by chance).
    """
    lo, hi = auto_box(cams, fg_masks)
    g = carve(cams, fg_masks, lo, hi, voxel)
    lab, n = ndimage.label(g.occ)
    if n == 0:
        return []
    sizes = ndimage.sum(g.occ, lab, range(1, n + 1))
    centres = g.centres().reshape(*g.occ.shape, 3)
    keep = [i + 1 for i in np.argsort(-sizes) if sizes[i] >= min_frac * sizes.max()]
    return [centres[lab == k] for k in keep]


def overlap_matrix(cam: Camera, blobs: list[np.ndarray], raw: np.ndarray, ids: list[int]) -> np.ndarray:
    """Fraction of each blob's voxels that project onto each instance mask in this camera."""
    M = np.zeros((len(blobs), len(ids)))
    for b, X in enumerate(blobs):
        uv, z = cam.project(X)
        u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
        ok = (z > 0) & (u >= 0) & (u < cam.width) & (v >= 0) & (v < cam.height)
        hit = raw[v[ok], u[ok]]
        for j, i in enumerate(ids):
            M[b, j] = (hit == i).sum() / max(len(X), 1)
    return M


def associate(cams: list[Camera], raw_seq: dict[str, list[np.ndarray]], candidate_frames: list[int],
              min_overlap: float = 0.3) -> dict:
    """Find a reference frame and map every camera's raw instance ids to global object ids.

    raw_seq: {camera name: [raw label image per frame]} (0 = background, i = SAM instance i).
    Returns {"frame": t, "n_objects": N, "mapping": {cam: {raw id: global id}}}.
    """
    names = [c.name for c in cams]
    for t in candidate_frames:
        ids = {n: sorted(int(i) for i in np.unique(raw_seq[n][t]) if i > 0) for n in names}
        counts = {len(v) for v in ids.values()}
        if len(counts) != 1 or 0 in counts:
            continue                                    # cameras disagree on how many objects they see
        N = counts.pop()
        blobs = blobs_3d(cams, [raw_seq[n][t] > 0 for n in names])
        if len(blobs) != N:
            continue                                    # objects touch (merged blob) or ghosts remain
        mapping, ok = {}, True
        for cam in cams:
            M = overlap_matrix(cam, blobs, raw_seq[cam.name][t], ids[cam.name])
            rows, cols = linear_sum_assignment(-M)      # maximise the total overlap
            if (M[rows, cols] < min_overlap).any():
                ok = False
                break
            mapping[cam.name] = {ids[cam.name][c]: int(r) + 1 for r, c in zip(rows, cols)}
        if ok:
            return {"frame": t, "n_objects": N, "mapping": mapping}
    raise RuntimeError("no frame where all cameras see the same separated objects: start the take "
                       "with the objects apart (see the capture protocol), or add candidate frames")


def apply_mapping(raw: np.ndarray, mapping: dict[int, int]) -> np.ndarray:
    """Raw SAM ids -> global object ids; unmapped foreground -> 255."""
    out = np.where(raw > 0, 255, 0).astype(np.uint8)
    for r, g in mapping.items():
        out[raw == r] = g
    return out
