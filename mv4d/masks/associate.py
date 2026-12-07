"""
M4b - Matching objects across the 4 cameras.

SAM 3 gives every object an identity that is stable over time, but only within
one camera: "instance 2" in cam_00 is not necessarily "instance 2" in cam_02.
We match them with geometry, using the calibration, and it works even when the
objects touch (a person holding a box) for the whole take:

1. Reference camera: the camera that sees the most objects. Its SAM ids define
   the objects (stable over time, thanks to SAM's video memory).
2. At many frames spread over the take:
   a. carve the visual hull of ALL objects together (union of the instance masks
      of each camera), inside the capture area. Touching objects give one blob;
      that is fine.
   b. every camera PAINTS the hull with its own ids: each pixel gives its
      instance id to the voxels it sees first (the front layer, z-buffer); the
      voxels it cannot see take the id of the nearest painted voxel of the same
      blob. Each camera now splits the hull into its own objects.
   c. for every other camera k, count the voxels painted (reference id a, camera
      k id b): a table of shared voxels.
3. The tables are added over all frames: an object hidden from a camera at one
   frame is matched at frames where it is visible, and the noise of single
   frames (the hull is fatter than the objects, the hidden side is guessed)
   averages out.
4. Hungarian algorithm on each summed table: the one-to-one pairing with the most
   shared voxels. A pair is kept if its shared voxels are at least `min_overlap`
   of the SMALLER of the two objects' voxels (so a ball held by a person is not
   drowned by the person's size).

Instances that match nothing (outside the area, never seen together with the
reference camera) get label 255: "foreground, unknown object".
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from ..area import CaptureArea
from ..cameras import Camera
from ..measure.hull import auto_box, carve


def union_hull(cams: list[Camera], fg_masks: list[np.ndarray], voxel: float = 0.02,
               area: CaptureArea | None = None, min_frac: float = 0.02):
    """Voxel centres of the union visual hull inside the area, and the blob (connected
    component) of each voxel. Ghost blobs (smaller than `min_frac` of the largest, or
    centred outside the area) are dropped."""
    try:
        lo, hi = auto_box(cams, fg_masks, search=area.box() if area is not None else None)
    except RuntimeError:
        return np.zeros((0, 3)), np.zeros(0, int)
    g = carve(cams, fg_masks, lo, hi, voxel)
    lab, n = ndimage.label(g.occ)
    if n == 0:
        return np.zeros((0, 3)), np.zeros(0, int)
    sizes = ndimage.sum(g.occ, lab, range(1, n + 1))
    centres = g.centres().reshape(*g.occ.shape, 3)
    X, comp = [], []
    for i in range(n):
        if sizes[i] < max(20, min_frac * sizes.max()):
            continue
        P = centres[lab == i + 1]
        if area is not None and not area.contains(P.mean(0, keepdims=True))[0]:
            continue
        X.append(P)
        comp.append(np.full(len(P), i))
    if not X:
        return np.zeros((0, 3)), np.zeros(0, int)
    return np.concatenate(X), np.concatenate(comp)


def paint(cam: Camera, raw: np.ndarray, X: np.ndarray, comp: np.ndarray, voxel: float) -> np.ndarray:
    """This camera's instance id for every voxel (0 where it has no opinion).

    Front layer: per image cell about one voxel wide, the voxels nearest to the camera
    take the id of their pixel. The rest of each blob takes the id of its nearest
    painted voxel; a blob this camera does not see at all stays 0."""
    uv, z = cam.project(X)
    cell = max(1.0, voxel * cam.K[0, 0] / float(np.median(z)))
    cu, cv_ = np.floor(uv[:, 0] / cell).astype(np.int64), np.floor(uv[:, 1] / cell).astype(np.int64)
    ok = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < cam.width) & (uv[:, 1] >= 0) & (uv[:, 1] < cam.height)
    key = cv_ * 100000 + cu
    sel = np.where(ok)[0]
    lbl = np.zeros(len(X), np.int64)
    if len(sel) == 0:
        return lbl
    order = sel[np.lexsort((z[sel], key[sel]))]
    cells, first = np.unique(key[order], return_index=True)
    zcell = z[order][first]
    pos = np.clip(np.searchsorted(cells, key), 0, len(cells) - 1)
    zmin = np.where(cells[pos] == key, zcell[pos], np.inf)
    front = ok & (z <= zmin + 1.5 * voxel)
    u = np.clip(np.round(uv[:, 0]).astype(int), 0, cam.width - 1)
    v = np.clip(np.round(uv[:, 1]).astype(int), 0, cam.height - 1)
    ids = raw[v, u].astype(np.int64)
    painted = front & (ids > 0)
    lbl[painted] = ids[painted]
    for c in np.unique(comp):                         # fill each blob from its own painted voxels
        inb = comp == c
        src = inb & painted
        dst = inb & ~painted
        if src.any() and dst.any():
            _, j = cKDTree(X[src]).query(X[dst])
            lbl[dst] = lbl[src][j]
    return lbl


def associate(cams: list[Camera], raw_seq: dict[str, list[np.ndarray]], candidate_frames: list[int],
              min_overlap: float = 0.3, area: CaptureArea | None = None, voxel: float = 0.02) -> dict:
    """Map every camera's raw instance ids to global object ids.

    raw_seq: {camera name: [raw label image per frame]} (0 = background, i = SAM instance i).
    Returns {"frame": first frame used, "frames": frames used, "reference_camera": name,
             "n_objects": N, "mapping": {cam: {raw id: global id}}, "warnings": [...]}.
    """
    names = [c.name for c in cams]
    frames = sorted(set(candidate_frames))
    # 1. reference camera: the one whose ids are present in the most of the frames
    seen = {n: {} for n in names}
    for n in names:
        for t in frames:
            for i in np.unique(raw_seq[n][t]):
                if i > 0:
                    seen[n][int(i)] = seen[n].get(int(i), 0) + 1
    steady = {n: [i for i, c in seen[n].items() if c >= max(1, 0.1 * len(frames))] for n in names}
    ref = max(names, key=lambda n: (len(steady[n]), sum(seen[n].values())))
    # 2-3. shared voxels, summed over frames
    shared = {n: {} for n in names if n != ref}
    size = {n: {} for n in names}
    used = []
    for t in frames:
        X, comp = union_hull(cams, [raw_seq[n][t] > 0 for n in names], voxel, area)
        if len(X) == 0:
            continue
        used.append(t)
        painted = {c.name: paint(c, raw_seq[c.name][t], X, comp, voxel) for c in cams}
        for n in names:
            ids, cnt = np.unique(painted[n][painted[n] > 0], return_counts=True)
            for i, k in zip(ids, cnt):
                size[n][int(i)] = size[n].get(int(i), 0) + int(k)
        a = painted[ref]
        for n in shared:
            b = painted[n]
            both = (a > 0) & (b > 0)
            pairs, cnt = np.unique(np.stack([a[both], b[both]], 1), axis=0, return_counts=True)
            for (i, j), k in zip(pairs, cnt):
                shared[n][(int(i), int(j))] = shared[n].get((int(i), int(j)), 0) + int(k)
    if not used or not size[ref]:
        raise RuntimeError("the objects were not found inside the capture area in any frame: check "
                           "area/preview_cam_XX.jpg and the masks")
    # global ids: the reference camera's objects, largest first (ignore specks: < 1% of the largest)
    big = max(size[ref].values())
    ref_ids = sorted((i for i, s in size[ref].items() if s >= 0.01 * big), key=lambda i: -size[ref][i])
    mapping = {ref: {i: g + 1 for g, i in enumerate(ref_ids)}}
    warnings = []
    # 4. Hungarian per camera on the summed table
    for n, tab in shared.items():
        cols = sorted({j for (_, j) in tab})
        if not cols:
            mapping[n] = {}
            warnings.append(f"{n}: no instance matched")
            continue
        M = np.zeros((len(ref_ids), len(cols)))
        for (i, j), k in tab.items():
            if i in mapping[ref]:
                M[ref_ids.index(i), cols.index(j)] = k
        rows, cc = linear_sum_assignment(-M)
        mapping[n] = {}
        for r, c in zip(rows, cc):
            denom = min(size[ref][ref_ids[r]], size[n].get(cols[c], 0)) or 1
            if M[r, c] / denom >= min_overlap:
                mapping[n][cols[c]] = r + 1
            elif M[r, c] > 0:
                warnings.append(f"{n}: instance {cols[c]} only shares {M[r, c] / denom:.0%} with object {r + 1}")
        # an instance split between two objects (SAM swapped ids in this camera?)
        for c, j in enumerate(cols):
            col = np.sort(M[:, c])[::-1]
            if len(col) > 1 and col[1] > 0.5 * col[0] > 0:
                warnings.append(f"{n}: instance {j} overlaps two objects (possible id swap by SAM)")
    return {"frame": used[0], "frames": used, "reference_camera": ref, "n_objects": len(ref_ids),
            "mapping": mapping, "warnings": warnings}


def apply_mapping(raw: np.ndarray, mapping: dict[int, int]) -> np.ndarray:
    """Raw SAM ids -> global object ids; unmapped foreground -> 255."""
    out = np.where(raw > 0, 255, 0).astype(np.uint8)
    for r, g in mapping.items():
        out[raw == r] = g
    return out
