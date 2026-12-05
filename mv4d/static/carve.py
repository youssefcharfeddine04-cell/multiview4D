"""
Depth carving: which parts of the capture area are filled by still things.

The visual hull carves with silhouettes: "this pixel shows background, so the
whole ray is empty". Still objects have no masks (nobody named them), but every
pixel has a DEPTH (Depth Anything 3, aligned to metres). A depth says more than
a silhouette: along the pixel's ray, everything CLOSER than the measured depth
is empty space, the surface is AT the depth, and behind it is unknown.

So for each small cube (voxel) of the area, each camera at each sampled frame votes:

    voxel in front of the measured surface (z < depth - tol)  -> "empty"
    voxel at or behind it                                      -> "could be filled"
    pixel shows a tracked (moving) object, or out of the image -> no vote

A voxel is kept (filled) if almost no vote says "empty" (at most `empty_frac` of
its votes).

The tolerance would make every object `tol` too fat (a voxel just in front of
the surface is not called empty). So near the surface we also average the
signed distance to the measured surface over all views that see it (like TSDF
fusion): the noise averages out and a voxel whose average says "in front" is
removed. The surface then lands where the views agree, without the bias. This is a visual hull made with depth, over all 4 cameras AND over
time:
* a still object is filled in every frame, so it stays;
* something moving that was not named (a passer-by) is empty in most frames
  at any given place, so it is carved away;
* the tracked objects abstain (their pixels are masked), and the space they
  hide in one frame is carved in other frames.

Limit: like any hull, places no camera sees (under a table top seen only from
above) stay filled.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from ..area import CaptureArea
from ..cameras import Camera
from ..measure.hull import VoxelGrid


def depth_carve(area: CaptureArea, views: list[tuple[Camera, np.ndarray, np.ndarray]], voxel: float = 0.02,
                tol: float = 0.03, rel_tol: float = 0.01, empty_frac: float = 0.1, min_votes: int = 3,
                floor_gap: float = 0.03, chunk: int = 1_000_000) -> VoxelGrid:
    """views: [(camera, metric depth (H, W), unknown mask (H, W)), ...] over cameras and frames.

    tol + rel_tol * depth : how far in front of the measured surface a voxel must be to be "empty".
    floor_gap             : voxels lower than this are the floor itself, not objects.
    """
    lo, hi = area.box()
    lo = lo + [0, floor_gap, 0]
    shape = np.maximum(np.ceil((hi - lo) / voxel).astype(int), 1)
    g = VoxelGrid(np.zeros(shape, bool), lo + voxel / 2, voxel)
    X = g.centres()
    inside = area.contains(X)
    idx = np.where(inside)[0]
    empty = np.zeros(len(idx), np.int32)
    filled = np.zeros(len(idx), np.int32)
    sdf_sum = np.zeros(len(idx))            # sum of (measured depth - voxel depth) near the surface
    sdf_n = np.zeros(len(idx), np.int32)
    for cam, depth, unknown in views:
        for s in range(0, len(idx), chunk):
            P = X[idx[s:s + chunk]]
            uv, z = cam.project(P)
            u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
            ok = (z > 0) & (u >= 0) & (u < cam.width) & (v >= 0) & (v < cam.height)
            d = np.full(len(P), np.nan)
            d[ok] = depth[v[ok], u[ok]]
            ok &= np.isfinite(d)
            ok[ok] &= ~unknown[v[ok], u[ok]]
            band = tol + rel_tol * np.nan_to_num(d)
            front = ok & (z < d - band)
            empty[s:s + chunk] += front
            filled[s:s + chunk] += ok & ~front
            near = ok & (np.abs(d - z) < band)
            sdf_sum[s:s + chunk] += np.where(near, d - z, 0)
            sdf_n[s:s + chunk] += near
    votes = empty + filled
    keep = (votes >= min_votes) & (empty <= empty_frac * votes)
    keep &= ~((sdf_n > 0) & (sdf_sum > 0))               # on average in front of the surface: empty
    occ = np.zeros(len(X), bool)
    occ[idx[keep]] = True
    g.occ = occ.reshape(shape)
    return g


def split_objects(g: VoxelGrid, min_volume_l: float = 0.5, open_iters: int = 1) -> list[VoxelGrid]:
    """One grid per still object: 3D connected components bigger than `min_volume_l` litres.
    A small opening first removes thin specks left by depth noise."""
    occ = ndimage.binary_opening(g.occ, iterations=open_iters) if open_iters else g.occ
    lab, n = ndimage.label(occ)
    out = []
    min_vox = min_volume_l / 1000 / g.voxel ** 3
    for k in range(1, n + 1):
        m = lab == k
        if m.sum() < min_vox:
            continue
        ijk = np.argwhere(m)
        a, b = ijk.min(0), ijk.max(0) + 1
        piece = VoxelGrid(m[a[0]:b[0], a[1]:b[1], a[2]:b[2]].copy(), g.origin + a * g.voxel, g.voxel)
        if a[1] == 0:
            # standing on the floor: the carved grid starts `floor_gap` above it, so extend the
            # bottom layer down to the floor (y = 0)
            n = int(round((piece.origin[1] - g.voxel / 2) / g.voxel))
            if n > 0:
                piece.occ = np.concatenate([np.repeat(piece.occ[:, :1], n, 1), piece.occ], 1)
                piece.origin = piece.origin - [0, n * g.voxel, 0]
        out.append(piece)
    return sorted(out, key=lambda x: -x.occ.sum())
