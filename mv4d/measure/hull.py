"""
M5a - Visual hull by voxel carving, for several objects that can hide each other.

Idea: fill a box with small cubes (voxels). Project the centre of every voxel
into every camera. If it falls outside the object's mask in ANY camera, no
object can be there, so the voxel is carved away. What survives is the visual
hull: the largest shape whose outline matches all 4 masks. It always contains
the real object (if masks and calibration are right), but it is too big in
hollows and between cameras.

Several objects and occlusion
-----------------------------
Carving object B alone fails when A stands in front of B: in that camera B's
hidden part shows A's label, so B's mask says "not B" and that part of B would
be carved away. So we carve in two stages:

1. UNION hull: carve with "any object" masks. Only true background removes
   space, so a hidden object is never carved by its occluder.
2. LABELLING with visibility: in each camera, the voxels nearest to the camera
   along each ray are the ones it actually sees (a z-buffer over the voxels).
   Each visible voxel gets a vote for the label of its pixel. Every voxel takes
   the label with the most votes; voxels no camera sees (inside the objects)
   take the label of the nearest labelled voxel.
3. Each object's hull = the union voxels with its label (largest 3D blob).

Steps
-----
1. coarse carve in a large box around the rig centre -> find where the objects are
2. fine carve of the union, then labelling -> one voxel grid per object
3. marching cubes -> one triangle mesh per object
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage import measure

from ..cameras import Camera


@dataclass
class VoxelGrid:
    occ: np.ndarray        # (nx, ny, nz) bool, True = inside the hull
    origin: np.ndarray     # world position of voxel (0, 0, 0)'s centre
    voxel: float           # voxel size in metres

    def centres(self) -> np.ndarray:
        idx = np.stack(np.meshgrid(*[np.arange(n) for n in self.occ.shape], indexing="ij"), -1)
        return self.origin + idx.reshape(-1, 3) * self.voxel

    def contains(self, X: np.ndarray, margin_vox: int = 0) -> np.ndarray:
        """True for world points that fall in an occupied voxel (optionally dilated)."""
        occ = ndimage.binary_dilation(self.occ, iterations=margin_vox) if margin_vox else self.occ
        ijk = np.round((X - self.origin) / self.voxel).astype(int)
        ok = ((ijk >= 0) & (ijk < np.array(occ.shape))).all(1)
        out = np.zeros(len(X), bool)
        out[ok] = occ[ijk[ok, 0], ijk[ok, 1], ijk[ok, 2]]
        return out

    def save(self, path) -> None:
        np.savez_compressed(path, occ=np.packbits(self.occ), shape=self.occ.shape,
                            origin=self.origin, voxel=self.voxel)

    @staticmethod
    def load(path) -> "VoxelGrid":
        d = np.load(path)
        shape = tuple(d["shape"])
        occ = np.unpackbits(d["occ"])[:np.prod(shape)].reshape(shape).astype(bool)
        return VoxelGrid(occ, d["origin"], float(d["voxel"]))


def carve(cams: list[Camera], masks: list[np.ndarray], lo: np.ndarray, hi: np.ndarray,
          voxel: float, tolerance: int = 0, unknown: list[np.ndarray] | None = None,
          min_support: int = 0, chunk: int = 2_000_000) -> VoxelGrid:
    """Carve a box [lo, hi] (world, metres) with cubes of side `voxel`.

    tolerance  : a voxel may fall outside the mask in at most this many cameras.
    unknown    : optional masks of pixels where a camera abstains (e.g. another object is in
                 front, so this object may be hidden there): no vote either way.
    min_support: a voxel must land INSIDE the mask in at least this many cameras.
    Voxels that project outside a camera's image count as outside the object
    (the capture protocol keeps the whole scene in every frame).
    """
    shape = np.maximum(np.ceil((hi - lo) / voxel).astype(int), 1)
    grid = VoxelGrid(np.zeros(shape, bool), lo + voxel / 2, voxel)
    X = grid.centres()
    outside_votes = np.zeros(len(X), np.int16)
    inside_votes = np.zeros(len(X), np.int16)
    for c_idx, (cam, m) in enumerate(zip(cams, masks)):
        unk = unknown[c_idx] if unknown is not None else None
        for s in range(0, len(X), chunk):
            uv, z = cam.project(X[s:s + chunk])
            u = np.round(uv[:, 0]).astype(int)
            v = np.round(uv[:, 1]).astype(int)
            inside_img = (z > 0) & (u >= 0) & (u < cam.width) & (v >= 0) & (v < cam.height)
            hit = np.zeros(len(u), bool)
            hit[inside_img] = m[v[inside_img], u[inside_img]]
            abstain = np.zeros(len(u), bool)
            if unk is not None:
                abstain[inside_img] = unk[v[inside_img], u[inside_img]] & ~hit[inside_img]
            outside_votes[s:s + chunk] += ~hit & ~abstain
            inside_votes[s:s + chunk] += hit
    grid.occ = ((outside_votes <= tolerance) & (inside_votes >= min_support)).reshape(shape)
    return grid


def label_voxels(cams: list[Camera], labels: list[np.ndarray], g: VoxelGrid) -> np.ndarray:
    """Object label of every occupied voxel of a union hull (0 for empty voxels).

    A camera only votes for the voxels it SEES: along each ray, the voxels nearest to the
    camera. Visibility uses a z-buffer of voxel centres on a grid of cells about one voxel
    wide in the image (so the voxels tile the image without gaps).
    """
    idx = np.argwhere(g.occ)
    X = g.origin + idx * g.voxel
    n_obj = 255
    votes = np.zeros((len(X), n_obj + 1), np.int16)
    for cam, lab in zip(cams, labels):
        uv, z = cam.project(X)
        cell = max(1.0, g.voxel * cam.K[0, 0] / float(np.median(z)))      # voxel size in pixels
        cu, cv_ = np.floor(uv[:, 0] / cell).astype(int), np.floor(uv[:, 1] / cell).astype(int)
        ok = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < cam.width) & (uv[:, 1] >= 0) & (uv[:, 1] < cam.height)
        key = cv_.astype(np.int64) * 100000 + cu
        # nearest voxel depth per image cell: sort by (cell, depth), take the first of each cell
        sel_ok = np.where(ok)[0]
        order = sel_ok[np.lexsort((z[sel_ok], key[sel_ok]))]
        cells, first = np.unique(key[order], return_index=True)
        zcell = z[order][first]
        pos = np.clip(np.searchsorted(cells, key), 0, len(cells) - 1)
        zmin = np.where(cells[pos] == key, zcell[pos], np.inf)
        visible = ok & (z <= zmin + 1.5 * g.voxel)       # the front layer, about one voxel thick
        u = np.clip(np.round(uv[:, 0]).astype(int), 0, cam.width - 1)
        v = np.clip(np.round(uv[:, 1]).astype(int), 0, cam.height - 1)
        l = lab[v, u].astype(int)
        sel = visible & (l > 0) & (l < 255)
        np.add.at(votes, (np.where(sel)[0], l[sel]), 1)
    lbl = votes.argmax(1)
    has = votes.max(1) > 0
    if has.any() and (~has).any():                        # unseen interior voxels: nearest seen voxel
        _, j = cKDTree(X[has]).query(X[~has])
        lbl[~has] = lbl[has][j]
    out = np.zeros(g.occ.shape, np.int16)
    out[idx[:, 0], idx[:, 1], idx[:, 2]] = lbl
    return out


def object_hulls(cams: list[Camera], labels: list[np.ndarray], obj_ids: list[int], resolution: int = 128,
                 box=None) -> dict[int, VoxelGrid]:
    """One voxel grid per object, carved with occlusion handling (see the top of this file)."""
    fg = [l > 0 for l in labels]
    lo, hi = box if box is not None else auto_box(cams, fg)
    voxel = float((hi - lo).max() / resolution)
    union = carve(cams, fg, lo, hi, voxel)
    lab3d = label_voxels(cams, labels, union)
    out = {}
    for k in obj_ids:
        occ = lab3d == k
        cc, n = ndimage.label(occ)
        if n > 1:                                          # keep the object's largest blob
            sizes = ndimage.sum(occ, cc, range(1, n + 1))
            occ = cc == (1 + int(np.argmax(sizes)))
        out[k] = VoxelGrid(occ, union.origin.copy(), union.voxel)
    return out


def auto_box(cams: list[Camera], masks: list[np.ndarray], search=None, coarse_voxel: float = 0.03,
             margin: float = 0.05):
    """Find the objects' bounding box with a coarse carve inside `search` (lo, hi): the
    capture area's box (default: 1.2 m around the board centre, 2.2 m high)."""
    lo, hi = search if search is not None else (np.array([-1.2, 0.0, -1.2]), np.array([1.2, 2.2, 1.2]))
    g = carve(cams, masks, lo, hi, coarse_voxel, tolerance=0)
    if not g.occ.any():
        raise RuntimeError("visual hull is empty: check masks and calibration")
    idx = np.argwhere(g.occ)
    blo = g.origin + idx.min(0) * g.voxel - margin
    bhi = g.origin + idx.max(0) * g.voxel + margin
    blo[1] = max(blo[1], -0.02)
    return np.maximum(blo, lo - margin), np.minimum(bhi, hi + margin)


def visual_hull(cams: list[Camera], masks: list[np.ndarray], resolution: int = 128,
                tolerance: int = 0, box=None) -> VoxelGrid:
    """Visual hull with about `resolution` voxels along the longest side of the object's box."""
    lo, hi = box if box is not None else auto_box(cams, masks)
    voxel = float((hi - lo).max() / resolution)
    g = carve(cams, masks, lo, hi, voxel, tolerance)
    # keep the largest connected part (removes "ghost" blobs where cones cross by chance)
    lab, n = ndimage.label(g.occ)
    if n > 1:
        sizes = ndimage.sum(g.occ, lab, range(1, n + 1))
        g.occ = lab == (1 + int(np.argmax(sizes)))
    return g


def grid_to_mesh(g: VoxelGrid, smooth_sigma: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Marching cubes on the (slightly blurred) occupancy -> vertices (world), faces."""
    vol = np.pad(g.occ.astype(np.float32), 2)
    if smooth_sigma > 0:
        vol = ndimage.gaussian_filter(vol, smooth_sigma)
    verts, faces, _, _ = measure.marching_cubes(vol, level=0.5)
    verts = (verts - 2) * g.voxel + g.origin
    return verts, faces[:, ::-1].astype(np.int64)   # flip so normals point outwards
