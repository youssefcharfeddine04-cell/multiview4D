"""
M5a - Visual hull by voxel carving.

Idea: fill a box with small cubes (voxels). Project the centre of every voxel
into every camera. If it falls outside the object's mask in ANY camera, no
object can be there, so the voxel is carved away. What survives is the visual
hull: the largest shape whose outline matches all 4 masks. It always contains
the real object (if masks and calibration are right), but it is too big in
hollows and between cameras.

Steps
-----
1. coarse carve in a large box around the rig centre -> find where the object is
2. fine carve in a tight box around it
3. marching cubes -> triangle mesh
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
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
          voxel: float, tolerance: int = 0, chunk: int = 2_000_000) -> VoxelGrid:
    """Carve a box [lo, hi] (world, metres) with cubes of side `voxel`.

    tolerance: a voxel may fall outside the mask in at most this many cameras
               (use 1 to survive one bad mask, at the cost of a fatter hull).
    Voxels that project outside a camera's image count as outside the object
    (the capture protocol keeps the whole object in every frame).
    """
    shape = np.maximum(np.ceil((hi - lo) / voxel).astype(int), 1)
    grid = VoxelGrid(np.zeros(shape, bool), lo + voxel / 2, voxel)
    X = grid.centres()
    outside_votes = np.zeros(len(X), np.int16)
    for cam, m in zip(cams, masks):
        for s in range(0, len(X), chunk):
            uv, z = cam.project(X[s:s + chunk])
            u = np.round(uv[:, 0]).astype(int)
            v = np.round(uv[:, 1]).astype(int)
            inside_img = (z > 0) & (u >= 0) & (u < cam.width) & (v >= 0) & (v < cam.height)
            hit = np.zeros(len(u), bool)
            hit[inside_img] = m[v[inside_img], u[inside_img]]
            outside_votes[s:s + chunk] += ~hit
    grid.occ = (outside_votes <= tolerance).reshape(shape)
    return grid


def auto_box(cams: list[Camera], masks: list[np.ndarray], search_radius: float = 1.2,
             search_height: float = 2.2, coarse_voxel: float = 0.03, margin: float = 0.05):
    """Find the object's bounding box with a coarse carve around the board centre."""
    lo = np.array([-search_radius, 0.0, -search_radius])
    hi = np.array([search_radius, search_height, search_radius])
    g = carve(cams, masks, lo, hi, coarse_voxel, tolerance=0)
    if not g.occ.any():
        raise RuntimeError("visual hull is empty: check masks and calibration")
    idx = np.argwhere(g.occ)
    blo = g.origin + idx.min(0) * g.voxel - margin
    bhi = g.origin + idx.max(0) * g.voxel + margin
    blo[1] = max(blo[1], -0.02)
    return blo, bhi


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
