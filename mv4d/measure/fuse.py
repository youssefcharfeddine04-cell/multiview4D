"""
M5c - Fuse depth maps into one point cloud of the object per frame.

1. Back-project masked depth pixels of each camera to 3D (Camera.backproject).
2. Keep only points inside the visual hull (a safe outer bound): this removes
   depth-network mistakes in front of or behind the object.
3. Remove isolated points (statistical outlier removal).
4. Voxel down-sampling (one point per small cube) and normals (PCA of neighbours).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from ..cameras import Camera
from .hull import VoxelGrid


def backproject_masked(cam: Camera, depth: np.ndarray, mask: np.ndarray, step: int = 2):
    """3D points of the masked pixels (every `step`-th pixel), plus their view directions."""
    v, u = np.nonzero(mask[::step, ::step])
    v, u = v * step, u * step
    z = depth[v, u]
    ok = np.isfinite(z) & (z > 0)
    uv = np.stack([u[ok], v[ok]], -1).astype(float)
    X = cam.backproject(uv, z[ok])
    return X, cam.center


def remove_outliers(X: np.ndarray, k: int = 8, std_ratio: float = 2.0) -> np.ndarray:
    if len(X) <= k:
        return np.ones(len(X), bool)
    d, _ = cKDTree(X).query(X, k + 1)
    mean_d = d[:, 1:].mean(1)
    return mean_d < mean_d.mean() + std_ratio * mean_d.std()


def voxel_downsample(X: np.ndarray, voxel: float) -> np.ndarray:
    keys = np.floor(X / voxel).astype(np.int64)
    _, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = inv.ravel()
    out = np.zeros((inv.max() + 1, 3))
    np.add.at(out, inv, X)
    return out / np.bincount(inv)[:, None]


def estimate_normals(X: np.ndarray, viewpoints: np.ndarray, k: int = 12) -> np.ndarray:
    """Normal = direction of least spread among the k nearest neighbours, turned towards the camera."""
    _, idx = cKDTree(X).query(X, min(k, len(X)))
    nb = X[idx] - X[idx].mean(1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", nb, nb)
    _, vecs = np.linalg.eigh(cov)
    n = vecs[:, :, 0]
    flip = ((viewpoints - X) * n).sum(1) < 0
    n[flip] *= -1
    return n


def fuse_frame(cams: list[Camera], depths: list[np.ndarray], masks: list[np.ndarray],
               grid: VoxelGrid | None, voxel: float = 0.005, hull_margin_vox: int = 2):
    """Returns points (N, 3) and normals (N, 3) for one frame."""
    pts, views = [], []
    for cam, d, m in zip(cams, depths, masks):
        X, c = backproject_masked(cam, d, m)
        pts.append(X)
        views.append(np.repeat(c[None], len(X), 0))
    X, V = np.concatenate(pts), np.concatenate(views)
    if grid is not None:
        keep = grid.contains(X, margin_vox=hull_margin_vox)
        X, V = X[keep], V[keep]
    keep = remove_outliers(X)
    X, V = X[keep], V[keep]
    if len(X) == 0:
        return X, X
    Xd = voxel_downsample(X, voxel)
    _, nearest = cKDTree(X).query(Xd)
    return Xd, estimate_normals(Xd, V[nearest])
