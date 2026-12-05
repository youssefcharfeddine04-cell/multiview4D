"""
M7 - Cameras and surface sampling for the tracker (pure PyTorch, CPU or GPU).

The tracker does not render images. It compares the projected SURFACE with the
masks and images (track/energy.py). The surface is represented by sample
points: each one sits on a triangle at fixed barycentric coordinates, so the
points move with the mesh and their projections are differentiable functions
of the vertex positions.
"""
from __future__ import annotations

import numpy as np
import torch

from ..cameras import Camera


class TorchCamera:
    """Camera as tensors, already scaled to a given image size."""

    def __init__(self, cam: Camera, scale: float, device="cpu"):
        c = cam.scaled(scale)
        self.width, self.height = c.width, c.height
        self.K = torch.tensor(c.K, dtype=torch.float32, device=device)
        self.R = torch.tensor(c.R, dtype=torch.float32, device=device)
        self.t = torch.tensor(c.t, dtype=torch.float32, device=device)
        self.focal = float(c.K[0, 0])

    def project(self, X: torch.Tensor):
        """(N, 3) world -> pixels (N, 2) and depth (N,)."""
        Xc = X @ self.R.T + self.t
        z = Xc[:, 2].clamp(min=1e-4)
        uv = (Xc @ self.K.T)[:, :2] / z[:, None]
        return uv, z


def sample_surface(verts: np.ndarray, faces: np.ndarray, n: int, seed: int = 0):
    """Area-weighted random points on the mesh: (face index, barycentric weights)."""
    rng = np.random.default_rng(seed)
    a, b, c = (verts[faces[:, i]] for i in range(3))
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    fid = rng.choice(len(faces), n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    bary = np.stack([1 - s, s * (1 - r2), s * r2], 1)
    return fid, bary


def surface_points(verts: torch.Tensor, faces: torch.Tensor, fid: torch.Tensor, bary: torch.Tensor):
    """Positions of the sample points for the current vertex positions (differentiable)."""
    tri = verts[faces[fid]]                                    # (n, 3, 3)
    return (tri * bary[:, :, None]).sum(1)
