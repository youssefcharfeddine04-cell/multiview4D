"""
M7 - Differentiable silhouette rendering (pure PyTorch, runs on CPU or GPU).

The tracker moves the mesh until its silhouette in every camera matches the
mask. To use gradient descent, the silhouette must be a smooth function of the
vertex positions. We use "point splatting":

1. The mesh surface is covered with sample points, each defined by a triangle
   and fixed barycentric weights, so the points move with the mesh.
2. Every point is projected and spread onto its 4 nearest pixels (bilinear
   weights: smooth in the point's position) -> a density image D.
3. D is blurred a little and divided by the density expected inside the
   silhouette (two surface layers, front and back): x = D / D_inside.
   The silhouette is a smooth version of min(x, 1): S = x / (1 + x^4)^(1/4).
   Inside S ~ 1, outside S ~ 0, and exactly on the edge (half the density)
   S ~ 0.5, like the blurred mask it is compared with. This calibration matters:
   a silhouette that is even one pixel too fat biases the whole fit.

Silhouettes ignore occlusion (a pixel is covered if ANY part of the object is
there), so no z-buffer is needed. If PyTorch3D or nvdiffrast is installed, a
mesh rasterizer can replace this (see `make_renderer`), but the splat renderer is
fast, simple and dependency-free.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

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


def gaussian_kernel(sigma: float) -> torch.Tensor:
    r = max(1, int(np.ceil(2.5 * sigma)))
    x = torch.arange(-r, r + 1, dtype=torch.float32)
    k = torch.exp(-x ** 2 / (2 * sigma ** 2))
    return k / k.sum()


def splat_density(uv: torch.Tensor, H: int, W: int) -> torch.Tensor:
    """Bilinear splatting of points into an (H, W) density image."""
    x, y = uv[:, 0], uv[:, 1]
    x0, y0 = torch.floor(x), torch.floor(y)
    fx, fy = x - x0, y - y0
    D = torch.zeros(H * W, dtype=uv.dtype, device=uv.device)
    for dx, dy, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)),
                      (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        xi, yi = (x0 + dx).long(), (y0 + dy).long()
        ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
        D.index_add_(0, yi[ok] * W + xi[ok], w[ok])
    return D.view(H, W)


def blur(img: torch.Tensor, k1d: torch.Tensor) -> torch.Tensor:
    r = len(k1d) // 2
    x = img[None, None]
    x = F.conv2d(F.pad(x, (r, r, 0, 0)), k1d.view(1, 1, 1, -1))
    x = F.conv2d(F.pad(x, (0, 0, r, r)), k1d.view(1, 1, -1, 1))
    return x[0, 0]


def soft_silhouette(points: torch.Tensor, cam: TorchCamera, spacing_m: float,
                    sigma_px: float = 1.0, crop=None) -> torch.Tensor:
    """Soft silhouette in [0, 1] of a point-sampled surface.

    spacing_m: typical distance between neighbouring sample points (metres); gives the
               expected density inside the silhouette.
    crop     : (x0, y0, w, h) render only this window of the image (much faster: the
               object covers a small part of the frame).
    """
    uv, z = cam.project(points)
    x0, y0, w, h = crop if crop is not None else (0, 0, cam.width, cam.height)
    uv = uv - torch.tensor([x0, y0], dtype=uv.dtype, device=uv.device)
    D = blur(splat_density(uv, h, w), gaussian_kernel(sigma_px).to(points.device))
    spacing_px = float(spacing_m * cam.focal / z.detach().median())
    x = D * (spacing_px ** 2 / 2.0)              # 1 point per spacing^2 pixels, 2 layers -> x ~ 1 inside
    return x / (1 + x ** 4) ** 0.25
