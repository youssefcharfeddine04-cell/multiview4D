"""
M7 - Energy terms minimised for every frame.

E(t) = w_sil * E_sil + w_out * E_out + w_pts * E_pts + w_trk * E_trk + w_reg * E_reg + w_temp * E_temp

The two silhouette terms form a 2D Chamfer distance between the mask and the
projected surface, in every camera:

E_sil : COVERAGE - every pixel on the mask's outline should have a projected
        surface point close to it (mean distance in pixels). Pulls the mesh out
        to fill the mask.
E_out : INSIDE - every projected surface point should fall inside the mask
        (mean distance in pixels to the mask, 0 inside). Pulls the mesh in.

Both are exact in pixels, unbiased, and keep giving a useful direction even when
mesh and mask do not overlap at all. (An optional "splat" term compares a soft
rendered silhouette with the mask; it is off by default because a soft
silhouette is never exactly calibrated at the edges.)

E_photo: PHOTOMETRIC - each surface sample point keeps the colour it had at the
        rest frame; in every camera that sees it head-on, the image colour at its
        projection should match. This is what tracks motion INSIDE the outline
        (spinning, sliding), which silhouettes cannot see.
E_pts : distance (mm) from measured 3D points (depth fusion, M5) to the mesh surface
E_pts : distance from measured 3D points (depth fusion, M5) to the mesh surface
E_trk : reprojection error of 3D tracks attached to the mesh (CoTracker3, optional)
E_reg : motion-model regulariser (ARAP for the deformation graph)
E_temp: acceleration of the parameters (smooth motion over time)
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from .render import TorchCamera, blur, gaussian_kernel, soft_silhouette


@dataclass
class Weights:
    sil: float = 1.0      # coverage of the mask outline (pixels)
    out: float = 1.0      # projected points inside the mask (pixels)
    splat: float = 0.0    # optional soft-silhouette term
    photo: float = 1.0    # colour consistency with the rest frame
    pts: float = 0.2      # measured depth points on the surface (mm)
    trk: float = 0.5      # 2D tracks (pixels)
    reg: float = 10.0     # ARAP (dimensionless)
    temp: float = 0.05    # smooth motion (scaled internally x1000; strong values fight the image terms)


class FrameTargets:
    """Masks of one frame at one resolution level, as tensors (+ distance maps)."""

    def __init__(self, masks: list[np.ndarray], tcams: list[TorchCamera], device="cpu", sigma_px: float = 1.0,
                 images: list[np.ndarray] | None = None):
        self.masks, self.dist, self.crops, self.outline, self.images = [], [], [], [], []
        k = gaussian_kernel(sigma_px).to(device)
        for i, (m, c) in enumerate(zip(masks, tcams)):
            if images is not None:
                small = cv2.resize(images[i], (c.width, c.height), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
                small = cv2.GaussianBlur(small, (0, 0), 1.0)          # smoother colour -> wider gradient basin
                self.images.append(torch.tensor(small, device=device).permute(2, 0, 1).contiguous())
            small = cv2.resize(m.astype(np.float32), (c.width, c.height), interpolation=cv2.INTER_AREA)
            # window around the mask (+50 % margin): the silhouette loss is computed only there
            ys, xs = np.nonzero(small > 0.5)
            if len(xs):
                pad_x = int(0.5 * (xs.max() - xs.min()) + 8)
                pad_y = int(0.5 * (ys.max() - ys.min()) + 8)
                x0, x1 = max(0, xs.min() - pad_x), min(c.width, xs.max() + pad_x + 1)
                y0, y1 = max(0, ys.min() - pad_y), min(c.height, ys.max() + pad_y + 1)
            else:
                x0, y0, x1, y1 = 0, 0, c.width, c.height
            self.crops.append((int(x0), int(y0), int(x1 - x0), int(y1 - y0)))
            self.masks.append(blur(torch.tensor(small[y0:y1, x0:x1].copy(), device=device), k))
            # distance (pixels) to the nearest mask pixel; 0 inside the mask
            d = ndimage.distance_transform_edt(small < 0.5).astype(np.float32)
            self.dist.append(torch.tensor(d, device=device))
            # outline pixels of the mask (mask minus its erosion)
            mb = small > 0.5
            edge = mb & ~ndimage.binary_erosion(mb)
            yx = np.argwhere(edge)[:, ::-1].astype(np.float32)
            self.outline.append(torch.tensor(yx, device=device))


def e_sil(points, tcams, targets: FrameTargets, max_points: int = 6000):
    """Coverage: mean distance (pixels) from each mask-outline pixel to the nearest projected point."""
    pts = points[:max_points]                      # sample points are random: the first n are a random subset
    total = 0.0
    for c, outline in zip(tcams, targets.outline):
        if len(outline) == 0:
            continue
        uv, _ = c.project(pts)
        d = torch.cdist(outline, uv).min(1).values
        total = total + d.mean()
    return total / len(tcams)


def e_splat(points, tcams, targets: FrameTargets, spacing_m: float):
    """Optional: squared difference between a soft rendered silhouette and the blurred mask."""
    total = 0.0
    for c, m, crop in zip(tcams, targets.masks, targets.crops):
        S = soft_silhouette(points, c, spacing_m, crop=crop)
        total = total + ((S - m) ** 2).sum() / (m.sum() + 1.0)
    return total / len(tcams)


def e_out(points, tcams, targets: FrameTargets):
    total = 0.0
    for c, d in zip(tcams, targets.dist):
        uv, _ = c.project(points)
        # grid_sample wants coordinates in [-1, 1]
        g = torch.stack([uv[:, 0] / (c.width - 1) * 2 - 1, uv[:, 1] / (c.height - 1) * 2 - 1], -1)
        val = F.grid_sample(d[None, None], g[None, None], align_corners=True, padding_mode="border")
        total = total + val.mean()
    return total / len(tcams)


def sample_image(img: torch.Tensor, uv: torch.Tensor, cam: TorchCamera) -> torch.Tensor:
    """Bilinear colours (n, 3) of a (3, H, W) image at pixels uv (n, 2); differentiable in uv."""
    g = torch.stack([uv[:, 0] / (cam.width - 1) * 2 - 1, uv[:, 1] / (cam.height - 1) * 2 - 1], -1)
    return F.grid_sample(img[None], g[None, None], align_corners=True, padding_mode="border")[0, :, 0].T


def e_photo(points, normals, ref_colors, ref_valid, tcams, targets: FrameTargets, min_cos: float = 0.3):
    """Colour of each point now vs its rest-frame colour, over cameras that see it head-on."""
    if not targets.images:
        return torch.zeros((), device=points.device)
    total, cnt = 0.0, 0
    for c, img in zip(tcams, targets.images):
        centre = -(c.R.T @ c.t)
        view = centre - points
        view = view / view.norm(dim=-1, keepdim=True)
        facing = ((normals * view).sum(-1) > min_cos) & ref_valid
        if facing.sum() < 10:
            continue
        uv, _ = c.project(points[facing])
        col = sample_image(img, uv, c)
        # Huber / delta ~ |error| / delta for big errors: a colour error of 0.05 costs about 1,
        # the same order as one pixel of silhouette error
        total = total + F.huber_loss(col, ref_colors[facing], delta=0.05) / 0.05
        cnt += 1
    return total / max(cnt, 1)


def e_pts(measured: torch.Tensor | None, surface: torch.Tensor, max_pts: int = 3000):
    """One-sided Chamfer: every measured point should lie on the surface (robust Huber)."""
    if measured is None or len(measured) == 0:
        return torch.zeros((), device=surface.device)
    if len(measured) > max_pts:
        measured = measured[torch.randperm(len(measured), device=measured.device)[:max_pts]]
    d = torch.cdist(measured, surface).min(1).values * 1000.0         # millimetres
    return F.huber_loss(d, torch.zeros_like(d), delta=10.0)


def e_trk(verts, tracks, tcams):
    """tracks: dict with 'vid' (n,) vertex ids, 'bary' unused here, 'uv' (n_cams, n, 2) and 'vis' (n_cams, n)."""
    if tracks is None:
        return torch.zeros((), device=verts.device)
    X = verts[tracks["vid"]]
    total, cnt = 0.0, 0
    for k, c in enumerate(tcams):
        vis = tracks["vis"][k]
        if vis.any():
            uv, _ = c.project(X[vis])
            total = total + F.huber_loss(uv, tracks["uv"][k][vis], delta=2.0)
            cnt += 1
    return total / max(cnt, 1)


def e_temp(p: dict, prev1: dict | None, prev2: dict | None, nxt: dict | None = None):
    """Penalise acceleration only (never velocity: the object is allowed to move).

    forward pass : p - 2*prev1 + prev2           (needs two previous frames)
    global pass  : nxt - 2*p + prev1             (centred, needs both neighbours)
    """
    total = sum((v * 0).sum() for v in p.values())
    for k, v in p.items():
        if prev1 is not None and prev2 is not None:
            total = total + ((v - 2 * prev1[k] + prev2[k]) ** 2).mean()
        if prev1 is not None and nxt is not None:
            total = total + ((nxt[k] - 2 * v + prev1[k]) ** 2).mean()
    return total
