"""
M7 - Energy terms minimised for every frame, for ONE object among possibly several.

E(t) = w_sil E_sil + w_out E_out + w_photo E_photo + w_pts E_pts + w_trk E_trk + w_reg E_reg + w_temp E_temp

Occlusion handling comes from the label masks: in each camera we know which
pixels show THIS object (its mask), which show ANOTHER object (an occluder that
may hide part of this one), and which show the background.

E_sil  : COVERAGE - every pixel of this object's outline should have a projected
         surface point near it (mean distance, pixels). Only outline pixels that
         touch the BACKGROUND are used: where the outline touches another object,
         this object may simply continue behind it.
E_out  : INSIDE - projected surface points should fall on this object's mask OR on
         an occluder (it may be hidden there): mean distance to that region, 0 inside.
E_photo: PHOTOMETRIC - each surface point keeps its rest-frame colour; in cameras
         where the point faces the camera AND its pixel shows this object (so it is
         not hidden), the image colour must match. Sees motion inside the outline.
E_pts  : distance (mm) from this object's measured depth points to its surface.
E_trk  : reprojection error (pixels) of CoTracker3 tracks attached to vertices.
E_reg  : motion-model regulariser (ARAP for the deformation graph, pose prior for SMPL-X).
E_temp : acceleration of the parameters (smooth motion over time).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from .render import TorchCamera


@dataclass
class Weights:
    sil: float = 1.0      # coverage of the visible outline (pixels)
    out: float = 1.0      # projected points on the object or behind an occluder (pixels)
    photo: float = 1.0    # colour consistency with the rest frame
    pts: float = 0.2      # measured depth points on the surface (mm)
    trk: float = 0.5      # CoTracker3 tracks (pixels)
    reg: float = 10.0     # ARAP (dimensionless)
    temp: float = 0.05    # smooth motion (scaled internally x1000; strong values fight the image terms)


class FrameTargets:
    """What the cameras show of object `obj` in one frame, at one resolution level."""

    def __init__(self, labels: list[np.ndarray], obj: int, tcams: list[TorchCamera], device="cpu",
                 images: list[np.ndarray] | None = None):
        self.dist, self.outline, self.images, self.labels = [], [], [], []
        for i, (lab, c) in enumerate(zip(labels, tcams)):
            small = cv2.resize(lab, (c.width, c.height), interpolation=cv2.INTER_NEAREST)
            self.labels.append(torch.tensor(small.astype(np.int64), device=device))
            mine = small == obj
            occluder = (small > 0) & ~mine
            if images is not None:
                im = cv2.resize(images[i], (c.width, c.height), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
                im = cv2.GaussianBlur(im, (0, 0), 1.0)                 # smoother colour -> wider gradient basin
                self.images.append(torch.tensor(im, device=device).permute(2, 0, 1).contiguous())
            # E_out: distance (pixels) to "this object or something that may hide it"
            d = ndimage.distance_transform_edt(~(mine | occluder)).astype(np.float32)
            self.dist.append(torch.tensor(d, device=device))
            # E_sil: outline pixels of this object that touch the background (true silhouette edges)
            edge = mine & ~ndimage.binary_erosion(mine)
            touches_bg = ndimage.binary_dilation(small == 0, iterations=1)
            yx = np.argwhere(edge & touches_bg)[:, ::-1].astype(np.float32)
            self.outline.append(torch.tensor(yx, device=device))


def _grid(uv: torch.Tensor, c: TorchCamera) -> torch.Tensor:
    """Pixels -> grid_sample coordinates in [-1, 1]."""
    return torch.stack([uv[:, 0] / (c.width - 1) * 2 - 1, uv[:, 1] / (c.height - 1) * 2 - 1], -1)


def e_sil(points, tcams, targets: FrameTargets, max_points: int = 6000):
    """Coverage: mean distance (pixels) from each visible outline pixel to the nearest projected point."""
    pts = points[:max_points]                      # sample points are random: the first n are a random subset
    total, cnt = 0.0, 0
    for c, outline in zip(tcams, targets.outline):
        if len(outline) == 0:
            continue
        uv, _ = c.project(pts)
        total = total + torch.cdist(outline, uv).min(1).values.mean()
        cnt += 1
    return total / max(cnt, 1)


def e_out(points, tcams, targets: FrameTargets):
    """Inside: mean distance (pixels, via the distance transform) to this object's mask or an occluder."""
    total = 0.0
    for c, d in zip(tcams, targets.dist):
        uv, _ = c.project(points)
        val = F.grid_sample(d[None, None], _grid(uv, c)[None, None], align_corners=True, padding_mode="border")
        total = total + val.mean()
    return total / len(tcams)


def sample_image(img: torch.Tensor, uv: torch.Tensor, cam: TorchCamera) -> torch.Tensor:
    """Bilinear colours (n, 3) of a (3, H, W) image at pixels uv (n, 2); differentiable in uv."""
    return F.grid_sample(img[None], _grid(uv, cam)[None, None], align_corners=True, padding_mode="border")[0, :, 0].T


def label_at(labels: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
    """Label of the pixel each point projects to (nearest pixel; -1 outside the image)."""
    H, W = labels.shape
    u, v = uv[:, 0].round().long(), uv[:, 1].round().long()
    ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    out = torch.full((len(uv),), -1, dtype=torch.long, device=uv.device)
    out[ok] = labels[v[ok], u[ok]]
    return out


def e_photo(points, normals, ref_colors, ref_valid, tcams, targets: FrameTargets, obj: int, min_cos: float = 0.3):
    """Colour now vs rest-frame colour, for points that face the camera and are not hidden."""
    if not targets.images:
        return torch.zeros((), device=points.device)
    total, cnt = 0.0, 0
    for c, img, lab in zip(tcams, targets.images, targets.labels):
        centre = -(c.R.T @ c.t)
        view = centre - points
        view = view / view.norm(dim=-1, keepdim=True)
        facing = ((normals * view).sum(-1) > min_cos) & ref_valid
        uv_all, _ = c.project(points.detach())
        visible = facing & (label_at(lab, uv_all) == obj)      # its pixel shows THIS object: not occluded
        if visible.sum() < 10:
            continue
        uv, _ = c.project(points[visible])
        col = sample_image(img, uv, c)
        # Huber / delta ~ |error| / delta for big errors: a colour error of 0.05 costs about 1,
        # the same order as one pixel of silhouette error
        total = total + F.huber_loss(col, ref_colors[visible], delta=0.05) / 0.05
        cnt += 1
    return total / max(cnt, 1)


def e_pts(measured: torch.Tensor | None, surface: torch.Tensor, max_pts: int = 1500, max_surface: int = 6000):
    """One-sided Chamfer: every measured point should lie on the surface (robust Huber, mm).
    Random subsets of both sides keep it cheap (a new subset every iteration)."""
    if measured is None or len(measured) == 0:
        return torch.zeros((), device=surface.device)
    if len(measured) > max_pts:
        measured = measured[torch.randperm(len(measured), device=measured.device)[:max_pts]]
    if len(surface) > max_surface:
        surface = surface[torch.randperm(len(surface), device=surface.device)[:max_surface]]
    d = torch.cdist(measured, surface).min(1).values * 1000.0         # millimetres
    return F.huber_loss(d, torch.zeros_like(d), delta=10.0)


def e_trk(verts, tracks, tcams):
    """tracks: 'vid' (n,) vertex ids, 'uv' (n_cams, n, 2) and 'vis' (n_cams, n) for this frame."""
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
