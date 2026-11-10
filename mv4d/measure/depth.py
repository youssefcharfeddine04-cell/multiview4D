"""
M5b - Depth maps: prediction (Depth Anything 3, GPU) and alignment to metres.

A depth network predicts a depth for every pixel from the image alone. Its
scale is unknown (or roughly known), so we fit it to depths we DO know:

* the floor: for a pixel that sees the floor, the depth is where the pixel's ray
  meets the plane y = 0 (exact, from calibration);
* the visual hull's front surface: an upper bound of the object (slightly too
  close to the camera), used with a low weight.

    depth_metric = scale * depth_pred (+ shift)

The fit is robust (iteratively reweighted least squares), so wrong predictions
on some pixels do not ruin it.
"""
from __future__ import annotations

import numpy as np

from ..cameras import Camera


def floor_depth(cam: Camera, max_depth: float = 20.0) -> np.ndarray:
    """Depth (camera z) of the floor plane y = 0 at every pixel; nan above the horizon."""
    H, W = cam.height, cam.width
    v, u = np.mgrid[0:H, 0:W]
    uv = np.stack([u.ravel(), v.ravel()], -1).astype(float)
    d = cam.pixel_rays(uv)                         # world directions
    C = cam.center
    s = -C[1] / np.where(np.abs(d[:, 1]) < 1e-9, 1e-9, d[:, 1])   # distance along the ray to y = 0
    X = C + s[:, None] * d
    z = cam.world_to_cam(X)[:, 2]
    z[(s <= 0) | (z > max_depth)] = np.nan
    return z.reshape(H, W)


def align_depth(pred: np.ndarray, ref: np.ndarray, weight: np.ndarray, shift: bool = False,
                iters: int = 10) -> tuple[float, float]:
    """Robust fit of ref ~ scale * pred + shift over pixels with weight > 0. Returns (scale, shift)."""
    m = (weight > 0) & np.isfinite(ref) & np.isfinite(pred) & (pred > 0)
    p, r, w = pred[m].astype(float), ref[m].astype(float), weight[m].astype(float)
    if len(p) < 10:
        raise RuntimeError("not enough reference pixels to align the depth map")
    a, b = float(np.median(r / p)), 0.0
    for _ in range(iters):
        res = r - (a * p + b)
        sigma = 1.4826 * np.median(np.abs(res)) + 1e-6
        ww = w / (1 + (res / (2 * sigma)) ** 2)        # Cauchy weights: big residuals count less
        if shift:
            A = np.stack([p, np.ones_like(p)], 1) * np.sqrt(ww)[:, None]
            a, b = np.linalg.lstsq(A, r * np.sqrt(ww), rcond=None)[0]
        else:
            a = float((ww * p * r).sum() / (ww * p * p).sum())
    return float(a), float(b)


def predict_depth_da3(images: list[np.ndarray], cams: list[Camera] | None = None,
                      model: str = "depth-anything/DA3-BASE", device: str = "cuda") -> list[np.ndarray]:
    """Depth Anything 3 (GPU). NOT tested in the CPU build environment.

    Multi-view mode with known poses gives depth maps that agree across cameras.
    Check https://github.com/ByteDance-Seed/Depth-Anything-3 for the current API;
    the flow below follows its README (load model, call inference on a list of images,
    optionally passing extrinsics/intrinsics). Licences: SMALL/BASE/METRIC/MONO are
    Apache 2.0; LARGE/GIANT are CC BY-NC 4.0.
    """
    try:
        import torch
        from depth_anything_3.api import DepthAnything3
    except ImportError as e:
        raise ImportError("Depth Anything 3 not installed: pip install depth-anything-3 (GPU machine)") from e
    net = DepthAnything3.from_pretrained(model).to(torch.device(device))
    kwargs = {}
    if cams is not None:
        ext = np.stack([np.hstack([c.R, c.t[:, None]]) for c in cams]).astype(np.float32)
        kwargs = dict(extrinsics=ext, intrinsics=np.stack([c.K for c in cams]).astype(np.float32))
    pred = net.inference(images, **kwargs)
    return [np.asarray(d, np.float32) for d in pred.depth]
