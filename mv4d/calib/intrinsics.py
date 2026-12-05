"""
M3a - Lens calibration (intrinsics K and distortion) from ChArUco views.

A "lens clip" per phone: the board waved in front of it (many angles, reaching
the corners of the image). OpenCV's calibrateCamera (Zhang's method) then
estimates focal length, principal point and distortion.
"""
from __future__ import annotations

import cv2
import numpy as np

from .board import BoardSpec, detect


def _sharpness(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def collect_views(spec: BoardSpec, images: list[np.ndarray], max_views: int = 30, min_corners: int = 8):
    """Detect the board in every image, keep up to `max_views` sharp, well-spread views."""
    views = []
    for img in images:
        det = detect(spec, img, min_corners)
        if det is None:
            continue
        gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        views.append((det[0], det[1], _sharpness(gray)))
    views.sort(key=lambda v: -v[2])                  # sharpest first
    return [(o, i) for o, i, _ in views[:max_views]]


def calibrate_full(spec: BoardSpec, images: list[np.ndarray], image_size: tuple[int, int]):
    """Full lens calibration from many board views. Returns K, dist, rms (pixels), n_views."""
    views = collect_views(spec, images)
    if len(views) < 5:
        raise RuntimeError(f"only {len(views)} usable board views; need at least 5")
    obj = [v[0].astype(np.float32) for v in views]
    img = [v[1].astype(np.float32) for v in views]
    rms, K, dist, _, _ = cv2.calibrateCamera(obj, img, image_size, None, None)
    return K, dist.ravel()[:5], float(rms), len(views)
