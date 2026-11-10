"""
M3a - Lens calibration (intrinsics K and distortion) from ChArUco views.

Best: a "lens clip" per phone, the board waved in front of it (many angles,
reaching the corners of the image). Then OpenCV's calibrateCamera estimates
focal length, principal point and distortion.

Fallback: only the board lying on the floor (one view). One view of a plane
cannot give everything, so we fix the principal point at the image centre and
ignore distortion, and estimate only the focal length.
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


def focal_from_views(spec: BoardSpec, images: list[np.ndarray], image_size: tuple[int, int],
                     f_init: float | None = None):
    """Focal length only (principal point = image centre, no distortion), from the floor board.

    Works because the board is seen at an angle: its perspective shape depends on the focal length.
    Returns K, dist (zeros), rms.
    """
    views = collect_views(spec, images, min_corners=6)
    if not views:
        raise RuntimeError("board not found in any view")
    w, h = image_size
    f0 = f_init or 1.0 * max(w, h)
    K0 = np.array([[f0, 0, (w - 1) / 2], [0, f0, (h - 1) / 2], [0, 0, 1.0]])
    flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_ASPECT_RATIO
             | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3)
    obj = [v[0].astype(np.float32) for v in views]
    img = [v[1].astype(np.float32) for v in views]
    rms, K, dist, _, _ = cv2.calibrateCamera(obj, img, image_size, K0, np.zeros(5), flags=flags)
    return K, np.zeros(5), float(rms)
