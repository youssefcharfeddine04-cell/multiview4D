"""
M4 (CPU fallback) - Object masks by comparing each frame with the empty scene.

A pixel belongs to the object when its colour differs from the empty-scene
image. Shadows make the floor darker but keep its colour (chroma), so we test
chroma and brightness separately: a pixel that is only darker is a shadow,
not the object.
"""
from __future__ import annotations

import cv2
import numpy as np


def background_image(images: list[np.ndarray]) -> np.ndarray:
    """Median of several empty-scene frames (removes noise and passing changes)."""
    return np.median(np.stack(images).astype(np.float32), axis=0)


def foreground_mask(frame: np.ndarray, bg: np.ndarray, chroma_thr: float = 0.05,
                    dark_ratio: float = 0.45, bright_ratio: float = 1.35, min_level: float = 25.0,
                    open_px: int = 2, close_px: int = 4) -> np.ndarray:
    """Boolean mask of pixels that differ from the background.

    chroma_thr  : difference in normalised colour (r, g, b) / (r + g + b) to count as object
    dark_ratio  : a pixel darker than this fraction of the background is object, not shadow
    bright_ratio: a pixel brighter than this multiple of the background is object
    min_level   : below this brightness the chroma is unreliable (black areas)
    """
    f = cv2.GaussianBlur(frame.astype(np.float32), (3, 3), 0)
    b = cv2.GaussianBlur(bg.astype(np.float32), (3, 3), 0)
    sf, sb = f.sum(-1) + 1e-3, b.sum(-1) + 1e-3
    chroma = np.abs(f / sf[..., None] - b / sb[..., None]).sum(-1)
    ratio = sf / sb
    bright_enough = (sf / 3 > min_level) & (sb / 3 > min_level)
    fg = (bright_enough & (chroma > chroma_thr)) | (ratio < dark_ratio) | (ratio > bright_ratio)
    # absolute difference catches objects with the same colour but different texture
    fg |= np.abs(f - b).max(-1) > 60
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * open_px + 1, 2 * open_px + 1))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * close_px + 1, 2 * close_px + 1))
    m = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, k_open)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k_close)
    # the 3x3 blur and anti-aliased edges widen the mask by about one pixel: remove that bias
    m = cv2.erode(m, np.ones((3, 3), np.uint8))
    return m > 0
