"""
M4 - Cleaning masks and checking them.

A missing piece in ONE mask removes that piece from the visual hull for good,
so masks are cleaned (holes filled, stray blobs removed) and smoothed over time.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage


def fill_holes(mask: np.ndarray) -> np.ndarray:
    return ndimage.binary_fill_holes(mask)


def keep_largest(mask: np.ndarray, n: int = 1, min_frac: float = 0.05) -> np.ndarray:
    """Keep the n largest connected blobs (and drop blobs < min_frac of the largest)."""
    num, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if num <= 1:
        return mask.astype(bool)
    areas = stats[1:, cv2.CC_STAT_AREA]
    order = np.argsort(-areas)[:n]
    keep = [i + 1 for i in order if areas[i] >= min_frac * areas.max()]
    return np.isin(lab, keep)


def clean(mask: np.ndarray, n_objects: int = 1) -> np.ndarray:
    return fill_holes(keep_largest(mask, n_objects))


def temporal_median(masks: list[np.ndarray]) -> list[np.ndarray]:
    """Majority vote over 3 consecutive frames: removes one-frame flicker."""
    if len(masks) < 3:
        return masks
    st = np.stack(masks).astype(np.uint8)
    out = st.copy()
    out[1:-1] = (st[:-2] + st[1:-1] + st[2:]) >= 2
    return [m.astype(bool) for m in out]


def mask_stats(masks: list[np.ndarray]) -> dict:
    """Area per frame and a flicker score (mean relative area change between frames)."""
    areas = np.array([m.sum() for m in masks], float)
    change = np.abs(np.diff(areas)) / np.maximum(areas[:-1], 1) if len(areas) > 1 else np.zeros(1)
    return dict(area_min=float(areas.min()), area_max=float(areas.max()),
                flicker=float(change.mean()), empty_frames=int((areas == 0).sum()))


def contact_sheet(frames: list[np.ndarray], masks: list[np.ndarray], every: int = 5, cols: int = 6,
                  width: int = 240) -> np.ndarray:
    """Small thumbnails with the mask outline drawn in green, for a quick visual check."""
    tiles = []
    for i in range(0, len(frames), every):
        img = frames[i].copy()
        cnts, _ = cv2.findContours(masks[i].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, cnts, -1, (0, 255, 0), max(2, img.shape[1] // 400))
        h = int(img.shape[0] * width / img.shape[1])
        tile = cv2.resize(img, (width, h))
        cv2.putText(tile, str(i), (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        tiles.append(tile)
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)]
    return np.vstack(rows)
