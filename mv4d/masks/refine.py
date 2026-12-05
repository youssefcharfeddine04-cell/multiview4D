"""
M4 - Cleaning instance masks and checking them.

With several objects, an object can be split in two by another one passing in
front of it (an arm in front of a body leaves two pieces of body). So we do NOT
keep only the largest blob per object: we only remove specks that are tiny
compared with the object, and we only fill holes that are not covered by
another object.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage


def remove_specks(mask: np.ndarray, min_frac: float = 0.02) -> np.ndarray:
    """Drop connected blobs smaller than min_frac of the object's largest blob."""
    num, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if num <= 2:
        return mask.astype(bool)
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = np.where(areas >= min_frac * areas.max())[0] + 1
    return np.isin(lab, keep)


def clean_labels(labels: np.ndarray) -> np.ndarray:
    """Clean every object of a label image: remove specks, fill holes not covered by others."""
    out = np.zeros_like(labels)
    for k in np.unique(labels[(labels > 0) & (labels < 255)]):
        m = remove_specks(labels == k)
        filled = ndimage.binary_fill_holes(m)
        m |= filled & (labels == 0)              # fill only background holes, never another object
        out[m & ((out == 0) | (labels == k))] = k
    out[(labels == 255) & (out == 0)] = 255
    return out


def label_stats(seq: list[np.ndarray], ids: list[int]) -> dict:
    """Per object: area range, flicker (mean relative area change), frames where it is not visible."""
    res = {}
    for k in ids:
        areas = np.array([(l == k).sum() for l in seq], float)
        change = np.abs(np.diff(areas)) / np.maximum(areas[:-1], 1) if len(areas) > 1 else np.zeros(1)
        res[f"obj_{k:02d}"] = dict(area_min=float(areas.min()), area_max=float(areas.max()),
                                   flicker=float(change.mean()), absent_frames=int((areas == 0).sum()))
    return res


PALETTE = np.array([[0, 0, 0], [0, 255, 0], [255, 80, 0], [0, 160, 255], [255, 0, 200], [255, 230, 0],
                    [0, 255, 220], [160, 90, 255], [255, 255, 255]], np.uint8)


def contact_sheet(frames: list[np.ndarray], labels: list[np.ndarray], every: int = 5, cols: int = 6,
                  width: int = 240) -> np.ndarray:
    """Thumbnails with each object's outline in its own colour, for a quick visual check."""
    tiles = []
    for i in range(0, len(frames), every):
        img = frames[i].copy()
        lab = labels[i]
        for k in np.unique(lab[lab > 0]):
            cnts, _ = cv2.findContours((lab == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            colour = PALETTE[min(int(k), len(PALETTE) - 1)] if k != 255 else PALETTE[-1]
            cv2.drawContours(img, cnts, -1, tuple(int(c) for c in colour), max(2, img.shape[1] // 400))
        h = int(img.shape[0] * width / img.shape[1])
        tile = cv2.resize(img, (width, h))
        cv2.putText(tile, str(i), (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        tiles.append(tile)
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)]
    return np.vstack(rows)
