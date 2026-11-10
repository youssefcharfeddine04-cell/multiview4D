"""
M9a - Final clean-up of the tracked sequence.

* Savitzky-Golay filter over time on every vertex: removes the last frame-to-frame
  jitter while keeping real motion (it fits a small polynomial in a sliding window).
* Floor: nothing may go below the floor plane (y = 0 with the board calibration).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter


def temporal_smooth(verts: np.ndarray, window: int = 5, order: int = 2) -> np.ndarray:
    T = len(verts)
    if T < window:
        return verts.copy()
    w = window if window % 2 else window + 1
    return savgol_filter(verts, w, order, axis=0).astype(verts.dtype)


def floor_clamp(verts: np.ndarray, floor_y: float = 0.0) -> np.ndarray:
    v = verts.copy()
    v[..., 1] = np.maximum(v[..., 1], floor_y)
    return v


def acceleration(verts: np.ndarray) -> float:
    """Mean vertex acceleration (m / frame^2): a jitter measure (lower = smoother)."""
    if len(verts) < 3:
        return 0.0
    a = verts[2:] - 2 * verts[1:-1] + verts[:-2]
    return float(np.linalg.norm(a, axis=-1).mean())
