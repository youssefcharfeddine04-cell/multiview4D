"""
Small geometry helpers shared by several stages: best-fit rigid transforms (Kabsch),
ICP, triangulation and rotation conversions.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def kabsch(src: np.ndarray, dst: np.ndarray, w: np.ndarray | None = None, scale: bool = False):
    """Best R, t (and s) with dst ~ s * R @ src + t for paired points."""
    w = np.ones(len(src)) if w is None else w
    w = w / w.sum()
    cs, cd = (w[:, None] * src).sum(0), (w[:, None] * dst).sum(0)
    A, B = src - cs, dst - cd
    H = (w[:, None] * A).T @ B
    U, S, Vt = np.linalg.svd(H)
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    s = float((S * np.diag(D)).sum() / (w * (A ** 2).sum(1)).sum()) if scale else 1.0
    return R, cd - s * R @ cs, s


def icp(src: np.ndarray, dst: np.ndarray, iters: int = 30, trim: float = 0.9, scale: bool = False):
    """Align point set src to dst (no correspondences needed). Returns R, t, s."""
    tree = cKDTree(dst)
    R, t, s = np.eye(3), np.zeros(3), 1.0
    for _ in range(iters):
        cur = s * src @ R.T + t
        d, j = tree.query(cur)
        keep = d <= np.quantile(d, trim)                 # ignore the worst matches
        R, t, s = kabsch(src[keep], dst[j[keep]], scale=scale)
    return R, t, s


def triangulate(Ps: list[np.ndarray], uvs: list[np.ndarray]) -> np.ndarray:
    """Linear (DLT) triangulation of one point seen in several cameras (3x4 matrices)."""
    A = []
    for P, (u, v) in zip(Ps, uvs):
        A.append(u * P[2] - P[0])
        A.append(v * P[2] - P[1])
    _, _, Vt = np.linalg.svd(np.asarray(A))
    X = Vt[-1]
    return X[:3] / X[3]


def matrix_to_axis_angle(R: np.ndarray) -> np.ndarray:
    return Rotation.from_matrix(R).as_rotvec()


def axis_angle_to_matrix(r: np.ndarray) -> np.ndarray:
    return Rotation.from_rotvec(r).as_matrix()
