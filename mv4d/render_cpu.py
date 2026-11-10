"""
A small z-buffer triangle rasterizer in NumPy (CPU only, not differentiable).

Used to render synthetic test scenes, to bake textures, to compute visibility
and to render results for evaluation. It is exact (no soft edges): a pixel
belongs to the nearest triangle whose area covers the pixel centre.

Pixel convention: pixel (u, v) has its centre at integer coordinates, which
matches K with cx = (W - 1) / 2.

How it works
------------
1. Project all vertices into the image (Camera.project).
2. For every triangle, list the pixel centres inside it and compute their
   barycentric coordinates and depth  ->  "candidates" (pixel, depth, face, bary).
   Small triangles are processed all at once (vectorised); large ones in a loop.
3. For every pixel keep the candidate with the smallest depth (the z-buffer).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .cameras import Camera


@dataclass
class Raster:
    face_id: np.ndarray   # (H, W) int, -1 where no triangle
    bary: np.ndarray      # (H, W, 3) perspective-correct barycentric coordinates
    depth: np.ndarray     # (H, W) z in camera frame, +inf where empty

    @property
    def mask(self) -> np.ndarray:
        return self.face_id >= 0


def rasterize(cam: Camera, verts: np.ndarray, faces: np.ndarray,
              near: float = 1e-3, small: int = 12) -> Raster:
    H, W = cam.height, cam.width
    uv, z = cam.project(np.asarray(verts, float))
    F = np.asarray(faces)
    tri_uv, tri_z = uv[F], z[F]                                     # (F, 3, 2), (F, 3)

    # drop triangles behind the camera or fully outside the image
    ok = (tri_z > near).all(1)
    lo = np.floor(tri_uv.min(1)).astype(int)
    hi = np.ceil(tri_uv.max(1)).astype(int)
    ok &= (hi[:, 0] >= 0) & (lo[:, 0] < W) & (hi[:, 1] >= 0) & (lo[:, 1] < H)
    lo = np.clip(lo, 0, [W - 1, H - 1])
    hi = np.clip(hi, 0, [W - 1, H - 1])
    size = (hi - lo).max(1) + 1
    idx_small = np.where(ok & (size <= small))[0]
    idx_large = np.where(ok & (size > small))[0]

    cands = []                                                       # (pix, depth, face, b0, b1, b2)
    if len(idx_small):
        cands.append(_small_triangles(tri_uv, tri_z, lo, idx_small, small, W, H))
    for f in idx_large:
        cands.append(_one_triangle(tri_uv[f], tri_z[f], lo[f], hi[f], f, W))

    face_id = -np.ones((H, W), np.int64)
    bary = np.zeros((H, W, 3))
    depth = np.full((H, W), np.inf)
    if not cands:
        return Raster(face_id, bary, depth)
    pix, d, fid, b = (np.concatenate(x) for x in zip(*cands))
    if len(pix) == 0:
        return Raster(face_id, bary, depth)
    # z-buffer: sort by pixel, then by depth, keep the first entry of each pixel
    order = np.lexsort((d, pix))
    pix, d, fid, b = pix[order], d[order], fid[order], b[order]
    first = np.r_[True, pix[1:] != pix[:-1]]
    pix, d, fid, b = pix[first], d[first], fid[first], b[first]
    face_id.flat[pix] = fid
    depth.flat[pix] = d
    bary.reshape(-1, 3)[pix] = b
    return Raster(face_id, bary, depth)


def _edge_bary(p, a, b, c):
    """Screen-space barycentric coordinates of points p (..., 2) in triangle (a, b, c)."""
    v0, v1 = b - a, c - a
    v2 = p - a
    den = v0[..., 0] * v1[..., 1] - v1[..., 0] * v0[..., 1]
    den = np.where(np.abs(den) < 1e-12, 1e-12, den)
    l1 = (v2[..., 0] * v1[..., 1] - v1[..., 0] * v2[..., 1]) / den
    l2 = (v0[..., 0] * v2[..., 1] - v2[..., 0] * v0[..., 1]) / den
    return np.stack([1 - l1 - l2, l1, l2], -1)


def _perspective(l, zs):
    """Screen-space barycentrics -> perspective-correct barycentrics and depth."""
    w = l / zs
    s = w.sum(-1, keepdims=True)
    return w / s, 1.0 / s[..., 0]


def _small_triangles(tri_uv, tri_z, lo, idx, S, W, H):
    """All small triangles at once, each on its own S x S pixel window."""
    gy, gx = np.mgrid[0:S, 0:S]
    off = np.stack([gx.ravel(), gy.ravel()], -1)                      # (S*S, 2)
    px = lo[idx][:, None, :] + off[None]                              # (n, S*S, 2)
    t = tri_uv[idx]
    l = _edge_bary(px.astype(float), t[:, None, 0], t[:, None, 1], t[:, None, 2])
    inside = (l >= -1e-9).all(-1) & (px[..., 0] < W) & (px[..., 1] < H)
    b, d = _perspective(l, tri_z[idx][:, None, :])
    n_i, k_i = np.nonzero(inside)
    pix = px[n_i, k_i, 1] * W + px[n_i, k_i, 0]
    return pix, d[n_i, k_i], idx[n_i], b[n_i, k_i]


def _one_triangle(t_uv, t_z, lo, hi, f, W):
    ys, xs = np.mgrid[lo[1]:hi[1] + 1, lo[0]:hi[0] + 1]
    p = np.stack([xs.ravel(), ys.ravel()], -1).astype(float)
    l = _edge_bary(p, t_uv[0], t_uv[1], t_uv[2])
    inside = (l >= -1e-9).all(-1)
    b, d = _perspective(l[inside], t_z[None])
    pix = ys.ravel()[inside] * W + xs.ravel()[inside]
    return pix, d, np.full(len(pix), f), b


# ---------------------------------------------------------------- shading
def shade_vertex_colors(r: Raster, faces: np.ndarray, colors: np.ndarray,
                        background=(0, 0, 0)) -> np.ndarray:
    """Interpolate per-vertex colours (V, 3) in [0, 255]. Returns uint8 RGB."""
    H, W = r.face_id.shape
    img = np.empty((H, W, 3))
    img[:] = background
    m = r.mask
    fv = faces[r.face_id[m]]                                          # (n, 3) vertex ids
    img[m] = np.einsum("nk,nkc->nc", r.bary[m], colors[fv].astype(float))
    return np.clip(img, 0, 255).astype(np.uint8)


def shade_uv_texture(r: Raster, face_uvs: np.ndarray, texture: np.ndarray,
                     background=(0, 0, 0)) -> np.ndarray:
    """Sample a texture image. face_uvs: (F, 3, 2) UV per triangle corner, v pointing down."""
    H, W = r.face_id.shape
    img = np.empty((H, W, 3))
    img[:] = background
    m = r.mask
    uv = np.einsum("nk,nkc->nc", r.bary[m], face_uvs[r.face_id[m]])
    th, tw = texture.shape[:2]
    x = np.clip(uv[:, 0] * (tw - 1), 0, tw - 1)
    y = np.clip(uv[:, 1] * (th - 1), 0, th - 1)
    img[m] = _bilinear(texture.astype(float), x, y)
    return np.clip(img, 0, 255).astype(np.uint8)


def _bilinear(img, x, y):
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0 + 1, img.shape[1] - 1), np.minimum(y0 + 1, img.shape[0] - 1)
    ax, ay = (x - x0)[:, None], (y - y0)[:, None]
    return ((1 - ax) * (1 - ay) * img[y0, x0] + ax * (1 - ay) * img[y0, x1]
            + (1 - ax) * ay * img[y1, x0] + ax * ay * img[y1, x1])


def render_mesh(cam: Camera, verts, faces, colors=None, background=(0, 0, 0)):
    """Convenience: RGB (uint8), mask (bool) and depth of a vertex-coloured mesh."""
    r = rasterize(cam, verts, faces)
    if colors is None:
        colors = np.full((len(verts), 3), 200.0)
    return shade_vertex_colors(r, faces, colors, background), r.mask, r.depth
