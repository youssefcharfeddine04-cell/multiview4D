"""
M8a - Texture: one image (UV atlas) that is wrapped around the tracked mesh.

1. Unwrap the template once with xatlas: every triangle gets a place in a
   2D image (its UV coordinates). Vertices on seams are duplicated.
2. For every texel (texture pixel) we know its triangle and barycentric
   position, so at every frame we know its 3D position on the tracked mesh.
3. Project it into each camera; if the camera sees it (depth test against the
   rendered mesh, AND the pixel shows this object, not another one in front),
   take the colour there. Weight each
   observation by how frontally the camera sees the surface.
4. Average over cameras and frames; correct each camera's brightness (gain)
   so the 4 phones blend without visible seams; fill unseen texels.

Also bakes per-vertex colours (simpler outputs: PLY, viewer fallback).
"""
from __future__ import annotations

import cv2
import numpy as np

from ..cameras import Camera
from ..io import Capture
from ..render_cpu import _bilinear, rasterize


def unwrap(verts: np.ndarray, faces: np.ndarray):
    """xatlas UV unwrap. Returns vmapping (new vertex -> original vertex), uv_faces, uvs (in [0, 1])."""
    import xatlas
    vmapping, indices, uvs = xatlas.parametrize(verts.astype(np.float32), faces.astype(np.uint32))
    return vmapping.astype(np.int64), indices.astype(np.int64), uvs.astype(np.float64)


def texel_lookup(uv_faces: np.ndarray, uvs: np.ndarray, size: int):
    """Which triangle and barycentric position each texel of a size x size atlas belongs to."""
    cam = Camera("uv", size, size, np.eye(3), np.eye(3), np.zeros(3))
    pts = np.c_[uvs[:, 0] * (size - 1), (1 - uvs[:, 1]) * (size - 1), np.ones(len(uvs))]
    r = rasterize(cam, pts, uv_faces)
    return r.face_id, r.bary


def _normals(verts, faces):
    n = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def gather_colours(cams, frames_rgb, masks, verts, faces, X, N, depth_tol=0.01):
    """Colour samples of 3D points X (normals N) in every camera: list of (rgb (n,3), weight (n,))."""
    out = []
    for c, img, m in zip(cams, frames_rgb, masks):
        r = rasterize(c, verts, faces)
        uv, z = c.project(X)
        u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
        ok = (z > 0) & (u >= 0) & (u < c.width) & (v >= 0) & (v < c.height)
        vis = np.zeros(len(X), bool)
        vis[ok] = (np.abs(r.depth[v[ok], u[ok]] - z[ok]) < depth_tol) & m[v[ok], u[ok]]
        view = c.center - X
        view /= np.maximum(np.linalg.norm(view, axis=1, keepdims=True), 1e-12)
        w = np.clip((N * view).sum(1), 0, 1) ** 2 * vis
        rgb = np.zeros((len(X), 3))
        rgb[vis] = _bilinear(img.astype(float), np.clip(uv[vis, 0], 0, c.width - 1), np.clip(uv[vis, 1], 0, c.height - 1))
        out.append((rgb, w))
    return out


def blend(samples: list[tuple[np.ndarray, np.ndarray]], gain_correction: bool = True):
    """Weighted average across cameras, with per-camera colour gains fitted on shared points."""
    rgb = np.stack([s[0] for s in samples])           # (n_cams, n, 3)
    w = np.stack([s[1] for s in samples])             # (n_cams, n)
    gains = np.ones((len(samples), 3))
    if gain_correction:
        for _ in range(2):
            mean = (w[..., None] * rgb * gains[:, None]).sum(0) / np.maximum(w.sum(0)[:, None], 1e-9)
            for k in range(len(samples)):
                sel = (w[k] > 0.1) & (w.sum(0) - w[k] > 0.1)      # seen by this AND another camera
                if sel.sum() > 50:
                    gains[k] = np.median(mean[sel] / np.maximum(rgb[k, sel], 1), axis=0)
            gains /= gains.mean(0)
    col = (w[..., None] * rgb * gains[:, None]).sum(0) / np.maximum(w.sum(0)[:, None], 1e-9)
    return col, w.sum(0), gains


def bake(capture: Capture, obj: int, verts_seq: np.ndarray, faces: np.ndarray, size: int = 1024,
         frames: list[int] | None = None, cam_subset: list[int] | None = None) -> dict:
    """Texture atlas + per-vertex colours from the tracked mesh sequence."""
    cams_all = capture.cameras()
    idx = cam_subset if cam_subset is not None else list(range(len(cams_all)))
    cams = [cams_all[i] for i in idx]
    names = [c.name for c in cams]
    T = len(verts_seq)
    frames = frames if frames is not None else list(range(0, T, max(1, T // 10)))
    vmap, uv_faces, uvs = unwrap(verts_seq[0], faces)
    fid, bary = texel_lookup(uv_faces, uvs, size)
    texel = fid >= 0
    tf, tb = fid[texel], bary[texel]
    acc_tex, acc_w = np.zeros((texel.sum(), 3)), np.zeros(texel.sum())
    acc_vc, acc_vw = np.zeros((len(verts_seq[0]), 3)), np.zeros(len(verts_seq[0]))
    gains_all = []
    for t in frames:
        V = verts_seq[t]
        fn = _normals(V, faces)
        vn = np.zeros_like(V)
        for i in range(3):
            np.add.at(vn, faces[:, i], fn)
        vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
        imgs = [capture.read_frame(n, t) for n in names]
        masks = [capture.read_mask(n, t, obj) for n in names]      # pixels that show THIS object
        # texels: position on the ORIGINAL faces (uv_faces index duplicated vertices -> vmap)
        Vuv = V[vmap]
        X = np.einsum("nk,nkc->nc", tb, Vuv[uv_faces[tf]])
        N = fn[tf]                                      # uv face i == original face i (xatlas keeps order)
        col, w, gains = blend(gather_colours(cams, imgs, masks, V, faces, X, N))
        acc_tex += col * w[:, None]; acc_w += w
        colv, wv, _ = blend(gather_colours(cams, imgs, masks, V, faces, V, vn))
        acc_vc += colv * wv[:, None]; acc_vw += wv
        gains_all.append(gains)
    tex = np.zeros((size, size, 3), np.float32)
    seen = acc_w > 1e-6
    vals = np.zeros((texel.sum(), 3))
    vals[seen] = acc_tex[seen] / acc_w[seen, None]
    tex[texel] = vals
    known = np.zeros((size, size), bool)
    known[np.where(texel)[0][seen], np.where(texel)[1][seen]] = True
    # fill texels nobody saw + a margin around the charts (avoids dark seams when sampling)
    tex8 = np.clip(tex, 0, 255).astype(np.uint8)
    hole = (~known).astype(np.uint8)
    tex8 = cv2.inpaint(tex8, hole, 3, cv2.INPAINT_TELEA)
    vcol = np.where(acc_vw[:, None] > 1e-6, acc_vc / np.maximum(acc_vw[:, None], 1e-9), 128)
    return dict(texture=tex8, vmap=vmap, uv_faces=uv_faces, uvs=uvs, vertex_colors=np.clip(vcol, 0, 255).astype(np.uint8),
                seen_fraction=float(seen.mean()), gains=np.mean(gains_all, 0))
