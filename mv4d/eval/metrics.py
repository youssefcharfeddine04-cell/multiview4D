"""
M10a - Metrics.

| metric            | measures                                   | better |
|-------------------|--------------------------------------------|--------|
| silhouette IoU    | outline agreement with each camera's mask  | higher |
| PSNR (dB)         | pixel error of a rendered view             | higher |
| SSIM              | structural similarity of a rendered view   | higher |
| LPIPS             | learned perceptual distance (optional)     | lower  |
| Chamfer (mm)      | distance between two surfaces (needs GT)   | lower  |
| acceleration      | jitter: mean vertex acceleration           | lower  |
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial import cKDTree

from ..cameras import Camera
from ..render_cpu import rasterize, shade_uv_texture, shade_vertex_colors


def iou(a: np.ndarray, b: np.ndarray) -> float:
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 1.0


def silhouette_iou(cam: Camera, verts, faces, mask, ignore=None, scale: float = 0.5) -> float:
    """IoU of the mesh's silhouette with a mask. Pixels in `ignore` (another object in front,
    where this one may be hidden) are left out of both."""
    cs = cam.scaled(scale)
    small = lambda x: cv2.resize(x.astype(np.uint8), (cs.width, cs.height), interpolation=cv2.INTER_NEAREST) > 0
    r, m = rasterize(cs, verts, faces).mask, small(mask)
    if ignore is not None:
        keep = ~small(ignore)
        r, m = r & keep, m & keep
    return iou(r, m)


def psnr(a: np.ndarray, b: np.ndarray, region: np.ndarray | None = None) -> float:
    a, b = a.astype(np.float64), b.astype(np.float64)
    d = (a - b) ** 2
    mse = d[region].mean() if region is not None else d.mean()
    return float(10 * np.log10(255.0 ** 2 / max(mse, 1e-10)))


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    from skimage.metrics import structural_similarity
    return float(structural_similarity(a, b, channel_axis=-1, data_range=255))


def lpips_distance(a: np.ndarray, b: np.ndarray):
    """LPIPS if the `lpips` package is installed, else None."""
    try:
        import lpips
        import torch
    except ImportError:
        return None
    if not hasattr(lpips_distance, "net"):
        lpips_distance.net = lpips.LPIPS(net="alex", verbose=False)
    t = lambda x: torch.tensor(x).permute(2, 0, 1)[None].float() / 127.5 - 1
    with torch.no_grad():
        return float(lpips_distance.net(t(a), t(b)))


def chamfer_mm(va, fa, vb, fb, n: int = 5000, seed: int = 0) -> float:
    import trimesh
    np.random.seed(seed)
    sa = trimesh.Trimesh(va, fa, process=False).sample(n)
    sb = trimesh.Trimesh(vb, fb, process=False).sample(n)
    return float(500 * (cKDTree(sa).query(sb)[0].mean() + cKDTree(sb).query(sa)[0].mean()))


def render_appearance(cam: Camera, verts, faces, appearance: dict | None, background=None):
    """Render the mesh with its texture (preferred) or vertex colours. Returns RGB, mask, depth."""
    if appearance is not None and "texture" in appearance:
        vm, uvf, uvs = appearance["vmap"], appearance["uv_faces"], appearance["uvs"]
        r = rasterize(cam, verts[vm], uvf)
        face_uvs = np.stack([uvs[uvf[:, i]] for i in range(3)], 1)
        face_uvs = np.c_[face_uvs[..., 0:1], 1 - face_uvs[..., 1:2]].reshape(-1, 3, 2)
        img = shade_uv_texture(r, face_uvs, appearance["texture"])
    else:
        r = rasterize(cam, verts, faces)
        cols = appearance["vertex_colors"] if appearance is not None else np.full((len(verts), 3), 180)
        img = shade_vertex_colors(r, faces, cols.astype(float))
    if background is not None:
        img[~r.mask] = background[~r.mask]
    return img, r.mask, r.depth


def render_scene(cam: Camera, objects: list, background: np.ndarray):
    """Render several objects [(verts, faces, appearance), ...] into one image: at each pixel
    the nearest object wins (z-buffer). Returns RGB and the mask of all objects."""
    img = background.copy()
    zbuf = np.full(background.shape[:2], np.inf)
    for verts, faces, app in objects:
        im, m, d = render_appearance(cam, verts, faces, app)
        front = m & (d < zbuf)
        img[front], zbuf[front] = im[front], d[front]
    return img, np.isfinite(zbuf)


def bbox_crop(*imgs, mask):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return imgs
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    return tuple(im[y0:y1, x0:x1] for im in imgs)
