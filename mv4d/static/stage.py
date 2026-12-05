"""
M5c stage: the still part of the capture area (no names needed).

1. Depth on a few frames spread over the take (Depth Anything 3), aligned to
   metres on the area's floor. Pixels of tracked objects are masked out.
2. Depth carving inside the area over all cameras and frames (carve.py): the
   filled voxels are the still objects. Each connected piece is one object,
   meshed with marching cubes.
3. Colours of the still objects: each vertex takes the colour of the cameras
   that see it (z-buffer against all still objects, pixel not covered by a
   tracked object), median over frames (removes passing things), cameras
   weighted by how squarely they face the surface.
4. The floor of the area as one textured polygon: each texel (a 5 mm square of
   floor) takes the median colour of the cameras and frames that see it. "Sees
   it" is decided with the measured depth (the depth at that pixel is the
   floor's depth), so a still object in front never paints the floor.
   Spots nobody sees (under a still object) are filled in from around them.

Outputs in static/:
    still_kk.ply        still object k (vertex colours)
    floor.ply           the floor polygon, floor_texture.png its texture, floor.npz (verts, faces, uvs)
    grid.npz            the filled voxels
    report.json
"""
from __future__ import annotations

import warnings
from typing import Callable

import cv2
import numpy as np

from ..area import CaptureArea
from ..io import Capture, save_mesh, write_rgb
from ..measure.depth import align_to_scene, predict_depth_da3
from ..render_cpu import rasterize
from ..template.base import largest_component, mesh_from_grid, taubin_smooth
from .carve import depth_carve, split_objects

DepthFn = Callable[[list, list, int], list]


def vertex_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = np.zeros_like(v)
    for i in range(3):
        np.add.at(n, f[:, i], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def _views(capture: Capture, frames: list[int]):
    """(camera, image, label mask) for every camera and sampled frame."""
    cams = capture.cameras()
    return [(c, capture.read_frame(c.name, t), capture.read_labels(c.name, t)) for t in frames for c in cams]


def colour_vertices(views, verts: np.ndarray, faces: np.ndarray, zbuf: dict, min_cos: float = 0.2) -> np.ndarray:
    """Median colour per camera over frames, blended across cameras by facing. (V, 3) uint8."""
    n = vertex_normals(verts, faces)
    acc, wsum = np.zeros((len(verts), 3)), np.zeros(len(verts))
    by_cam: dict[str, list] = {}
    for cam, img, lab in views:
        by_cam.setdefault(cam.name, []).append((cam, img, lab))
    for name, vs in by_cam.items():
        cam = vs[0][0]
        uv, z = cam.project(verts)
        u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
        ok = (z > 0) & (u >= 0) & (u < cam.width) & (v >= 0) & (v < cam.height)
        ok[ok] &= np.abs(zbuf[name][v[ok], u[ok]] - z[ok]) < 0.02          # not hidden by a still object
        view = (verts - cam.center) / np.linalg.norm(verts - cam.center, axis=1, keepdims=True)
        cos = -(n * view).sum(1)
        ok &= cos > min_cos
        samples = np.full((len(vs), len(verts), 3), np.nan)
        for i, (_, img, lab) in enumerate(vs):
            m = ok.copy()
            m[m] &= lab[v[m], u[m]] == 0                                     # no tracked object in front
            samples[i, m] = img[v[m], u[m]]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)      # pixels never seen: all-nan
            col = np.nanmedian(samples, 0)
        seen = np.isfinite(col[:, 0])
        acc[seen] += cos[seen, None] ** 2 * col[seen]
        wsum[seen] += cos[seen] ** 2
    out = np.full((len(verts), 3), 128.0)
    out[wsum > 0] = acc[wsum > 0] / wsum[wsum > 0, None]
    return np.clip(out, 0, 255).astype(np.uint8)


def floor_texture(area: CaptureArea, views, depths: list[np.ndarray], res: float = 0.005, tol: float = 0.03):
    """Orthographic texture of the area's floor (row = z, column = x) and the floor polygon mesh."""
    lo, hi = area.box()
    W, H = int(np.ceil((hi[0] - lo[0]) / res)), int(np.ceil((hi[2] - lo[2]) / res))
    jj, ii = np.meshgrid(np.arange(W), np.arange(H))
    X = np.stack([lo[0] + (jj + 0.5) * res, np.zeros_like(jj, float), lo[2] + (ii + 0.5) * res], -1).reshape(-1, 3)
    inside = area.inside_polygon(X[:, [0, 2]])
    acc, wsum = np.zeros((len(X), 3)), np.zeros(len(X))
    by_cam: dict[str, list] = {}
    for (cam, img, lab), d in zip(views, depths):
        by_cam.setdefault(cam.name, []).append((cam, img, lab, d))
    for name, vs in by_cam.items():
        cam = vs[0][0]
        uv, z = cam.project(X)
        u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
        ok = inside & (z > 0) & (u >= 0) & (u < cam.width) & (v >= 0) & (v < cam.height)
        ray = (X - cam.center) / np.linalg.norm(X - cam.center, axis=1, keepdims=True)
        w = np.abs(ray[:, 1]) / np.maximum(z, 0.1) ** 2                     # squarer, closer views count more
        samples = np.full((len(vs), ok.sum(), 3), np.nan)
        uu, vv, zz = u[ok], v[ok], z[ok]
        for i, (_, img, lab, d) in enumerate(vs):
            m = (lab[vv, uu] == 0) & (np.abs(d[vv, uu] - zz) < tol + 0.01 * zz)   # the pixel shows the floor
            samples[i, m] = img[vv, uu][m]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)      # pixels never seen: all-nan
            col = np.nanmedian(samples, 0)
        seen = np.isfinite(col[:, 0])
        sel = np.where(ok)[0][seen]
        acc[sel] += w[sel, None] * col[seen]
        wsum[sel] += w[sel]
    tex = np.zeros((len(X), 3), np.uint8)
    have = wsum > 0
    tex[have] = np.clip(acc[have] / wsum[have, None], 0, 255)
    tex = tex.reshape(H, W, 3)
    hole = ((~have) & inside).reshape(H, W).astype(np.uint8)
    if hole.any():
        tex = cv2.inpaint(tex, hole, 5, cv2.INPAINT_TELEA)                  # spots nobody sees
    # the polygon as a triangle fan, UV = position in the texture (v = 0 at the bottom row)
    P = area.polygon
    verts = np.c_[P[:, 0], np.zeros(len(P)), P[:, 1]]
    faces = np.array([[0, i + 1, i] for i in range(1, len(P) - 1)], np.int64)
    uvs = np.c_[(P[:, 0] - lo[0]) / (hi[0] - lo[0]), 1 - (P[:, 1] - lo[2]) / (hi[2] - lo[2])]
    # face winding: normal must point up (+y)
    n = np.cross(verts[faces[0, 1]] - verts[faces[0, 0]], verts[faces[0, 2]] - verts[faces[0, 0]])
    if n[1] < 0:
        faces = faces[:, ::-1]
    return tex, verts, faces, uvs, float(have[inside].mean())


def run_static(capture: Capture, n_frames: int = 8, voxel: float = 0.02, depth_fn: DepthFn | None = None,
               floor_res: float = 0.005) -> dict:
    """depth_fn: the depth model (Depth Anything 3 by default). Tests pass ground truth here."""
    if depth_fn is None:
        depth_fn = lambda images, cams, frame: predict_depth_da3(images, cams)
    cams = capture.cameras()
    area = CaptureArea.of(capture)
    T = capture.num_frames()
    frames = sorted({int(round(x)) for x in np.linspace(0, T - 1, min(n_frames, T))})
    floor_ok = [area.floor_mask(c) for c in cams]

    # 1. metric depth of every view, pixels of tracked objects marked unknown
    carve_views, report = [], {"frames": frames, "voxel": voxel, "depth_scale_shift": {}}
    for t in frames:
        labels = [capture.read_labels(c.name, t) for c in cams]
        preds = depth_fn([capture.read_frame(c.name, t) for c in cams], cams, t)
        report["depth_scale_shift"][t] = []
        for c, p, lab, fok in zip(cams, preds, labels, floor_ok):
            d, a, b = align_to_scene(np.asarray(p, float), c, lab > 0, None, fok)
            carve_views.append((c, d, lab > 0))
            report["depth_scale_shift"][t].append((a, b))

    # 2. filled voxels -> one mesh per still object
    g = depth_carve(area, carve_views, voxel)
    out = capture.static_dir
    out.mkdir(parents=True, exist_ok=True)
    g.save(out / "grid.npz")
    for old in out.glob("still_*.ply"):
        old.unlink()
    meshes = []
    for piece in split_objects(g):
        v, f = mesh_from_grid(piece, target_faces=6000, sigma=1.0)
        v, f = largest_component(v, f)
        meshes.append((taubin_smooth(v, f, 5), f))

    # 3-4. colours, floor texture (z-buffer of all still objects per camera)
    views = _views(capture, frames)
    zbuf = {}
    for c in cams:
        z = np.full((c.height, c.width), np.inf)
        for v, f in meshes:
            z = np.fmin(z, rasterize(c, v, f).depth)
        zbuf[c.name] = z
    report["objects"] = []
    for k, (v, f) in enumerate(meshes, 1):
        col = colour_vertices(views, v, f, zbuf)
        save_mesh(out / f"still_{k:02d}.ply", v, f, col)
        lo_, hi_ = v.min(0), v.max(0)
        report["objects"].append(dict(id=k, vertices=len(v), size_m=(hi_ - lo_).round(3).tolist(),
                                      centre=((hi_ + lo_) / 2).round(3).tolist()))
    tex, fv, ff, uvs, seen = floor_texture(area, views, [d for _, d, _ in carve_views], floor_res)
    write_rgb(out / "floor_texture.png", tex)
    np.savez_compressed(out / "floor.npz", verts=fv, faces=ff, uvs=uvs)
    save_mesh(out / "floor.ply", fv, ff)
    report["floor"] = dict(texture_px=list(tex.shape[:2]), resolution_m=floor_res, seen_fraction=seen)
    capture.write_report(out, report)
    return report


def load_static(capture: Capture) -> list[dict]:
    """Still objects and the floor, ready for export: [{"name", "verts" (V, 3), "faces", "appearance"}]."""
    import trimesh
    out = []
    d = capture.static_dir
    if (d / "floor.npz").exists():
        z = np.load(d / "floor.npz")
        tex = cv2.cvtColor(cv2.imread(str(d / "floor_texture.png")), cv2.COLOR_BGR2RGB)
        out.append(dict(name="floor", verts=z["verts"], faces=z["faces"],
                        appearance=dict(texture=tex, uvs=z["uvs"], vmap=np.arange(len(z["verts"])),
                                        uv_faces=z["faces"])))
    for p in sorted(d.glob("still_*.ply")):
        m = trimesh.load(str(p), process=False)
        out.append(dict(name=p.stem, verts=np.asarray(m.vertices), faces=np.asarray(m.faces),
                        appearance=dict(vertex_colors=np.asarray(m.visual.vertex_colors)[:, :3])))
    return out
