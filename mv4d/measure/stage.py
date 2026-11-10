"""
M5 stage: per-frame visual hull + (optional) fused depth points.

Writes measure/hull_NNNNN.ply, measure/grid_NNNNN.npz, measure/points_NNNNN.ply.

depth = "none" : points sampled on the hull surface (CPU fallback)
        "gt"   : depth rendered from the ground-truth mesh (synthetic tests of this code path)
        "da3"  : Depth Anything 3, aligned to metres with the floor and the hull (GPU)
"""
from __future__ import annotations

import numpy as np

from ..io import Capture, save_mesh, save_points
from ..render_cpu import rasterize
from . import depth as dep
from .fuse import fuse_frame
from .hull import auto_box, grid_to_mesh, visual_hull


def run_measure(capture: Capture, depth: str = "none", resolution: int = 128, tolerance: int = 0,
                frames: list[int] | None = None) -> dict:
    cams = capture.cameras()
    names = [c.name for c in cams]
    T = capture.num_frames()
    frames = frames if frames is not None else list(range(T))
    out = capture.measure_dir
    out.mkdir(parents=True, exist_ok=True)
    # one bounding box for the whole take (union of per-frame boxes on a few frames)
    boxes = [auto_box(cams, [capture.read_mask(n, i) for n in names]) for i in frames[::max(1, len(frames) // 5)]]
    box = (np.min([b[0] for b in boxes], 0), np.max([b[1] for b in boxes], 0))
    report = {"depth": depth, "resolution": resolution, "box": [box[0].tolist(), box[1].tolist()], "frames": {}}
    gt_v = np.load(capture.path("gt", "verts.npy")) if depth == "gt" else None
    gt_f = np.load(capture.path("gt", "faces.npy")) if depth == "gt" else None

    for i in frames:
        masks = [capture.read_mask(n, i) for n in names]
        g = visual_hull(cams, masks, resolution, tolerance, box)
        v, f = grid_to_mesh(g)
        save_mesh(out / f"hull_{i:05d}.ply", v, f)
        g.save(out / f"grid_{i:05d}.npz")
        if depth == "none":
            pts = v[::max(1, len(v) // 20000)]
            normals = None
        else:
            if depth == "gt":
                depths = [rasterize(c, gt_v[i], gt_f).depth for c in cams]
            elif depth == "da3":
                imgs = [capture.read_frame(n, i) for n in names]
                preds = dep.predict_depth_da3(imgs, cams)
                depths = []
                for c, p, m in zip(cams, preds, masks):
                    ref_floor = dep.floor_depth(c)
                    ref_hull = rasterize(c, v, f).depth
                    ref = np.where(m, ref_hull, ref_floor)
                    w = np.where(m, 0.2, 1.0) * np.isfinite(ref)
                    a, b = dep.align_depth(p, ref, w, shift=True)
                    depths.append(a * p + b)
            else:
                raise ValueError(depth)
            pts, normals = fuse_frame(cams, depths, masks, g)
        save_points(out / f"points_{i:05d}.ply", pts)
        if normals is not None:
            np.save(out / f"normals_{i:05d}.npy", normals.astype(np.float32))
        report["frames"][i] = dict(voxels=int(g.occ.sum()), volume_l=float(g.occ.sum() * g.voxel ** 3 * 1000),
                                   hull_vertices=len(v), points=len(pts))
    capture.write_report(out, report)
    return report
