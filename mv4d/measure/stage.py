"""
M5 stage: for every frame, one visual hull per object (occlusion-aware), metric
depth from Depth Anything 3, and the depth points of each object. Everything is
carved inside the capture area (area.json: the square between the cameras).

Writes, per object k, in measure/obj_kk/:
    hull_NNNNN.ply     the object's visual hull mesh
    grid_NNNNN.npz     its voxels (used by templates, fusion and tracking)
    points_NNNNN.ply   its measured surface points (depth fusion)
    normals_NNNNN.npy  their normals
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from ..area import CaptureArea
from ..io import Capture, save_mesh, save_points
from ..render_cpu import rasterize
from .depth import align_to_scene, predict_depth_da3
from .fuse import fuse_frame
from .hull import VoxelGrid, auto_box, grid_to_mesh, object_hulls

# depth_fn(images, cameras, frame index) -> one depth map per camera (any scale/shift)
DepthFn = Callable[[list, list, int], list]


def run_measure(capture: Capture, resolution: int = 128, frames: list[int] | None = None,
                depth_fn: DepthFn | None = None) -> dict:
    """depth_fn: the depth model (Depth Anything 3 by default). Tests pass ground truth here."""
    if depth_fn is None:
        depth_fn = lambda images, cams, frame: predict_depth_da3(images, cams)
    cams = capture.cameras()
    names = [c.name for c in cams]
    ids = capture.object_ids()
    T = capture.num_frames()
    frames = frames if frames is not None else list(range(T))
    out = capture.measure_dir

    # one box for the whole take: union of the boxes found on a few frames
    sample = frames[::max(1, len(frames) // 5)]
    area = CaptureArea.of(capture)
    floor_ok = [area.floor_mask(c) for c in cams]
    boxes = [auto_box(cams, capture.read_masks(i), search=area.box()) for i in sample]
    box = (np.min([b[0] for b in boxes], 0), np.max([b[1] for b in boxes], 0))
    report = {"resolution": resolution, "box": [box[0].tolist(), box[1].tolist()], "objects": ids, "frames": {}}

    for i in frames:
        labels = [capture.read_labels(n, i) for n in names]
        hulls = object_hulls(cams, labels, ids, resolution, box)

        # union hull (all objects) -> reference depth for the metric alignment
        union = VoxelGrid(np.any([g.occ for g in hulls.values()], axis=0), next(iter(hulls.values())).origin,
                          next(iter(hulls.values())).voxel)
        uv_, uf_ = grid_to_mesh(union)
        preds = depth_fn([capture.read_frame(n, i) for n in names], cams, i)
        depths, scales = [], []
        for c, p, lab, fok in zip(cams, preds, labels, floor_ok):
            hull_depth = rasterize(c, uv_, uf_).depth
            d, a, b = align_to_scene(np.asarray(p, float), c, lab > 0, hull_depth, fok)
            depths.append(d)
            scales.append((a, b))

        frame_rep = {"depth_scale_shift": scales}
        for k, g in hulls.items():
            d = Capture.obj_dir(out, k)
            d.mkdir(parents=True, exist_ok=True)        # an empty hull writes no mesh, the rest still goes here
            if g.occ.any():
                v, f = grid_to_mesh(g)
                save_mesh(d / f"hull_{i:05d}.ply", v, f)
            g.save(d / f"grid_{i:05d}.npz")
            pts, normals = fuse_frame(cams, depths, [lab == k for lab in labels], g)
            save_points(d / f"points_{i:05d}.ply", pts)
            np.save(d / f"normals_{i:05d}.npy", normals.astype(np.float32))
            frame_rep[f"obj_{k:02d}"] = dict(voxels=int(g.occ.sum()),
                                             volume_l=float(g.occ.sum() * g.voxel ** 3 * 1000), points=len(pts))
        report["frames"][i] = frame_rep
    capture.write_report(out, report)
    return report
