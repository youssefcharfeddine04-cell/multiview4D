"""
Stand-ins for the GPU models, built from a synthetic scene's ground truth.

The pipeline itself only runs the real models (SAM 3.1, Depth Anything 3, CoTracker3).
These functions let the tests exercise everything AROUND the models on a CPU:
they are passed to the stages through the same hooks the models use.
"""
from __future__ import annotations

import json

import cv2
import numpy as np

from mv4d.io import Capture
from mv4d.render_cpu import rasterize


def gt_objects(capture: Capture) -> list[dict]:
    return json.loads(capture.path("gt", "objects.json").read_text())["objects"]


def fake_sam(capture: Capture, seed: int = 0):
    """Like SAM 3: instance masks per camera for a prompt, with ids SHUFFLED per camera
    (as SAM's ids are unrelated between cameras)."""
    objs = gt_objects(capture)
    rng = np.random.default_rng(seed)

    def instance_fn(paths, prompt):
        cam = paths[0].parent.name
        perm = {o["id"]: int(v) for o, v in zip(objs, rng.permutation(len(objs)) + 10)}
        out = []
        for p in paths:
            lab = cv2.imread(str(capture.path("gt", "masks", cam, p.name)), cv2.IMREAD_UNCHANGED)
            out.append({perm[o["id"]]: lab == o["id"] for o in objs if o["prompt"] == prompt and (lab == o["id"]).any()})
        return out
    return instance_fn


def gt_static(capture: Capture) -> list[dict]:
    """Still things of the scene (multi scene): name, inside_area, verts (V, 3), faces."""
    p = capture.path("gt", "static.json")
    if not p.exists():
        return []
    out = []
    for d in json.loads(p.read_text()):
        g = capture.path("gt", "static", d["name"])
        out.append(dict(d, verts=np.load(g / "verts.npy"), faces=np.load(g / "faces.npy")))
    return out


def fake_depth(capture: Capture):
    """Like Depth Anything 3: one depth map per camera for a frame. Exact depth of all
    true objects and still things, then scaled and shifted per camera (as an unaligned
    network output)."""
    objs = gt_objects(capture)
    meshes = [(np.load(capture.path("gt", f"obj_{o['id']:02d}", "verts.npy")),
               np.load(capture.path("gt", f"obj_{o['id']:02d}", "faces.npy"))) for o in objs]
    meshes += [(np.repeat(st["verts"][None], capture.num_frames(), 0), st["faces"]) for st in gt_static(capture)]

    def depth_fn(images, cams, frame):
        out = []
        for k, c in enumerate(cams):
            V = np.concatenate([m[0][frame] for m in meshes])
            starts = np.cumsum([0] + [len(m[0][frame]) for m in meshes])
            F = np.concatenate([m[1] + starts[i] for i, m in enumerate(meshes)])
            d = rasterize(c, V, F).depth
            from mv4d.measure.depth import floor_depth
            fl = floor_depth(c)
            d = np.where(np.isfinite(d), d, fl)
            d = np.where(np.isfinite(d), d, 10.0)
            out.append((d - 0.1 * k) / (1.0 + 0.1 * k))      # wrong scale and shift, different per camera
        return out
    return depth_fn


def fake_tracker(capture: Capture, obj_gt: int, template_verts_rest: np.ndarray):
    """Like CoTracker3, for one object: each query pixel is attached to the true surface point it
    shows at the query frame, and that point is projected into every frame (visibility by z-buffer
    over all true objects)."""
    from mv4d.render_cpu import rasterize as _ras
    objs = gt_objects(capture)
    meshes = {o["id"]: (np.load(capture.path("gt", f"obj_{o['id']:02d}", "verts.npy")),
                        np.load(capture.path("gt", f"obj_{o['id']:02d}", "faces.npy"))) for o in objs}
    cams = {c.name: c for c in capture.cameras()}
    GV, GF = meshes[obj_gt]

    def track_fn(frames, queries, _cam=[None]):
        # which camera: the frames match one camera's frames; find it by comparing frame 0
        name = next(n for n in cams if np.array_equal(capture.read_frame(n, 0), frames[0]))
        c = cams[name]
        r = int(queries[0, 0])
        # true surface point under each query pixel at the rest frame: back-project with true depth
        d = _ras(c, GV[r], GF).depth
        uvq = queries[:, 1:]
        u = np.clip(np.round(uvq[:, 0]).astype(int), 0, c.width - 1)
        v = np.clip(np.round(uvq[:, 1]).astype(int), 0, c.height - 1)
        z = d[v, u]
        z = np.where(np.isfinite(z), z, np.nanmedian(z[np.isfinite(z)]))
        X0 = c.backproject(uvq, z)
        from scipy.spatial import cKDTree
        _, j = cKDTree(GV[r]).query(X0)                   # follow the nearest true vertex
        T = len(frames)
        tracks = np.zeros((T, len(queries), 2), np.float32)
        vis = np.zeros((T, len(queries)), bool)
        still = gt_static(capture)
        for t in range(T):
            parts = [(meshes[o["id"]][0][t], meshes[o["id"]][1]) for o in objs] + [(x["verts"], x["faces"]) for x in still]
            V = np.concatenate([p[0] for p in parts])
            starts = np.cumsum([0] + [len(p[0]) for p in parts])
            F = np.concatenate([p[1] + starts[i] for i, p in enumerate(parts)])
            dz = _ras(c, V, F).depth
            uv, zz = c.project(GV[t][j])
            tracks[t] = uv
            uu = np.clip(np.round(uv[:, 0]).astype(int), 0, c.width - 1)
            vv = np.clip(np.round(uv[:, 1]).astype(int), 0, c.height - 1)
            vis[t] = zz <= dz[vv, uu] + 0.01
        return tracks, vis
    return track_fn
