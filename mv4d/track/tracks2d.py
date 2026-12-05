"""
M7 - 2D point tracks with CoTracker3, turned into constraints on the mesh (E_trk).

Silhouettes say nothing about motion INSIDE the outline (a ball spinning in place
has the same silhouette in every frame). Point tracks fix this: CoTracker3
follows many points through each camera's video at once, with attention across
time and across points, and says in every frame whether each point is visible.

Queries: template vertices of the object that are visible at the rest frame in a
camera (depth test against the template, and the pixel must show THIS object).
Each track therefore starts on a known vertex, in every camera, with no matching
step. The tracker then asks that vertex to project onto its track (E_trk).

Output: track/obj_kk/tracks2d.npz with
    vid (n,)              template vertex of each track
    uv  (T, n_cams, n, 2) track position per frame and camera (pixels)
    vis (T, n_cams, n)    whether the track is visible there
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from ..io import Capture
from ..render_cpu import rasterize
from ..template.base import Template

# track_fn(frames (T, H, W, 3) uint8, queries (n, 3) rows (frame, x, y)) -> (tracks (T, n, 2), visible (T, n))
TrackFn = Callable[[np.ndarray, np.ndarray], tuple]


_COTRACKER = {}


def cotracker_video(frames: np.ndarray, queries: np.ndarray, device: str = "cuda"):
    """CoTracker3 offline model (GPU). Written against the co-tracker README (torch.hub);
    it could not be run in the CPU build environment."""
    import torch
    if "model" not in _COTRACKER:
        _COTRACKER["model"] = torch.hub.load("facebookresearch/co-tracker", "cotracker3_offline").to(device)
    model = _COTRACKER["model"]
    video = torch.tensor(frames).permute(0, 3, 1, 2)[None].float().to(device)      # (1, T, 3, H, W)
    q = torch.tensor(queries, dtype=torch.float32)[None].to(device)                # (1, n, 3)
    with torch.no_grad():
        tracks, vis = model(video, queries=q)
    return tracks[0].cpu().numpy(), vis[0].cpu().numpy() > 0.5


def queries_from_template(capture: Capture, template: Template, n: int = 400, seed: int = 0):
    """Template vertices visible at the rest frame in each camera, and their pixels there."""
    rng = np.random.default_rng(seed)
    vids = rng.choice(len(template.verts), min(n * 3, len(template.verts)), replace=False)
    r = template.rest_frame
    q, vis0 = [], []
    for c in capture.cameras():
        ras = rasterize(c, template.verts, template.faces)
        lab = capture.read_labels(c.name, r)
        uv, z = c.project(template.verts[vids])
        u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
        inside = (u >= 0) & (u < c.width) & (v >= 0) & (v < c.height)
        visible = np.zeros(len(vids), bool)
        visible[inside] = (np.abs(ras.depth[v[inside], u[inside]] - z[inside]) < 0.01) \
            & (lab[v[inside], u[inside]] == template.obj)
        q.append(uv); vis0.append(visible)
    return vids, np.stack(q), np.stack(vis0)


def track_object(capture: Capture, template: Template, n_points: int = 400,
                 track_fn: TrackFn | None = None) -> dict:
    """Run the point tracker for one object in every camera and save tracks2d.npz.

    track_fn: the point tracker (CoTracker3 by default). Tests pass ground truth here.
    """
    track_fn = track_fn or cotracker_video
    vids, q, vis0 = queries_from_template(capture, template, n_points)
    names = capture.camera_names()
    T, r = capture.num_frames(), template.rest_frame
    uv = np.zeros((T, len(names), len(vids), 2), np.float32)
    vis = np.zeros((T, len(names), len(vids)), bool)
    for k, name in enumerate(names):
        sel = np.where(vis0[k])[0]
        if len(sel) == 0:
            continue
        frames = np.stack([capture.read_frame(name, t) for t in range(T)])
        queries = np.c_[np.full(len(sel), r), q[k][sel]]
        tr, vi = track_fn(frames, queries)
        uv[:, k, sel] = tr
        # a track only counts where its pixel still shows this object (not hidden by another one)
        for t in range(T):
            lab = capture.read_labels(name, t)
            u = np.clip(np.round(tr[t, :, 0]).astype(int), 0, lab.shape[1] - 1)
            v = np.clip(np.round(tr[t, :, 1]).astype(int), 0, lab.shape[0] - 1)
            vis[t, k, sel] = vi[t] & (lab[v, u] == template.obj)
    out = Capture.obj_dir(capture.track_dir, template.obj)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "tracks2d.npz", vid=vids, uv=uv, vis=vis)
    return dict(obj=template.obj, points=int(len(vids)), visible_at_rest=int(vis[r].any(0).sum()),
                visible_last=int(vis[-1].any(0).sum()), visible_first=int(vis[0].any(0).sum()))
