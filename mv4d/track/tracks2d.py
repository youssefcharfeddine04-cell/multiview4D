"""
M7 (optional) - 2D point tracks, turned into constraints on the mesh.

Two trackers:
  lk        : OpenCV pyramidal Lucas-Kanade optical flow with a forward-backward
              check (CPU, always available, good for short clips and textured objects)
  cotracker : CoTracker3 (GPU, much more robust to occlusion and long clips)

Silhouettes say nothing about motion INSIDE the outline (a ball spinning in place
has the same silhouette in every frame). Point tracks fix this: CoTracker3
follows a grid of points through each video. A track seen by 2+ cameras at the
rest frame is triangulated, attached to the nearest template vertex, and then
the tracker asks that vertex to project onto the track in every frame (E_trk).

Output: track/tracks2d.npz with
    vid (n,)              template vertex of each attached track
    uv  (T, n_cams, n, 2) track position per frame and camera (pixels)
    vis (T, n_cams, n)    whether the track is visible
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from ..geometry import triangulate
from ..io import Capture
from ..template.base import Template


def cotracker_video(frames: np.ndarray, queries: np.ndarray, device: str = "cuda"):
    """CoTracker3 (GPU). NOT tested in the CPU build environment; see
    https://github.com/facebookresearch/co-tracker for the current loading code.

    frames : (T, H, W, 3) uint8;  queries: (n, 3) rows of (frame, x, y)
    returns tracks (T, n, 2) and visibility (T, n)
    """
    import torch
    model = torch.hub.load("facebookresearch/co-tracker", "cotracker3_offline").to(device)
    video = torch.tensor(frames).permute(0, 3, 1, 2)[None].float().to(device)
    q = torch.tensor(queries, dtype=torch.float32)[None].to(device)
    tracks, vis = model(video, queries=q)
    return tracks[0].cpu().numpy(), vis[0].cpu().numpy() > 0.5


def lk_tracks(capture: Capture, template: Template, n_points: int = 500, fb_max_px: float = 1.0,
              win: int = 21) -> dict:
    """Track projections of template vertices through every camera's video with optical flow.

    The tracks start at the rest frame where template vertex i is visible, so track j in every
    camera belongs to the same vertex vid[j]; the tracker then asks that vertex to follow it.
    A point is dropped when the forward-backward error exceeds `fb_max_px` or it leaves the mask.
    """
    import cv2
    vids, q, vis0 = queries_from_template(capture, template, n_points)
    names = capture.camera_names()
    T, r = capture.num_frames(), template.rest_frame
    n_cams, n = len(names), len(vids)
    uv = np.zeros((T, n_cams, n, 2), np.float32)
    vis = np.zeros((T, n_cams, n), bool)
    lk = dict(winSize=(win, win), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    for k, name in enumerate(names):
        gray = [cv2.cvtColor(capture.read_frame(name, t), cv2.COLOR_RGB2GRAY) for t in range(T)]
        uv[r, k] = q[k]
        vis[r, k] = vis0[k]
        for step in (1, -1):
            pts, alive = q[k].astype(np.float32).copy(), vis0[k].copy()
            t = r
            while 0 <= t + step < T and alive.any():
                a, b = gray[t], gray[t + step]
                idx = np.where(alive)[0]
                p0 = pts[idx].reshape(-1, 1, 2)
                p1, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p0, None, **lk)
                p0b, st2, _ = cv2.calcOpticalFlowPyrLK(b, a, p1, None, **lk)
                fb = np.linalg.norm((p0b - p0).reshape(-1, 2), axis=1)
                p1 = p1.reshape(-1, 2)
                m = capture.read_mask(name, t + step)
                u, v = np.round(p1[:, 0]).astype(int), np.round(p1[:, 1]).astype(int)
                inside = (u >= 0) & (u < m.shape[1]) & (v >= 0) & (v < m.shape[0])
                inside[inside] = m[v[inside], u[inside]]
                ok = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < fb_max_px) & inside
                alive[idx[~ok]] = False
                pts[idx[ok]] = p1[ok]
                t += step
                uv[t, k, idx[ok]] = p1[ok]
                vis[t, k, idx[ok]] = True
    out = capture.track_dir / "tracks2d.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, vid=vids, uv=uv, vis=vis)
    return dict(points=int(n), visible_rest=int(vis[r].any(0).sum()),
                alive_end=int(vis[-1].any(0).sum()), alive_start=int(vis[0].any(0).sum()))


def attach_tracks(capture: Capture, template: Template, uv: np.ndarray, vis: np.ndarray,
                  max_dist: float = 0.02, max_reproj_px: float = 3.0):
    """Triangulate rest-frame track points seen by >= 2 cameras and attach them to vertices.

    uv  : (T, n_cams, n, 2) tracks of the SAME physical points in all cameras are not known,
          so here each camera's tracks are matched to the others by triangulation consistency.
          This simple version assumes the caller already associated tracks across cameras
          (e.g. by projecting template vertices at the rest frame and starting tracks there).
    """
    cams = capture.cameras()
    r = template.rest_frame
    Ps = [c.P for c in cams]
    tree = cKDTree(template.verts)
    keep, vids = [], []
    for j in range(uv.shape[2]):
        seen = [k for k in range(len(cams)) if vis[r, k, j]]
        if len(seen) < 2:
            continue
        X = triangulate([Ps[k] for k in seen], [uv[r, k, j] for k in seen])
        err = max(np.linalg.norm(cams[k].project(X[None])[0][0] - uv[r, k, j]) for k in seen)
        d, vid = tree.query(X)
        if d < max_dist and err < max_reproj_px:
            keep.append(j); vids.append(vid)
    return np.array(vids), uv[:, :, keep], vis[:, :, keep]


def queries_from_template(capture: Capture, template: Template, n: int = 400, seed: int = 0):
    """Start tracks at projections of template vertices visible at the rest frame, so the same
    physical point is tracked in every camera (gives the cross-camera association for free)."""
    from ..render_cpu import rasterize
    rng = np.random.default_rng(seed)
    vids = rng.choice(len(template.verts), min(n * 3, len(template.verts)), replace=False)
    cams = capture.cameras()
    q, vis0 = [], []
    for c in cams:
        r = rasterize(c, template.verts, template.faces)
        uv, z = c.project(template.verts[vids])
        u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
        inside = (u >= 0) & (u < c.width) & (v >= 0) & (v < c.height)
        visible = np.zeros(len(vids), bool)
        visible[inside] = np.abs(r.depth[v[inside], u[inside]] - z[inside]) < 0.01
        q.append(uv); vis0.append(visible)
    return vids, np.stack(q), np.stack(vis0)
