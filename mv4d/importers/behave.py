"""
BEHAVE importer: one BEHAVE recording -> a MultiView4D capture folder.

BEHAVE (Bhatnagar et al., CVPR 2022) filmed people handling objects with 4
synchronised Azure Kinect cameras, calibrated by the authors. This replaces our
sync and calib stages: it writes the same capture folder they would.

Input (from https://virtualhumans.mpi-inf.mpg.de/behave/, see tools/get_behave_sample.py):
    <videos>/<seq>.<k>.color.mp4      colour video of Kinect k (k = 0..3), 30 fps
    <videos>/<seq>.<k>.time.json      its frame timestamps ({"color": [microseconds, ...]})
    <calibs>/intrinsics/<k>/calibration.json   lens of Kinect k (colour camera: fx, fy, cx, cy, distortion)
    <calibs>/<Date>/config/<k>/config.json     pose of Kinect k: rotation + translation, Kinect k -> world
    <calibs>/<Date>/background/t*/k<k>.depth.png   depth of the empty scene (mm), to find the floor

<seq> looks like Date01_Sub01_boxsmall_hand; <Date> is its first part.

What it does
1. Sync: for each output time, every camera takes its frame closest to one common
   timestamp (the Kinects are hardware-synchronised; this is BEHAVE's own rule).
2. Undistort every frame once (OpenCV, 8 distortion coefficients), so the rest of the
   pipeline uses the pure pinhole model; optionally resize.
3. Cameras: BEHAVE's world is Kinect 1's camera frame (y pointing DOWN, metres). The
   pipeline wants the floor at y = 0 with y UP. The floor is found in the empty-scene
   depth of all 4 Kinects: RANSAC plane fit among near-horizontal planes, refined by
   least squares on its inliers. The world is then rotated and moved so that plane is
   y = 0, the cameras are above it, and the origin is under the cameras' centre.

Output: <out>/frames/cam_0k/frame_NNNNN.png, <out>/calib/cameras.json, <out>/sync.json,
        <out>/import_report.json (floor fit, camera heights).
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from ..cameras import Camera, save_cameras
from ..io import write_rgb


# ---------------------------------------------------------------------------- calibration files
def load_kinect(calibs: Path, date: str, k: int) -> dict:
    """Colour-camera intrinsics, distortion and Kinect -> world pose of Kinect k."""
    cal = json.loads((calibs / "intrinsics" / str(k) / "calibration.json").read_text())["color"]
    K = np.array([[cal["fx"], 0, cal["cx"]], [0, cal["fy"], cal["cy"]], [0, 0, 1.0]])
    dist = np.asarray(cal["opencv"][4:], float)          # k1 k2 p1 p2 k3 k4 k5 k6 (OpenCV order)
    pose = json.loads((calibs / date / "config" / str(k) / "config.json").read_text())
    R_kw = np.asarray(pose["rotation"], float).reshape(3, 3)    # Kinect k -> world (Kinect 1)
    t_kw = np.asarray(pose["translation"], float)
    return dict(K=K, dist=dist, size=(int(cal["width"]), int(cal["height"])), R_kw=R_kw, t_kw=t_kw)


# ---------------------------------------------------------------------------- floor
def background_points(calibs: Path, date: str, kin: list[dict], step: int = 4, max_frames: int = 3) -> np.ndarray:
    """3D points (BEHAVE world) of the empty scene, from each Kinect's background depth (mm)."""
    bg = calibs / date / "background"
    frames = sorted(p for p in bg.glob("t*") if p.is_dir())[:max_frames]
    pts = []
    for k, kk in enumerate(kin):
        for f in frames:
            d = cv2.imread(str(f / f"k{k}.depth.png"), cv2.IMREAD_ANYDEPTH)
            if d is None:
                continue
            h, w = d.shape
            v, u = np.mgrid[0:h:step, 0:w:step]
            z = d[v, u].astype(float) / 1000.0
            ok = z > 0.2
            uv = np.stack([u[ok], v[ok]], -1).astype(np.float64)[:, None]
            # the depth is registered to the colour image, so it follows the colour lens
            K = kk["K"] * np.array([[w / kk["size"][0]], [h / kk["size"][1]], [1]])
            xy = cv2.undistortPoints(uv, K, kk["dist"]).reshape(-1, 2)
            Xk = np.c_[xy * z[ok][:, None], z[ok]]
            pts.append(Xk @ kk["R_kw"].T + kk["t_kw"])
    if not pts:
        raise FileNotFoundError(f"no background depth in {bg} (expected t*/k<k>.depth.png): "
                                "download calibs.zip, it holds the empty-scene depth used to find the floor")
    return np.concatenate(pts)


def fit_floor(points: np.ndarray, up_prior: np.ndarray, iters: int = 2000, tol: float = 0.02,
              max_tilt_deg: float = 30.0, seed: int = 0, below: np.ndarray | None = None,
              min_clearance: float = 0.3):
    """RANSAC plane among planes whose normal is within `max_tilt_deg` of `up_prior`
    (walls and table sides are excluded), then least squares on the inliers.
    below: optional camera centres (N, 3); only planes at least `min_clearance` metres under
    all of them are kept (otherwise the ceiling can win).
    Returns (unit normal n pointing up, offset d with n.X + d = 0, inlier fraction, inlier RMS in m)."""
    rng = np.random.default_rng(seed)
    P = points[rng.choice(len(points), min(len(points), 200_000), replace=False)]
    up = up_prior / np.linalg.norm(up_prior)
    cos_max = np.cos(np.radians(max_tilt_deg))
    best, best_count = None, 0
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        if abs(n @ up) < cos_max:
            continue
        if below is not None and ((below - a) @ (n if n @ up > 0 else -n)).min() < min_clearance:
            continue
        count = int((np.abs((P - a) @ n) < tol).sum())
        if count > best_count:
            best, best_count = (n, a), count
    if best is None:
        raise RuntimeError("no horizontal plane found in the background depth")
    n, a = best
    inl = P[np.abs((P - a) @ n) < tol]
    c = inl.mean(0)
    n = np.linalg.svd(inl - c, full_matrices=False)[2][-1]     # least-squares normal
    if n @ up < 0:
        n = -n
    d = -n @ c
    rms = float(np.sqrt(np.mean(((inl - c) @ n) ** 2)))
    return n, d, len(inl) / len(P), rms


def floor_frame(n: np.ndarray, d: float, centres: np.ndarray):
    """Rotation Rw and origin o of a world with y = n (up), origin under the cameras' centre:
    X_new = Rw (X_old - o)."""
    m = centres.mean(0)
    o = m - (n @ m + d) * n                                    # camera centre projected on the floor
    x = centres[0] - m
    x = x - (x @ n) * n
    x /= np.linalg.norm(x)
    z = np.cross(x, n)
    return np.stack([x, n, z]), o


# ---------------------------------------------------------------------------- frames
def sync_indices(times: list[np.ndarray], fps: float, start: float, duration: float | None):
    """Frame index per camera for each output time (BEHAVE's rule: per output time, pick the
    camera whose closest frame is nearest, and take every camera's frame closest to that time)."""
    t0 = max(t[0] for t in times) + start
    t1 = min(t[-1] for t in times)
    if duration is not None:
        t1 = min(t1, t0 + duration)
    out_t = np.arange(t0, t1 + 0.5 / fps, 1.0 / fps)          # t1 included
    idx = []
    for t in out_t:
        closest = [tt[np.argmin(np.abs(tt - t))] for tt in times]
        actual = closest[int(np.argmin([abs(c - t) for c in closest]))]
        idx.append([int(np.argmin(np.abs(tt - actual))) for tt in times])
    return np.array(idx), out_t


def read_frames(video: Path, wanted: np.ndarray):
    """Yield (position in `wanted`, RGB frame) reading the video once, in order."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(video)
    order = np.argsort(wanted, kind="stable")
    i, last = 0, None
    for pos in order:
        target = wanted[pos]
        while i <= target:
            ok = cap.grab()
            if not ok:
                raise RuntimeError(f"{video}: ended at frame {i}, frame {target} needed")
            if i == target:
                ok, img = cap.retrieve()
                last = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            i += 1
        yield pos, last
    cap.release()


# ---------------------------------------------------------------------------- main
def import_behave(videos: Path, seq: str, calibs: Path, out: Path, fps: float = 15.0, start: float = 1.0,
                  duration: float | None = 10.0, width: int | None = 960, kinects=(0, 1, 2, 3)) -> dict:
    videos, calibs, out = Path(videos), Path(calibs), Path(out)
    date = seq.split("_")[0]
    kin = [load_kinect(calibs, date, k) for k in kinects]

    # 1. sync
    times = []
    for k in kinects:
        tf = videos / f"{seq}.{k}.time.json"
        if not tf.exists():
            raise FileNotFoundError(f"{tf} missing (from date..._time.tar)")
        times.append(np.asarray(json.loads(tf.read_text())["color"], float) / 1e6)
    idx, out_t = sync_indices(times, fps, start, duration)
    if len(idx) == 0:
        raise ValueError("no frames in the requested time window")

    # 2. frames: undistort (same K), resize
    cams = []
    for c, (k, kk) in enumerate(zip(kinects, kin)):
        W, H = kk["size"]
        s = (width / W) if width else 1.0
        K = kk["K"].copy()
        Ks = K.copy()
        Ks[0, 0] *= s; Ks[1, 1] *= s
        Ks[0, 2] = (K[0, 2] + 0.5) * s - 0.5
        Ks[1, 2] = (K[1, 2] + 0.5) * s - 0.5
        size = (int(round(W * s)), int(round(H * s)))
        maps = cv2.initUndistortRectifyMap(K, kk["dist"], None, K, (W, H), cv2.CV_32FC1)
        name = f"cam_{c:02d}"
        for pos, img in read_frames(videos / f"{seq}.{k}.color.mp4", idx[:, c]):
            if img.shape[1] != W or img.shape[0] != H:
                raise ValueError(f"Kinect {k}: video is {img.shape[1]}x{img.shape[0]}, calibration says {W}x{H}")
            img = cv2.remap(img, maps[0], maps[1], cv2.INTER_LINEAR)
            if s != 1.0:
                img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
            write_rgb(out / "frames" / name / f"frame_{pos:05d}.png", img)
        # BEHAVE world -> camera: X_k = R_kw^T (X_w - t_kw)
        R = kk["R_kw"].T
        t = -R @ kk["t_kw"]
        cams.append(Camera(name, size[0], size[1], Ks, R, t, np.zeros(5), {"behave_kinect": k}))

    # 3. floor at y = 0, y up
    up_prior = -np.mean([kk["R_kw"][:, 1] for kk in kin], 0)    # Kinect image y points down
    pts = background_points(calibs, date, kin)
    # the floor is below the cameras: on real BEHAVE data the largest horizontal plane is the ceiling
    n, d, frac, rms = fit_floor(pts, up_prior, below=np.stack([kk["t_kw"] for kk in kin]))
    centres = np.stack([c.center for c in cams])
    Rw, o = floor_frame(n, d, centres)
    for c in cams:
        c.t = c.t + c.R @ o
        c.R = c.R @ Rw.T
    save_cameras(out / "calib" / "cameras.json", cams)
    report = dict(source="BEHAVE", sequence=seq, fps=fps, frames=int(len(idx)), start_s=start,
                  duration_s=float(len(idx) / fps), width=cams[0].width, height=cams[0].height,
                  floor=dict(inlier_fraction=round(frac, 3), inlier_rms_mm=round(1000 * rms, 1)),
                  camera_heights_m=[round(float(c.center[1]), 3) for c in cams],
                  camera_tilt_down_deg=[round(float(np.degrees(np.arcsin(-c.R[2] @ [0, 1, 0]))), 1) for c in cams])
    (out / "sync.json").write_text(json.dumps(dict(fps=fps, source="BEHAVE", sequence=seq,
                                                   times_s=[round(float(x), 4) for x in out_t]), indent=2))
    (out / "import_report.json").write_text(json.dumps(report, indent=2))
    return report
