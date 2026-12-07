"""
The BEHAVE importer on a recording written in BEHAVE's file formats from a synthetic scene
(we cannot ship real BEHAVE data: its licence forbids redistribution).

The fake recording has what makes the real one tricky: a world that is Kinect 1's camera frame
(y down), lens distortion, cameras that start recording at different times, and an empty-scene
depth with walls-free floor and a stool. The importer must give back the true cameras up to the
freedom it has (a turn about the vertical axis and a shift along the floor) and clean frames.
"""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from mv4d.cameras import load_cameras
from mv4d.importers.behave import import_behave
from mv4d.io import Capture
from mv4d.measure.depth import floor_depth
from mv4d.render_cpu import rasterize
from tests.fakes import gt_static

DIST = np.array([0.08, -0.05, 0.001, -0.0015, 0.01, 0.0, 0.0, 0.0])     # k1 k2 p1 p2 k3 k4 k5 k6


def distort_image(img, K, dist, interp=cv2.INTER_LINEAR):
    """What a lens with `dist` would have recorded, from the pinhole image."""
    h, w = img.shape[:2]
    v, u = np.mgrid[0:h, 0:w]
    pts = np.stack([u.ravel(), v.ravel()], -1).astype(np.float64)[:, None]
    xy = cv2.undistortPoints(pts, K, dist).reshape(-1, 2)          # distorted pixel -> ideal ray
    mx = (K[0, 0] * xy[:, 0] + K[0, 2]).reshape(h, w).astype(np.float32)
    my = (K[1, 1] * xy[:, 1] + K[1, 2]).reshape(h, w).astype(np.float32)
    return cv2.remap(img, mx, my, interp, borderMode=cv2.BORDER_REPLICATE)


@pytest.fixture(scope="module")
def fake_behave(tmp_path_factory):
    from mv4d import pipeline as P
    root = tmp_path_factory.mktemp("behave")
    src = P.stage_synth(str(root / "scene"), "multi", frames=10, width=320, height=240, lens=False)
    cams = src.cameras()
    seq, date = "Date01_Sub01_boxsmall_hand", "Date01"
    videos, calibs = root / "video", root / "calibs"
    videos.mkdir()
    R1, t1 = cams[1].R, cams[1].t                     # BEHAVE world = Kinect 1's camera frame
    still = gt_static(src)
    for k, c in enumerate(cams):
        K = c.K
        cal = {"color": {"fx": K[0, 0], "fy": K[1, 1], "cx": K[0, 2], "cy": K[1, 2], "width": c.width,
                         "height": c.height, "opencv": [K[0, 2], K[1, 2], K[0, 0], K[1, 1], *DIST.tolist()]}}
        (calibs / "intrinsics" / str(k)).mkdir(parents=True)
        (calibs / "intrinsics" / str(k) / "calibration.json").write_text(json.dumps(cal))
        R_kw = R1 @ c.R.T                              # Kinect k -> BEHAVE world
        t_kw = t1 - R1 @ c.R.T @ c.t
        (calibs / date / "config" / str(k)).mkdir(parents=True)
        (calibs / date / "config" / str(k) / "config.json").write_text(
            json.dumps({"rotation": R_kw.ravel().tolist(), "translation": t_kw.tolist()}))
        # empty-scene depth (mm), registered to the distorted colour image
        d = floor_depth(c)
        for st in still:
            d = np.fmin(d, rasterize(c, st["verts"], st["faces"]).depth)
        d = np.where(np.isfinite(d), d * 1000, 0).astype(np.float32)
        d = distort_image(d, K, DIST, cv2.INTER_NEAREST).astype(np.uint16)
        (calibs / date / "background" / "t0000.000").mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(calibs / date / "background" / "t0000.000" / f"k{k}.depth.png"), d)
        # colour video: 2 extra frames for camera k at the start, so the cameras start at different times
        lead = k % 3
        frames = [src.read_frame(c.name, 0)] * lead + [src.read_frame(c.name, i) for i in range(src.num_frames())]
        wr = cv2.VideoWriter(str(videos / f"{seq}.{k}.color.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30,
                             (c.width, c.height))
        for f in frames:
            wr.write(cv2.cvtColor(distort_image(f, K, DIST), cv2.COLOR_RGB2BGR))
        wr.release()
        times = (1_000_000 + (np.arange(len(frames)) - lead) * 33_333 + 150 * k).tolist()   # microseconds
        (videos / f"{seq}.{k}.time.json").write_text(json.dumps({"color": times}))
    return src, videos, calibs, seq, root


def test_behave_import_recovers_cameras_floor_and_frames(fake_behave):
    src, videos, calibs, seq, root = fake_behave
    rep = import_behave(videos, seq, calibs, root / "imported", fps=30, start=0.0, duration=None, width=None)
    cap = Capture(root / "imported")
    gt, est = src.cameras(), load_cameras(cap.root / "calib" / "cameras.json")
    assert rep["frames"] == src.num_frames() and cap.num_frames() == src.num_frames()
    assert rep["floor"]["inlier_rms_mm"] < 5
    # floor at y = 0: same camera heights; same distances between cameras; same tilt
    for g, e in zip(gt, est):
        assert abs(g.center[1] - e.center[1]) < 0.01
        assert abs(np.degrees(np.arccos(np.clip(g.R[2] @ [0, 1, 0], -1, 1)))
                   - np.degrees(np.arccos(np.clip(e.R[2] @ [0, 1, 0], -1, 1)))) < 0.5
    G, E = np.stack([c.center for c in gt]), np.stack([c.center for c in est])
    assert np.abs(np.linalg.norm(G[:, None] - G[None], axis=2) - np.linalg.norm(E[:, None] - E[None], axis=2)).max() < 0.01
    # the same world up to a turn about y and a shift: one rigid transform maps every camera
    from mv4d.geometry import kabsch
    Rt, tt, _ = kabsch(E, G)
    for g, e in zip(gt, est):
        assert np.degrees(np.arccos(np.clip((np.trace((g.R @ Rt) @ e.R.T) - 1) / 2, -1, 1))) < 0.5
    # synced and undistorted frames match the clean renders (video compression aside)
    for name in cap.camera_names():
        for i in (0, src.num_frames() - 1):
            a = cap.read_frame(name, i).astype(float)[20:-20, 20:-20]
            b = src.read_frame(name, i).astype(float)[20:-20, 20:-20]
            psnr = 10 * np.log10(255 ** 2 / np.mean((a - b) ** 2))
            assert psnr > 24, (name, i, psnr)
