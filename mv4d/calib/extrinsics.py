"""
M3b - Camera poses (extrinsics) from the board lying on the floor, and the full
calibration stage.

For each phone, solvePnP finds the board's pose in that camera:
    x_cam = R_b @ X_board + t_b
Since every phone sees the SAME board, converting each pose to the board-based
world frame (mv4d.calib.board) puts all 4 cameras in one common frame, in metres.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..cameras import Camera, rotation_y
from ..io import Capture, read_rgb
from ..sync import clip_frames
from .board import PRESETS, BoardSpec, board_pose_to_camera, detect
from .intrinsics import calibrate_full, focal_from_views


def board_pose(spec: BoardSpec, images: list[np.ndarray], K: np.ndarray, dist: np.ndarray):
    """Pose of the board in one (static) camera, using the corners of all given frames.

    Returns R_b, t_b, reprojection error (px), number of corners.
    """
    obj, img = [], []
    for im in images:
        det = detect(spec, im)
        if det is not None:
            obj.append(det[0]); img.append(det[1])
    if not obj:
        raise RuntimeError("board not detected")
    obj, img = np.concatenate(obj), np.concatenate(img)
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        raise RuntimeError("solvePnP failed")
    rvec, tvec = cv2.solvePnPRefineLM(obj, img, K, dist, rvec, tvec)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    err = float(np.sqrt(((proj.reshape(-1, 2) - img) ** 2).sum(1).mean()))
    return cv2.Rodrigues(rvec)[0], tvec.ravel(), err, len(obj)


def align_first_camera_to_z(cams: list[Camera]) -> list[Camera]:
    """Turn the world about Y (up) so that camera 0 stands on the +Z side. Only cosmetic."""
    c = cams[0].center
    yaw = np.degrees(np.arctan2(c[0], c[2]))           # azimuth of camera 0
    Ry = rotation_y(-yaw)                              # X' = Ry X  puts camera 0 at azimuth 0
    out = []
    for cam in cams:
        out.append(Camera(cam.name, cam.width, cam.height, cam.K, cam.R @ Ry.T, cam.t.copy(),
                          cam.dist, dict(cam.extra)))
    return out


def calibrate_capture(capture: Capture, board: str = "a4", align: bool = True,
                      undistort: bool = True, same_model: bool = True) -> dict:
    """Full M3 stage: intrinsics (lens clip or floor board) + extrinsics (floor board).

    Reads  board/cam_XX.mp4 (or board/cam_XX/*.png) and optionally lens/cam_XX.mp4.
    Writes calib/cameras.json (+ cameras_ud.json and frames_ud/ when distortion is present).

    same_model: the 4 phones are the same model. Without lens clips, the 4 floor views
    then share ONE focal length, which is much better determined than 4 separate ones.
    """
    spec = PRESETS[board] if isinstance(board, str) else board
    cam_names = sorted({p.stem for p in capture.board_dir.glob("cam_*")})
    if not cam_names:
        raise FileNotFoundError(f"no board clips in {capture.board_dir}")
    board_imgs = {n: [read_rgb(p) for p in clip_frames(capture.board_dir, n)] for n in cam_names}
    lens_imgs = {n: ([read_rgb(p) for p in clip_frames(capture.lens_dir, n, n=40, every_s=0.5)]
                     if capture.lens_dir.exists() else []) for n in cam_names}
    shared = None
    if same_model and not any(len(v) >= 5 for v in lens_imgs.values()):
        h, w = board_imgs[cam_names[0]][0].shape[:2]
        # one representative frame per camera = 4 views of the board from 4 directions
        shared = focal_from_views(spec, [board_imgs[n][0] for n in cam_names], (w, h))

    cams, report = [], {"board": spec.__dict__, "cameras": {}}
    for name in cam_names:
        h, w = board_imgs[name][0].shape[:2]
        if len(lens_imgs[name]) >= 5:
            K, dist, rms_k, n_views = calibrate_full(spec, lens_imgs[name], (w, h))
            how = f"lens clip ({n_views} views)"
        elif shared is not None:
            K, dist, rms_k = shared
            how = "floor board, focal length shared by all cameras (no distortion)"
        else:
            K, dist, rms_k = focal_from_views(spec, board_imgs[name], (w, h))
            how = "floor board only (focal length, no distortion)"
        board_imgs_cam = board_imgs[name]
        R_b, t_b, err, n = board_pose(spec, board_imgs_cam, K, dist)
        R, t = board_pose_to_camera(spec, R_b, t_b)
        cam = Camera(name, w, h, K, R, t, np.asarray(dist, float),
                     {"reproj_error_px": err, "intrinsics_from": how})
        cams.append(cam)
        report["cameras"][name] = dict(intrinsics_from=how, intrinsics_rms_px=rms_k,
                                       pose_reproj_error_px=err, corners=n)
    if align:
        cams = align_first_camera_to_z(cams)
    for cam in cams:
        c = cam.center
        report["cameras"][cam.name].update(
            azimuth_deg=float(np.degrees(np.arctan2(c[0], c[2]))),
            height_m=float(c[1]), distance_m=float(np.hypot(c[0], c[2])),
            look_down_deg=float(np.degrees(np.arcsin(-cam.R[2] @ np.array([0, 1, 0])))))
    capture.save_cameras(cams, "cameras.json")
    if undistort and any(np.abs(c.dist).max() > 1e-3 for c in cams):   # ignore negligible distortion
        report["undistorted"] = undistort_frames(capture, cams)
    capture.write_report(capture.calib_dir, report)
    return report


def undistort_frames(capture: Capture, cams: list[Camera]) -> int:
    """Remove lens distortion once from every frame -> frames_ud/ + cameras_ud.json."""
    src = capture.path("frames")
    n = 0
    ud_cams = []
    for cam in cams:
        maps = cv2.initUndistortRectifyMap(cam.K, cam.dist, None, cam.K, (cam.width, cam.height), cv2.CV_32FC1)
        out = capture.path("frames_ud", cam.name)
        out.mkdir(parents=True, exist_ok=True)
        for f in sorted((src / cam.name).glob("frame_*.png")):
            img = cv2.imread(str(f))
            cv2.imwrite(str(out / f.name), cv2.remap(img, maps[0], maps[1], cv2.INTER_LINEAR))
            n += 1
        ud_cams.append(Camera(cam.name, cam.width, cam.height, cam.K, cam.R, cam.t, np.zeros(5), dict(cam.extra)))
    capture.save_cameras(ud_cams, "cameras_ud.json")
    return n
