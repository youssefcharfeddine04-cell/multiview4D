#!/usr/bin/env python3
"""
Week 1-2 exercise: triangulation from two views, the core idea behind COLMAP.
Part 1 runs on synthetic cameras (no data needed) so you can see the math.
Part 2 (optional): pass two photos of a static scene to match SIFT features,
recover the relative pose and triangulate a point cloud.

Intrinsics: use intrinsics.json from checkerboard_calib.py if you have it.
Without it, K is estimated from the photo's EXIF (35 mm-equivalent focal length),
or from a typical phone main camera (26 mm equivalent) if EXIF is missing.

Usage:
  python scripts/triangulate_demo.py
  python scripts/triangulate_demo.py --img1 a.jpg --img2 b.jpg                       # estimated K
  python scripts/triangulate_demo.py --img1 a.jpg --img2 b.jpg --intrinsics intrinsics.json
"""
import argparse, json
import cv2, numpy as np


def projection(K, R, t):
    return K @ np.hstack([R, t.reshape(3, 1)])          # P = K [R | t]


def synthetic():
    K = np.array([[800, 0, 320], [0, 800, 240], [0, 0, 1.0]])
    R1, t1 = np.eye(3), np.zeros(3)
    ang = np.deg2rad(20)                                   # camera 2 rotated 20° around Y, shifted right
    R2 = np.array([[np.cos(ang), 0, -np.sin(ang)], [0, 1, 0], [np.sin(ang), 0, np.cos(ang)]])
    t2 = np.array([-0.5, 0, 0.1])
    X = np.random.default_rng(0).uniform([-1, -1, 4], [1, 1, 6], (20, 3))   # 3D points in front
    P1, P2 = projection(K, R1, t1), projection(K, R2, t2)
    Xh = np.hstack([X, np.ones((20, 1))]).T
    x1 = P1 @ Xh; x1 = x1[:2] / x1[2]                      # pixel coords (homogeneous -> 2D)
    x2 = P2 @ Xh; x2 = x2[:2] / x2[2]
    x1 += np.random.default_rng(1).normal(0, 0.5, x1.shape)   # half-pixel noise
    Xr = cv2.triangulatePoints(P1, P2, x1, x2); Xr = (Xr[:3] / Xr[3]).T
    err = np.linalg.norm(Xr - X, axis=1)
    print(f"synthetic: mean 3D error {err.mean()*1000:.1f} mm over {len(X)} points")


def estimate_K(img_path, width, height):
    """Approximate K from EXIF. fx = f_35mm / 36 mm * image width (landscape)."""
    f35 = None
    try:
        from PIL import Image
        exif = Image.open(img_path).getexif()
        f35 = exif.get_ifd(0x8769).get(0xA405)       # FocalLengthIn35mmFilm
    except Exception:
        pass
    src = "EXIF" if f35 else "default 26 mm phone lens"
    f35 = float(f35 or 26)
    fx = f35 / 36.0 * max(width, height)
    print(f"estimated K from {src}: f35={f35:.0f} mm -> fx = fy = {fx:.0f} px, centre = image centre")
    return np.array([[fx, 0, width / 2], [0, fx, height / 2], [0, 0, 1.0]])


def load_gray(path, max_side):
    img = cv2.imread(path, 0)
    if img is None:
        raise SystemExit(f"could not read {path}")
    s = min(1.0, max_side / max(img.shape))
    if s < 1.0:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return img, s


def real(img1, img2, K, max_side=1600):
    a, s = load_gray(img1, max_side); b, _ = load_gray(img2, max_side)
    h, w = a.shape
    if K is None:
        K = estimate_K(img1, w / s, h / s)
    K = K.copy(); K[:2] *= s                             # intrinsics scale with the image
    print(f"working at {w}x{h} px (scale {s:.2f})")
    sift = cv2.SIFT_create()
    k1, d1 = sift.detectAndCompute(a, None); k2, d2 = sift.detectAndCompute(b, None)
    m = cv2.BFMatcher().knnMatch(d1, d2, k=2)
    good = [x for x, y in m if x.distance < 0.75 * y.distance]          # Lowe ratio test
    p1 = np.float32([k1[g.queryIdx].pt for g in good]); p2 = np.float32([k2[g.trainIdx].pt for g in good])
    E, mask = cv2.findEssentialMat(p1, p2, K, cv2.RANSAC, 0.999, 1.0)
    _, R, t, mask = cv2.recoverPose(E, p1, p2, K, mask=mask)
    inl = mask.ravel() > 0
    ang = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    C = (-R.T @ t).ravel()                                 # camera 2 centre, in camera 1 coordinates
    print(f"camera 2 rotated {ang:.1f} deg; moved towards {np.round(C, 2)} (x right, y down, z forward, unit length)")
    vis = cv2.drawMatches(a, k1, b, k2, [g for g, k in zip(good, inl) if k][:80], None,
                          flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    cv2.imwrite("matches.jpg", vis); print("saved matches.jpg (80 inlier matches drawn)")
    X = cv2.triangulatePoints(projection(K, np.eye(3), np.zeros(3)), projection(K, R, t.ravel()),
                              p1[inl].T, p2[inl].T)
    X = (X[:3] / X[3]).T
    print(f"{len(good)} matches, {inl.sum()} inliers, {len(X)} points triangulated (scale is arbitrary)")
    with open("points.ply", "w") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(X)}\nproperty float x\nproperty float y\nproperty float z\nend_header\n")
        np.savetxt(f, X)
    print("saved points.ply (open with MeshLab or CloudCompare)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--img1"); p.add_argument("--img2"); p.add_argument("--intrinsics")
    p.add_argument("--max-side", type=int, default=1600, help="downscale photos for speed")
    a = p.parse_args()
    synthetic()
    if a.img1 and a.img2:
        K = np.array(json.load(open(a.intrinsics))["K"]) if a.intrinsics else None
        real(a.img1, a.img2, K, a.max_side)
