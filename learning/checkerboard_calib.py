#!/usr/bin/env python3
"""
Week 1 exercise: calibrate ONE phone with a printed checkerboard (OpenCV).
Gives you the intrinsics K (focal length, principal point) and lens distortion,
so you understand what COLMAP will later estimate automatically.

Print a checkerboard (e.g. 9x6 inner corners, squares ~25 mm), tape it flat,
take ~20 photos from different angles with LOCKED focus, put them in a folder.

Usage: python scripts/checkerboard_calib.py --images calib_photos/ --cols 9 --rows 6 --square 0.025
"""
import argparse, glob, json
import cv2, numpy as np

p = argparse.ArgumentParser()
p.add_argument("--images", required=True)
p.add_argument("--cols", type=int, default=9, help="inner corners along width")
p.add_argument("--rows", type=int, default=6, help="inner corners along height")
p.add_argument("--square", type=float, default=0.025, help="square size in metres")
a = p.parse_args()

objp = np.zeros((a.rows * a.cols, 3), np.float32)
objp[:, :2] = np.mgrid[0:a.cols, 0:a.rows].T.reshape(-1, 2) * a.square
obj_pts, img_pts, size = [], [], None
crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)

for f in sorted(glob.glob(f"{a.images}/*")):
    img = cv2.imread(f)
    if img is None:
        continue
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); size = gray.shape[::-1]
    ok, corners = cv2.findChessboardCorners(gray, (a.cols, a.rows))
    print(("found " if ok else "MISSED"), f)
    if ok:
        obj_pts.append(objp)
        img_pts.append(cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit))

rms, K, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, size, None, None)
print(f"\nReprojection error (RMS px): {rms:.3f}   (< 1.0 is good)")
print("K =\n", np.round(K, 2)); print("distortion =", np.round(dist.ravel(), 4))
json.dump(dict(rms=rms, K=K.tolist(), dist=dist.ravel().tolist(), size=size),
          open("intrinsics.json", "w"), indent=2)
print("saved intrinsics.json")
