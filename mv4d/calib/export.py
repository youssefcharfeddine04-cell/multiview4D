"""
M3c - Write the cameras in the formats other tools expect.

| Tool                        | Format                                   | Convention                      |
|-----------------------------|------------------------------------------|---------------------------------|
| COLMAP, 4C4D, 4DGaussians   | sparse/0/cameras.txt + images.txt        | world->camera (same as ours)    |
| nerfstudio / gsplat         | transforms.json                          | camera->world, OpenGL axes      |
| EasyMocap                   | intri.yml + extri.yml (OpenCV storage)   | world->camera (same as ours)    |
| Blender                     | a Python script creating camera objects  | camera->world, Blender axes     |

Check each tool's README for its current expectations; these writers follow the
documented formats at the time of writing.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from ..cameras import Camera


def rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> quaternion (w, x, y, z), COLMAP's order."""
    tr = np.trace(R)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = np.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k]) * 2
        q = np.zeros(4)
        q[0] = (R[k, j] - R[j, k]) / s
        q[i + 1] = 0.25 * s
        q[j + 1] = (R[j, i] + R[i, j]) / s
        q[k + 1] = (R[k, i] + R[i, k]) / s
    q = np.asarray(q, float)
    return q / np.linalg.norm(q) * (1 if q[0] >= 0 else -1)


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def write_colmap(cams: list[Camera], out_dir: Path, image_names: list[str] | None = None,
                 points: np.ndarray | None = None) -> Path:
    """COLMAP text model (PINHOLE cameras, undistorted images)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    names = image_names or [f"{c.name}.png" for c in cams]
    with open(out_dir / "cameras.txt", "w") as f:
        f.write("# CAMERA_ID MODEL WIDTH HEIGHT PARAMS[]\n")
        for i, c in enumerate(cams, 1):
            fx, fy, cx, cy = c.K[0, 0], c.K[1, 1], c.K[0, 2], c.K[1, 2]
            f.write(f"{i} PINHOLE {c.width} {c.height} {fx:.6f} {fy:.6f} {cx:.6f} {cy:.6f}\n")
    with open(out_dir / "images.txt", "w") as f:
        f.write("# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME\n# POINTS2D[] (empty)\n")
        for i, (c, n) in enumerate(zip(cams, names), 1):
            q = rotmat_to_quat(c.R)
            f.write(f"{i} {' '.join(f'{v:.9f}' for v in q)} {' '.join(f'{v:.9f}' for v in c.t)} {i} {n}\n\n")
    with open(out_dir / "points3D.txt", "w") as f:
        f.write("# POINT3D_ID X Y Z R G B ERROR TRACK[]\n")
        if points is not None:
            for i, p in enumerate(points, 1):
                f.write(f"{i} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} 128 128 128 0\n")
    return out_dir


def read_colmap(out_dir: Path) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Read back (K, R, t) per image from our COLMAP text files (used for round-trip tests)."""
    out_dir = Path(out_dir)
    Ks = {}
    for line in (out_dir / "cameras.txt").read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        p = line.split()
        fx, fy, cx, cy = map(float, p[4:8])
        Ks[int(p[0])] = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    res = []
    for line in (out_dir / "images.txt").read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        p = line.split()
        q, t = np.array(p[1:5], float), np.array(p[5:8], float)
        res.append((Ks[int(p[8])], quat_to_rotmat(q), t))
    return res


def write_nerfstudio(cams: list[Camera], path: Path, image_paths: list[str]) -> Path:
    """nerfstudio transforms.json: camera-to-world matrices in OpenGL axes (x right, y up, z back)."""
    frames = []
    flip = np.diag([1.0, -1.0, -1.0])                    # OpenCV -> OpenGL camera axes
    for c, img in zip(cams, image_paths):
        c2w = np.eye(4)
        c2w[:3, :3] = c.R.T @ flip
        c2w[:3, 3] = c.center
        frames.append(dict(file_path=img, transform_matrix=c2w.tolist(),
                           fl_x=c.K[0, 0], fl_y=c.K[1, 1], cx=c.K[0, 2], cy=c.K[1, 2],
                           w=c.width, h=c.height))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(camera_model="OPENCV", frames=frames), indent=2))
    return path


def write_easymocap(cams: list[Camera], out_dir: Path) -> Path:
    """EasyMocap intri.yml / extri.yml (OpenCV FileStorage). Camera names = folder names."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    names = [c.name for c in cams]
    fi = cv2.FileStorage(str(out_dir / "intri.yml"), cv2.FILE_STORAGE_WRITE)
    fe = cv2.FileStorage(str(out_dir / "extri.yml"), cv2.FILE_STORAGE_WRITE)
    for fs in (fi, fe):
        fs.startWriteStruct("names", cv2.FileNode_SEQ)
        for n in names:
            fs.write("", n)
        fs.endWriteStruct()
    for c in cams:
        fi.write(f"K_{c.name}", c.K)
        fi.write(f"dist_{c.name}", c.dist.reshape(1, -1))
        fe.write(f"R_{c.name}", cv2.Rodrigues(c.R)[0])
        fe.write(f"Rot_{c.name}", c.R)
        fe.write(f"T_{c.name}", c.t.reshape(3, 1))
    fi.release(); fe.release()
    return out_dir


def write_blender_script(cams: list[Camera], path: Path) -> Path:
    """A script to run inside Blender (Scripting tab) that creates the 4 cameras.

    Our world is Y-up; Blender is Z-up, so we map (X, Y, Z) -> (X, -Z, Y).
    """
    W2B = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])
    flip = np.diag([1.0, -1.0, -1.0])
    lines = ["import bpy, mathutils", "scene = bpy.context.scene"]
    for c in cams:
        c2w = W2B @ c.R.T @ flip                         # camera axes in Blender world
        loc = W2B @ c.center
        sensor = 36.0
        lens = c.K[0, 0] / c.width * sensor
        lines += [
            f"cam = bpy.data.cameras.new('{c.name}'); cam.lens = {lens:.4f}; cam.sensor_width = {sensor}",
            f"obj = bpy.data.objects.new('{c.name}', cam); scene.collection.objects.link(obj)",
            f"obj.matrix_world = mathutils.Matrix(({tuple(map(tuple, np.round(np.c_[c2w, loc], 6)))[0]},"
            f" {tuple(map(tuple, np.round(np.c_[c2w, loc], 6)))[1]}, {tuple(map(tuple, np.round(np.c_[c2w, loc], 6)))[2]},"
            " (0, 0, 0, 1)))",
        ]
    lines.append(f"scene.render.resolution_x = {cams[0].width}; scene.render.resolution_y = {cams[0].height}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


def export_all(cams: list[Camera], out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    write_colmap(cams, out_dir / "colmap" / "sparse" / "0")
    write_nerfstudio(cams, out_dir / "nerfstudio" / "transforms.json",
                     [f"images/{c.name}.png" for c in cams])
    write_easymocap(cams, out_dir / "easymocap")
    write_blender_script(cams, out_dir / "blender_cameras.py")
    return {"colmap": "colmap/sparse/0", "nerfstudio": "nerfstudio/transforms.json",
            "easymocap": "easymocap/", "blender": "blender_cameras.py"}
