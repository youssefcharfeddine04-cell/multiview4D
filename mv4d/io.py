"""
Reading and writing the capture folder (layout in PLAN.md, section 3.1).

Every stage receives a `Capture` object and reads/writes files through it, so
folder names are defined in exactly one place.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .cameras import Camera, load_cameras, save_cameras


class Capture:
    """One recording session: 4 videos of one take plus calibration clips."""

    def __init__(self, root: str | Path):
        self.root = Path(root)

    # ----------------------------------------------------------- folders
    def path(self, *parts) -> Path:
        return self.root.joinpath(*parts)

    @property
    def raw_dir(self) -> Path: return self.path("raw")
    @property
    def board_dir(self) -> Path: return self.path("board")
    @property
    def lens_dir(self) -> Path: return self.path("lens")
    @property
    def empty_dir(self) -> Path: return self.path("empty")
    @property
    def calib_dir(self) -> Path: return self.path("calib")
    @property
    def masks_dir(self) -> Path: return self.path("masks")
    @property
    def depth_dir(self) -> Path: return self.path("depth")
    @property
    def measure_dir(self) -> Path: return self.path("measure")
    @property
    def template_dir(self) -> Path: return self.path("template")
    @property
    def track_dir(self) -> Path: return self.path("track")
    @property
    def appearance_dir(self) -> Path: return self.path("appearance")
    @property
    def export_dir(self) -> Path: return self.path("export")
    @property
    def eval_dir(self) -> Path: return self.path("eval")

    @property
    def frames_dir(self) -> Path:
        """Undistorted frames if calibration produced them, otherwise the synced frames."""
        ud = self.path("frames_ud")
        return ud if ud.exists() else self.path("frames")

    # ----------------------------------------------------------- cameras
    @property
    def cameras_path(self) -> Path:
        """Pinhole cameras matching `frames_dir` (undistorted version when it exists)."""
        ud = self.calib_dir / "cameras_ud.json"
        return ud if ud.exists() else self.calib_dir / "cameras.json"

    def cameras(self) -> list[Camera]:
        return load_cameras(self.cameras_path)

    def save_cameras(self, cams: list[Camera], name: str = "cameras.json") -> None:
        save_cameras(self.calib_dir / name, cams)

    # ----------------------------------------------------------- frames & masks
    def camera_names(self) -> list[str]:
        return sorted(p.name for p in self.frames_dir.glob("cam_*") if p.is_dir())

    def num_frames(self) -> int:
        names = self.camera_names()
        return min(len(list((self.frames_dir / n).glob("frame_*.png"))) for n in names)

    def frame_path(self, cam: str, i: int) -> Path:
        return self.frames_dir / cam / f"frame_{i:05d}.png"

    def mask_path(self, cam: str, i: int) -> Path:
        return self.masks_dir / cam / f"frame_{i:05d}.png"

    def read_frame(self, cam: str, i: int) -> np.ndarray:
        """RGB uint8 image (H, W, 3)."""
        return read_rgb(self.frame_path(cam, i))

    def read_mask(self, cam: str, i: int) -> np.ndarray:
        """Boolean mask (H, W), True = object."""
        m = cv2.imread(str(self.mask_path(cam, i)), cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise FileNotFoundError(self.mask_path(cam, i))
        return m > 127

    def read_masks(self, i: int) -> list[np.ndarray]:
        return [self.read_mask(c, i) for c in self.camera_names()]

    # ----------------------------------------------------------- reports
    def write_report(self, stage_dir: Path, data: dict) -> None:
        stage_dir.mkdir(parents=True, exist_ok=True)
        (stage_dir / "report.json").write_text(json.dumps(data, indent=2, default=_json_default))

    def read_report(self, stage_dir: Path) -> dict:
        p = stage_dir / "report.json"
        return json.loads(p.read_text()) if p.exists() else {}


# ---------------------------------------------------------------- image helpers
def read_rgb(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def write_rgb(path: Path, img: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2BGR))


def write_mask(path: Path, mask: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), (mask > 0).astype(np.uint8) * 255)


# ---------------------------------------------------------------- mesh helpers
def save_mesh(path: Path, verts: np.ndarray, faces: np.ndarray, colors: np.ndarray | None = None) -> None:
    """Save a triangle mesh as PLY/OBJ/GLB (format from the extension)."""
    import trimesh
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    m = trimesh.Trimesh(verts, faces, vertex_colors=colors, process=False)
    m.export(str(path))


def load_mesh(path: Path) -> tuple[np.ndarray, np.ndarray]:
    import trimesh
    m = trimesh.load(str(path), process=False, force="mesh")
    return np.asarray(m.vertices, float), np.asarray(m.faces, np.int64)


def save_points(path: Path, pts: np.ndarray, colors: np.ndarray | None = None) -> None:
    """Save a point cloud as an ASCII PLY (opens in MeshLab / CloudCompare)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    has_c = colors is not None
    with open(path, "w") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(pts)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        if has_c:
            f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        if has_c:
            data = np.hstack([pts, np.asarray(colors)[:, :3]])
            np.savetxt(f, data, fmt="%.5f %.5f %.5f %d %d %d")
        else:
            np.savetxt(f, pts, fmt="%.5f")


def load_points(path: Path) -> np.ndarray:
    """Read the xyz columns of an ASCII PLY written by `save_points`."""
    lines = Path(path).read_text().splitlines()
    start = lines.index("end_header") + 1
    if start >= len(lines):
        return np.zeros((0, 3))
    return np.loadtxt(lines[start:], ndmin=2)[:, :3]


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))
