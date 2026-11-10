"""
Pinhole camera model shared by every stage of the pipeline.

Conventions (see PLAN.md, section 3.2)
--------------------------------------
World frame : right-handed, metres, origin at the calibration board centre, Y axis up.
Camera frame: OpenCV axes -> x right, y down, z forward (the viewing direction).

    x_cam = R @ X_world + t          (world -> camera, "extrinsics")
    pixel = K @ x_cam / z            (camera -> image, "intrinsics")
    camera centre in the world:  C = -R.T @ t

`R` is 3x3, `t` is (3,), `K` is 3x3. Lens distortion `dist` follows OpenCV's
(k1, k2, p1, p2, k3) order. After calibration the frames are undistorted once,
so every later stage can use the pure pinhole model with dist = 0.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Camera:
    name: str
    width: int
    height: int
    K: np.ndarray                    # (3, 3) intrinsics
    R: np.ndarray                    # (3, 3) world -> camera rotation
    t: np.ndarray                    # (3,)   world -> camera translation
    dist: np.ndarray = field(default_factory=lambda: np.zeros(5))
    extra: dict = field(default_factory=dict)   # e.g. reprojection error

    # ------------------------------------------------------------------ geometry
    @property
    def center(self) -> np.ndarray:
        """Camera position in world coordinates: C = -R^T t."""
        return -self.R.T @ self.t

    @property
    def P(self) -> np.ndarray:
        """3x4 projection matrix K [R | t]."""
        return self.K @ np.hstack([self.R, self.t[:, None]])

    def world_to_cam(self, X: np.ndarray) -> np.ndarray:
        """(N, 3) world points -> (N, 3) camera-frame points."""
        return X @ self.R.T + self.t

    def project(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project (N, 3) world points. Returns pixels (N, 2) and depths z (N,).

        Points behind the camera get z <= 0; callers must mask them out.
        """
        Xc = self.world_to_cam(X)
        z = Xc[:, 2]
        uv = (Xc @ self.K.T)[:, :2] / np.where(np.abs(z) < 1e-9, 1e-9, z)[:, None]
        return uv, z

    def pixel_rays(self, uv: np.ndarray) -> np.ndarray:
        """Unit ray directions in WORLD coordinates for (N, 2) pixels."""
        ones = np.ones((len(uv), 1))
        d_cam = np.hstack([uv, ones]) @ np.linalg.inv(self.K).T
        d_world = d_cam @ self.R               # R^T applied to row vectors
        return d_world / np.linalg.norm(d_world, axis=1, keepdims=True)

    def backproject(self, uv: np.ndarray, depth: np.ndarray) -> np.ndarray:
        """Pixels (N, 2) + depth along the optical axis z (N,) -> world points (N, 3)."""
        ones = np.ones((len(uv), 1))
        Xc = (np.hstack([uv, ones]) @ np.linalg.inv(self.K).T) * depth[:, None]
        return (Xc - self.t) @ self.R          # = R^T (Xc - t)

    def scaled(self, s: float) -> "Camera":
        """Same camera for an image resized by factor s (e.g. 0.5 for half size)."""
        K = self.K.copy()
        K[:2] *= s
        # keep the pixel-centre convention consistent when resizing
        K[0, 2] = (self.K[0, 2] + 0.5) * s - 0.5
        K[1, 2] = (self.K[1, 2] + 0.5) * s - 0.5
        return Camera(self.name, int(round(self.width * s)), int(round(self.height * s)),
                      K, self.R.copy(), self.t.copy(), self.dist.copy(), dict(self.extra))

    # ------------------------------------------------------------------ constructors
    @staticmethod
    def look_at(name: str, eye, target, width: int, height: int, focal: float,
                up=(0.0, 1.0, 0.0)) -> "Camera":
        """Build a camera at `eye` looking at `target` (world Y up, OpenCV camera axes)."""
        eye, target, up = (np.asarray(v, float) for v in (eye, target, up))
        z = target - eye
        z /= np.linalg.norm(z)                 # forward
        x = np.cross(z, up)                    # right  (forward x up)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)                     # down
        R = np.stack([x, y, z])                # rows = camera axes in world coords
        t = -R @ eye
        K = np.array([[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1.0]])
        return Camera(name, width, height, K, R, t)

    # ------------------------------------------------------------------ serialisation
    def to_dict(self) -> dict:
        d = dict(name=self.name, width=self.width, height=self.height,
                 K=self.K.tolist(), R=self.R.tolist(), t=self.t.tolist(),
                 dist=self.dist.tolist(), center=self.center.tolist())
        d.update(self.extra)
        return d

    @staticmethod
    def from_dict(d: dict) -> "Camera":
        known = {"name", "width", "height", "K", "R", "t", "dist", "center"}
        return Camera(d["name"], int(d["width"]), int(d["height"]),
                      np.asarray(d["K"], float), np.asarray(d["R"], float),
                      np.asarray(d["t"], float), np.asarray(d.get("dist", [0] * 5), float),
                      {k: v for k, v in d.items() if k not in known})


CONVENTION = "x_cam = R @ X_world + t; pixel = K @ x_cam / z; world Y up; metres"


def save_cameras(path: Path, cams: list[Camera]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"convention": CONVENTION,
                                "cameras": [c.to_dict() for c in cams]}, indent=2))


def load_cameras(path: Path) -> list[Camera]:
    data = json.loads(Path(path).read_text())
    return [Camera.from_dict(d) for d in data["cameras"]]


# ---------------------------------------------------------------------- rotations
def rotation_angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    """Angle (degrees) of the rotation that takes Ra to Rb."""
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def rodrigues(rvec: np.ndarray) -> np.ndarray:
    """Axis-angle (3,) -> rotation matrix (3, 3)."""
    theta = np.linalg.norm(rvec)
    if theta < 1e-12:
        return np.eye(3)
    k = rvec / theta
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(theta) * Kx + (1 - np.cos(theta)) * Kx @ Kx


def rotation_y(deg: float) -> np.ndarray:
    """Rotation about the world Y (up) axis."""
    a = np.radians(deg)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
