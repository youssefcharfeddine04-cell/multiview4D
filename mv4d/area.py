"""
The capture area: the square between the 4 cameras, the only part of the scene
that is reconstructed.

Why: inside it, everything is seen by all 4 phones from different sides, so it
can be measured. Behind a camera, a wall or a person is seen by one or two phones
from one direction only: any 3D model of it would be a stretched guess. So the
pipeline keeps what lies INSIDE a 3D box standing on the floor:

    floor polygon : the camera positions projected on the floor (y = 0), moved
                    `margin` metres towards the centre (to leave the tripods out)
    height        : from the floor up to `height` metres

Everything outside is ignored, even if it shows in the images: walls, the
opposite camera and its tripod, people standing around.

Saved as area.json at the capture root. A preview image per camera
(area/preview_cam_XX.jpg) draws the box on the rest frame, to check it.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .cameras import Camera


@dataclass
class CaptureArea:
    polygon: np.ndarray        # (n, 2) floor corners (x, z), counter-clockwise, convex
    height: float = 2.0

    # ------------------------------------------------------------------ build
    @staticmethod
    def from_cameras(cams: list[Camera], margin: float = 0.4, height: float = 2.0) -> "CaptureArea":
        """Polygon of the cameras' floor positions, shrunk towards its centre by `margin` metres."""
        P = np.array([[c.center[0], c.center[2]] for c in cams], float)
        c0 = P.mean(0)
        P = P[np.argsort(np.arctan2(P[:, 1] - c0[1], P[:, 0] - c0[0]))]     # order around the centre
        d = P - c0
        r = np.linalg.norm(d, axis=1, keepdims=True)
        P = c0 + d * np.clip((r - margin) / r, 0.05, 1)
        return CaptureArea(P, float(height))

    # ------------------------------------------------------------------ tests
    def inside_polygon(self, xz: np.ndarray) -> np.ndarray:
        """True for floor points (x, z) inside the polygon (convex, either orientation)."""
        P, Q = self.polygon, np.roll(self.polygon, -1, 0)
        cross = [(q[0] - p[0]) * (xz[:, 1] - p[1]) - (q[1] - p[1]) * (xz[:, 0] - p[0]) for p, q in zip(P, Q)]
        cross = np.stack(cross, 1)
        return np.all(cross >= 0, 1) | np.all(cross <= 0, 1)

    def contains(self, X: np.ndarray, floor_eps: float = -0.02) -> np.ndarray:
        """True for 3D points inside the box (above y = floor_eps, below the height)."""
        X = np.atleast_2d(X)
        return self.inside_polygon(X[:, [0, 2]]) & (X[:, 1] >= floor_eps) & (X[:, 1] <= self.height)

    def box(self) -> tuple[np.ndarray, np.ndarray]:
        """Axis-aligned bounds (lo, hi) of the area."""
        lo = np.array([self.polygon[:, 0].min(), 0.0, self.polygon[:, 1].min()])
        hi = np.array([self.polygon[:, 0].max(), self.height, self.polygon[:, 1].max()])
        return lo, hi

    def floor_mask(self, cam: Camera) -> np.ndarray:
        """Pixels whose ray meets the floor INSIDE the area (they see the area's floor,
        or something standing on it)."""
        H, W = cam.height, cam.width
        v, u = np.mgrid[0:H, 0:W]
        d = cam.pixel_rays(np.stack([u.ravel(), v.ravel()], -1).astype(float))
        C = cam.center
        s = -C[1] / np.where(np.abs(d[:, 1]) < 1e-9, 1e-9, d[:, 1])
        X = C + s[:, None] * d
        return ((s > 0) & self.inside_polygon(X[:, [0, 2]])).reshape(H, W)

    # ------------------------------------------------------------------ io
    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps({"polygon": self.polygon.tolist(), "height": self.height}, indent=2))

    @staticmethod
    def load(path: Path) -> "CaptureArea":
        d = json.loads(Path(path).read_text())
        return CaptureArea(np.array(d["polygon"], float), float(d["height"]))

    @staticmethod
    def of(capture, margin: float = 0.4, height: float = 2.0) -> "CaptureArea":
        """The capture's area (area.json), made from the cameras with default sizes if missing."""
        p = capture.root / "area.json"
        if p.exists():
            return CaptureArea.load(p)
        a = CaptureArea.from_cameras(capture.cameras(), margin, height)
        a.save(p)
        return a

    # ------------------------------------------------------------------ preview
    def draw(self, cam: Camera, img: np.ndarray, color=(255, 200, 0)) -> np.ndarray:
        """Draw the box (floor polygon, top polygon, vertical edges) on an image."""
        out = img.copy()
        n = len(self.polygon)
        bottom = np.c_[self.polygon[:, 0], np.zeros(n), self.polygon[:, 1]]
        top = bottom + [0, self.height, 0]

        def seg(a, b, steps=40):
            pts = a + np.linspace(0, 1, steps)[:, None] * (b - a)
            uv, z = cam.project(pts)
            ok = z > 0.05
            for i in range(steps - 1):
                if ok[i] and ok[i + 1]:
                    cv2.line(out, tuple(np.round(uv[i]).astype(int)), tuple(np.round(uv[i + 1]).astype(int)),
                             color, 2, cv2.LINE_AA)
        for i in range(n):
            seg(bottom[i], bottom[(i + 1) % n])
            seg(top[i], top[(i + 1) % n])
            seg(bottom[i], top[i])
        return out


def write_previews(capture, area: CaptureArea, frame: int = 0) -> list[Path]:
    """area/preview_cam_XX.jpg: the box drawn on each camera's image, to check it."""
    from .io import write_rgb
    out = []
    for c in capture.cameras():
        p = capture.path("area", f"preview_{c.name}.jpg")
        write_rgb(p, area.draw(c, capture.read_frame(c.name, frame)))
        out.append(p)
    return out
