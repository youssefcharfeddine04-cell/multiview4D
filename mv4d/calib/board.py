"""
ChArUco calibration board: definition, printable PDF, detection, board -> world frame.

A ChArUco board is a checkerboard with an ArUco marker in every white square.
The markers make each corner identifiable, so the board is found even when it
is partly hidden or seen at a steep angle, and every phone gets its pose
relative to the same physical object. That is how 4 phones 90 degrees apart
are calibrated without needing to see the same background.

Board coordinates (OpenCV): origin at the board's top-left corner, x along the
board's width, y along its height, z into the board, in metres.

World coordinates: the board lies flat on the floor, so
    world X = board x,  world Y (up) = -board z,  world Z = board y,
with the origin moved to the board centre.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class BoardSpec:
    squares_x: int = 4            # squares along the width
    squares_y: int = 5            # squares along the height
    square_m: float = 0.05        # square side in metres (must match the print!)
    marker_ratio: float = 0.75    # marker side / square side
    dictionary: str = "DICT_4X4_50"

    @property
    def size_m(self) -> tuple[float, float]:
        return self.squares_x * self.square_m, self.squares_y * self.square_m

    @property
    def center_board(self) -> np.ndarray:
        w, h = self.size_m
        return np.array([w / 2, h / 2, 0.0])


# Presets. Large squares matter: phones look at the floor at a steep angle,
# so markers shrink a lot in the image.
PRESETS = {
    "a4": BoardSpec(4, 5, 0.050),            # 200 x 250 mm on A4 (210 x 297)
    "a3": BoardSpec(5, 7, 0.055),            # 275 x 385 mm on A3 (297 x 420)
    "synthetic": BoardSpec(4, 5, 0.150),     # big board for the 960x720 test renders
}
PAPER_MM = {"a4": (210, 297), "a3": (297, 420)}


def make_board(spec: BoardSpec) -> cv2.aruco.CharucoBoard:
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, spec.dictionary))
    return cv2.aruco.CharucoBoard((spec.squares_x, spec.squares_y), spec.square_m,
                                  spec.square_m * spec.marker_ratio, d)


def board_image(spec: BoardSpec, px_per_m: float) -> np.ndarray:
    """Grayscale image of the board only (no margin): 1 pixel = 1/px_per_m metres."""
    w, h = spec.size_m
    size = (int(round(w * px_per_m)), int(round(h * px_per_m)))
    return make_board(spec).generateImage(size, marginSize=0)


def save_pdf(spec: BoardSpec, paper: str, path: Path, dpi: int = 300) -> Path:
    """Write a PDF to print at 100 % scale ("actual size", no "fit to page")."""
    from PIL import Image, ImageDraw
    pw_mm, ph_mm = PAPER_MM[paper]
    px_per_mm = dpi / 25.4
    page = Image.new("L", (int(pw_mm * px_per_mm), int(ph_mm * px_per_mm)), 255)
    img = Image.fromarray(board_image(spec, px_per_mm * 1000))   # pixels per metre
    x0 = (page.width - img.width) // 2
    y0 = (page.height - img.height) // 2
    page.paste(img, (x0, y0))
    note = (f"ChArUco {spec.squares_x}x{spec.squares_y}, square {spec.square_m * 1000:.0f} mm, "
            f"{spec.dictionary}. Print at 100% and check one square with a ruler.")
    ImageDraw.Draw(page).text((x0, page.height - int(8 * px_per_mm)), note, fill=0)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    page.save(str(path), "PDF", resolution=dpi)
    return path


def detect(spec: BoardSpec, image: np.ndarray, min_corners: int = 6):
    """Find board corners in an image (RGB or gray).

    Returns (object_points (N, 3) in board coords, image_points (N, 2)) or None.
    """
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    board = make_board(spec)
    cc, ci, _, _ = cv2.aruco.CharucoDetector(board).detectBoard(gray)
    if ci is None or len(ci) < min_corners:
        return None
    obj, img = board.matchImagePoints(cc, ci)
    return obj.reshape(-1, 3).astype(np.float64), img.reshape(-1, 2).astype(np.float64)


# board -> world: X_world = M @ (X_board - centre)
M_BOARD_TO_WORLD = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])


def board_pose_to_camera(spec: BoardSpec, R_b: np.ndarray, t_b: np.ndarray):
    """Convert a board pose (x_cam = R_b X_board + t_b) to a world pose (R, t)."""
    R = R_b @ M_BOARD_TO_WORLD.T
    t = R_b @ spec.center_board + t_b
    return R, t


def world_to_board(spec: BoardSpec, X_world: np.ndarray) -> np.ndarray:
    return X_world @ M_BOARD_TO_WORLD + spec.center_board
