"""
M6 - Template adapters: interface and shared mesh tools.

A template is ONE complete mesh of the object, built at the rest frame. The
tracker (M7) then moves it to every frame. Different object types build the
template differently and allow different motions:

| adapter       | template from                         | motion model        |
|---------------|---------------------------------------|---------------------|
| generic_hull  | smoothed visual hull of the rest frame| deformation graph   |
| rigid_fusion  | one hull carved from ALL frames       | rigid (6 numbers)   |
| ai_template   | TRELLIS / Hunyuan3D-2 mesh, aligned   | deformation graph   |
| smplx_person  | SMPL-X body fitted with EasyMocap     | SMPL-X pose         |

Every adapter returns a `Template`; the generic one always works, so the
pipeline never depends on a specialised adapter being available.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import sparse

from ..io import Capture, load_mesh, save_mesh


@dataclass
class Template:
    verts: np.ndarray                 # (V, 3) rest-frame vertices, world coordinates
    faces: np.ndarray                 # (F, 3)
    motion: str                       # "rigid" | "graph" | "smplx"
    rest_frame: int = 0
    adapter: str = "generic_hull"
    data: dict = field(default_factory=dict)   # adapter-specific (e.g. SMPL-X parameters)

    def save(self, folder: Path) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        save_mesh(folder / "template.ply", self.verts, self.faces)
        np.savez(folder / "template_info.npz", motion=self.motion, rest_frame=self.rest_frame,
                 adapter=self.adapter, **{f"data_{k}": v for k, v in self.data.items()})

    @staticmethod
    def load(folder: Path) -> "Template":
        folder = Path(folder)
        v, f = load_mesh(folder / "template.ply")
        info = np.load(folder / "template_info.npz", allow_pickle=True)
        data = {k[5:]: info[k] for k in info.files if k.startswith("data_")}
        return Template(v, f, str(info["motion"]), int(info["rest_frame"]), str(info["adapter"]), data)


class TemplateAdapter:
    """Interface: build(capture, rest_frame) -> Template."""
    name = "base"

    def build(self, capture: Capture, rest_frame: int) -> Template:
        raise NotImplementedError


# ---------------------------------------------------------------- mesh tools
def uniform_laplacian(n_verts: int, faces: np.ndarray) -> sparse.csr_matrix:
    """L = A_normalised - I, where A links each vertex to its neighbours."""
    i = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2], faces[:, 1], faces[:, 2], faces[:, 0]])
    j = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0], faces[:, 0], faces[:, 1], faces[:, 2]])
    A = sparse.coo_matrix((np.ones(len(i)), (i, j)), shape=(n_verts, n_verts)).tocsr()
    A.data[:] = 1.0
    deg = np.asarray(A.sum(1)).ravel()
    D_inv = sparse.diags(1.0 / np.maximum(deg, 1))
    return (D_inv @ A - sparse.eye(n_verts)).tocsr()


def taubin_smooth(verts: np.ndarray, faces: np.ndarray, iters: int = 20,
                  lam: float = 0.5, mu: float = -0.53) -> np.ndarray:
    """Taubin smoothing: removes the voxel "staircase" without shrinking the shape."""
    L = uniform_laplacian(len(verts), faces)
    v = verts.copy()
    for _ in range(iters):
        v = v + lam * (L @ v)
        v = v + mu * (L @ v)
    return v


def largest_component(verts: np.ndarray, faces: np.ndarray):
    import trimesh
    m = trimesh.Trimesh(verts, faces, process=True)
    parts = m.split(only_watertight=False)
    if len(parts) > 1:
        m = max(parts, key=lambda p: len(p.faces))
    return np.asarray(m.vertices, float), np.asarray(m.faces, np.int64)


def load_rest_hull_mesh(capture: Capture, rest_frame: int):
    p = capture.measure_dir / f"hull_{rest_frame:05d}.ply"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run the measure stage on frame {rest_frame} first")
    return load_mesh(p)
