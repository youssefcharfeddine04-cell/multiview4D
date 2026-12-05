"""
M6 - Template adapters: interface and shared mesh tools.

A template is ONE complete mesh of one object, built at the rest frame. The
tracker (M7) then moves it to every frame. Each object gets the template type
written in objects.json:

| template | adapter       | template from                          | motion model      |
|----------|---------------|----------------------------------------|-------------------|
| person   | smplx_person  | SMPL-X body fitted with EasyMocap      | SMPL-X pose       |
| ai       | ai_template   | TRELLIS / Hunyuan3D-2 mesh, aligned    | deformation graph |
| rigid    | rigid_fusion  | one hull carved from ALL frames        | rigid (6 numbers) |

Templates are saved in template/obj_kk/.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage, sparse
from skimage import measure

from ..io import Capture, load_mesh, save_mesh


@dataclass
class Template:
    verts: np.ndarray                 # (V, 3) rest-frame vertices, world coordinates
    faces: np.ndarray                 # (F, 3)
    motion: str                       # "rigid" | "graph" | "smplx"
    obj: int = 1                      # object id (objects.json)
    rest_frame: int = 0
    adapter: str = ""
    data: dict = field(default_factory=dict)   # adapter-specific (e.g. SMPL-X parameters)

    def save(self, capture: Capture) -> Path:
        folder = Capture.obj_dir(capture.template_dir, self.obj)
        folder.mkdir(parents=True, exist_ok=True)
        save_mesh(folder / "template.ply", self.verts, self.faces)
        np.savez(folder / "template_info.npz", motion=self.motion, obj=self.obj, rest_frame=self.rest_frame,
                 adapter=self.adapter, **{f"data_{k}": v for k, v in self.data.items()})
        return folder

    @staticmethod
    def load(capture: Capture, obj: int) -> "Template":
        folder = Capture.obj_dir(capture.template_dir, obj)
        v, f = load_mesh(folder / "template.ply")
        info = np.load(folder / "template_info.npz", allow_pickle=True)
        data = {k[5:]: info[k] for k in info.files if k.startswith("data_")}
        return Template(v, f, str(info["motion"]), int(info["obj"]), int(info["rest_frame"]), str(info["adapter"]), data)


class TemplateAdapter:
    """Interface: build(capture, obj, rest_frame) -> Template of that object."""
    name = "base"

    def build(self, capture: Capture, obj: int, rest_frame: int) -> Template:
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


def load_rest_hull_mesh(capture: Capture, obj: int, rest_frame: int):
    """The object's visual hull mesh at the rest frame (from the measure stage)."""
    p = Capture.obj_dir(capture.measure_dir, obj) / f"hull_{rest_frame:05d}.ply"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run the measure stage on frame {rest_frame} first")
    return load_mesh(p)


def mesh_from_grid(g, target_faces: int = 8000, sigma: float = 1.2):
    """Marching cubes on a voxel grid with a step chosen to give about `target_faces` triangles."""
    vol = ndimage.gaussian_filter(np.pad(g.occ.astype(np.float32), 3), sigma)
    best = None
    for step in (1, 2, 3, 4, 5, 6):
        v, f, _, _ = measure.marching_cubes(vol, level=0.5, step_size=step)
        best = (v, f)
        if len(f) <= target_faces * 1.3:
            break
    v, f = best
    v = (v - 3) * g.voxel + g.origin
    return v, f[:, ::-1].astype(np.int64)


def hull_template(capture: Capture, obj: int, rest_frame: int, target_faces: int = 8000, smooth_iters: int = 15):
    """A first, rough template: the object's smoothed visual hull at the rest frame
    (the starting point of rigid fusion)."""
    from ..measure.hull import VoxelGrid
    g = VoxelGrid.load(Capture.obj_dir(capture.measure_dir, obj) / f"grid_{rest_frame:05d}.npz")
    v, f = mesh_from_grid(g, target_faces)
    v, f = largest_component(v, f)
    return taubin_smooth(v, f, smooth_iters), f
