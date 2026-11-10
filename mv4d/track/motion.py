"""
M7 - Motion models: how the template's vertices move from frame to frame.

Each model owns a dictionary of parameter tensors for ONE frame and a function
params -> vertices. The tracker keeps one copy of the parameters per frame.

rigid  : one rotation (axis-angle) + one translation          -> 6 numbers
graph  : embedded deformation graph (Sumner et al. 2007): a few hundred "nodes"
         spread over the surface, each with its own rotation and translation;
         every vertex follows its 4 nearest nodes. A global rotation and
         translation on top help with large motions.             -> ~9 numbers per node
smplx  : SMPL-X body pose (see template/smplx_person.py)
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.spatial import cKDTree


# ------------------------------------------------------------------ rotations
def axis_angle_to_matrix(r: torch.Tensor) -> torch.Tensor:
    """(..., 3) axis-angle -> (..., 3, 3) rotation (Rodrigues' formula), safe at 0."""
    theta = torch.sqrt((r * r).sum(-1, keepdim=True) + 1e-12)
    k = r / theta
    kx, ky, kz = k[..., 0], k[..., 1], k[..., 2]
    zero = torch.zeros_like(kx)
    Kx = torch.stack([zero, -kz, ky, kz, zero, -kx, -ky, kx, zero], -1).view(*r.shape[:-1], 3, 3)
    s, c = torch.sin(theta)[..., None], torch.cos(theta)[..., None]
    eye = torch.eye(3, dtype=r.dtype, device=r.device).expand_as(Kx)
    return eye + s * Kx + (1 - c) * (Kx @ Kx)


def rot6d_to_matrix(x: torch.Tensor) -> torch.Tensor:
    """(..., 6) -> (..., 3, 3). The 6D representation (two columns + Gram-Schmidt) is
    continuous, which makes it easy to optimise (Zhou et al. 2019)."""
    a1, a2 = x[..., :3], x[..., 3:]
    b1 = a1 / a1.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    b2 = a2 - (b1 * a2).sum(-1, keepdim=True) * b1
    b2 = b2 / b2.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], -1)


IDENTITY_6D = torch.tensor([1.0, 0, 0, 0, 1.0, 0])


# ------------------------------------------------------------------ models
class RigidMotion:
    kind = "rigid"

    def __init__(self, rest_verts: np.ndarray, device="cpu"):
        self.rest = torch.tensor(rest_verts, dtype=torch.float32, device=device)
        self.centre = self.rest.mean(0)
        self.device = device

    def init_params(self) -> dict:
        z = lambda n: torch.zeros(n, device=self.device)
        return {"rot": z(3), "trans": z(3)}

    def verts(self, p: dict) -> torch.Tensor:
        R = axis_angle_to_matrix(p["rot"])
        return (self.rest - self.centre) @ R.T + self.centre + p["trans"]

    def regulariser(self, p: dict) -> torch.Tensor:
        return torch.zeros((), device=self.device)


class DeformationGraph:
    kind = "graph"

    def __init__(self, rest_verts: np.ndarray, n_nodes: int = 300, k: int = 4, k_graph: int = 6,
                 device="cpu", seed: int = 0):
        V = np.asarray(rest_verts, np.float64)
        nodes = farthest_point_sampling(V, n_nodes, seed)
        tree = cKDTree(nodes)
        d, idx = tree.query(V, k + 1)                   # k nearest nodes (+1 to get a radius)
        w = np.clip(1 - d[:, :k] / d[:, k:k + 1], 0, None) ** 2
        w /= np.maximum(w.sum(1, keepdims=True), 1e-12)
        _, nb = tree.query(nodes, k_graph + 1)          # node neighbours for the ARAP term
        edges = np.array([(i, j) for i in range(len(nodes)) for j in nb[i, 1:]])
        t = lambda a, dt=torch.float32: torch.tensor(a, dtype=dt, device=device)
        self.rest, self.nodes = t(V), t(nodes)
        self.idx, self.w = t(idx[:, :k], torch.long), t(w)
        self.edges = t(edges, torch.long)
        self.centre = self.rest.mean(0)
        self.device = device

    def init_params(self) -> dict:
        M = len(self.nodes)
        return {"rot6d": IDENTITY_6D.to(self.device).repeat(M, 1), "trans": torch.zeros(M, 3, device=self.device),
                "g_rot": torch.zeros(3, device=self.device), "g_trans": torch.zeros(3, device=self.device)}

    def local_verts(self, p: dict) -> torch.Tensor:
        R = rot6d_to_matrix(p["rot6d"])                                   # (M, 3, 3)
        g = self.nodes[self.idx]                                          # (V, k, 3)
        rel = (self.rest[:, None, :] - g)[..., None]                      # (V, k, 3, 1)
        moved = (R[self.idx] @ rel)[..., 0] + g + p["trans"][self.idx]    # (V, k, 3)
        return (self.w[..., None] * moved).sum(1)

    def verts(self, p: dict) -> torch.Tensor:
        Rg = axis_angle_to_matrix(p["g_rot"])
        return (self.local_verts(p) - self.centre) @ Rg.T + self.centre + p["g_trans"]

    def regulariser(self, p: dict) -> torch.Tensor:
        """As-rigid-as-possible: each node, moved by its own transform, should predict where
        its neighbours went. Lets the surface bend, but not stretch or shear."""
        R = rot6d_to_matrix(p["rot6d"])
        i, j = self.edges[:, 0], self.edges[:, 1]
        gi, gj = self.nodes[i], self.nodes[j]
        pred = (R[i] @ (gj - gi)[..., None])[..., 0] + gi + p["trans"][i]
        return ((pred - (gj + p["trans"][j])) ** 2).sum(-1).mean() / (self.edge_scale ** 2)

    @property
    def edge_scale(self) -> float:
        i, j = self.edges[:, 0], self.edges[:, 1]
        return float((self.nodes[i] - self.nodes[j]).norm(dim=-1).mean())


def farthest_point_sampling(X: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    """n well-spread points of X (greedy: always take the point farthest from those taken)."""
    n = min(n, len(X))
    rng = np.random.default_rng(seed)
    chosen = [int(rng.integers(len(X)))]
    d = np.linalg.norm(X - X[chosen[0]], axis=1)
    for _ in range(n - 1):
        chosen.append(int(np.argmax(d)))
        d = np.minimum(d, np.linalg.norm(X - X[chosen[-1]], axis=1))
    return X[chosen]


def make_motion(kind: str, rest_verts: np.ndarray, device="cpu", **kw):
    if kind == "rigid":
        return RigidMotion(rest_verts, device)
    if kind == "graph":
        return DeformationGraph(rest_verts, device=device, **kw)
    if kind == "smplx":
        from ..template.smplx_person import SMPLXMotion
        return SMPLXMotion(device=device, **kw)
    raise ValueError(kind)
