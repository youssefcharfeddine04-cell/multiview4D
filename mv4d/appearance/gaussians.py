"""
M8b - Gaussians bound to the tracked mesh (photo-realistic rendering). GPU, uses
gsplat (https://github.com/nerfstudio-project/gsplat, Apache 2.0).
NOT tested in the CPU build environment.

Each Gaussian belongs to one triangle and is described in that triangle's own
frame (GauSTAR / MaGS idea):

    position = barycentric point of the triangle + offset * triangle normal
    rotation = triangle frame (tangent, bitangent, normal) x a learned local rotation
    scale    = learned, relative to the triangle's size

Because everything is relative to the triangle, the Gaussians move with the
tracked mesh automatically. One set of Gaussians per object. Training uses all
frames of 3 cameras; the 4th is held out for evaluation. Loss: L1 on the pixels
that show this object + rendered opacity vs the object's mask.
"""
from __future__ import annotations

import numpy as np
import torch

from ..io import Capture


def triangle_frames(V: torch.Tensor, F: torch.Tensor):
    """Per-triangle origin (centroid), rotation (3x3, columns = tangent, bitangent, normal), size."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    t = b - a
    n = torch.cross(t, c - a, dim=-1)
    size = torch.sqrt(n.norm(dim=-1) / 2 + 1e-12)
    t = t / t.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    n = n / n.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    bt = torch.cross(n, t, dim=-1)
    return (a + b + c) / 3, torch.stack([t, bt, n], -1), size


def quat_to_mat(q: torch.Tensor) -> torch.Tensor:
    q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).view(*q.shape[:-1], 3, 3)


def mat_to_quat(R: torch.Tensor) -> torch.Tensor:
    from scipy.spatial.transform import Rotation
    q = Rotation.from_matrix(R.detach().cpu().numpy()).as_quat()     # x, y, z, w
    return torch.tensor(q[:, [3, 0, 1, 2]], dtype=R.dtype, device=R.device)


class MeshGaussians(torch.nn.Module):
    def __init__(self, faces: np.ndarray, per_face: int = 2, device="cuda"):
        super().__init__()
        self.F = torch.tensor(faces, dtype=torch.long, device=device)
        # Gaussian i belongs to triangle face_of[i]
        self.register_buffer("face_of", torch.tensor(np.repeat(np.arange(len(faces)), per_face), device=device))
        n = len(faces) * per_face
        rnd = torch.rand(n, 2, device=device)
        s = rnd[:, :1].sqrt()
        self.bary = torch.nn.Parameter(torch.cat([1 - s, s * (1 - rnd[:, 1:]), s * rnd[:, 1:]], 1))
        self.offset = torch.nn.Parameter(torch.zeros(n, device=device))
        self.local_q = torch.nn.Parameter(torch.tensor([1.0, 0, 0, 0], device=device).repeat(n, 1))
        self.log_scale = torch.nn.Parameter(torch.full((n, 3), -1.0, device=device))
        self.colour = torch.nn.Parameter(torch.full((n, 3), 0.5, device=device))
        self.opacity_logit = torch.nn.Parameter(torch.full((n,), 2.0, device=device))

    def world(self, V: torch.Tensor):
        """Gaussian means, quaternions, scales, opacities, colours for mesh vertices V."""
        _, Rf, size = triangle_frames(V, self.F)
        f = self.face_of
        b = torch.softmax(self.bary * 5, -1)
        tri = V[self.F[f]]
        mean = (b[:, :, None] * tri).sum(1) + self.offset[:, None] * Rf[f][:, :, 2]
        R = Rf[f] @ quat_to_mat(self.local_q)
        scales = torch.exp(self.log_scale) * size[f][:, None]
        return mean, mat_to_quat(R), scales, torch.sigmoid(self.opacity_logit), self.colour.clamp(0, 1)


def train(capture: Capture, obj: int, verts_seq: np.ndarray, faces: np.ndarray, train_cams: list[int],
          iters: int = 15000, device: str = "cuda") -> MeshGaussians:
    from gsplat import rasterization            # pip install gsplat (CUDA)
    cams = [capture.cameras()[i] for i in train_cams]
    names = [c.name for c in cams]
    model = MeshGaussians(faces, device=device)
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    T = len(verts_seq)
    for it in range(iters):
        t = int(np.random.randint(T))
        k = int(np.random.randint(len(cams)))
        c = cams[k]
        V = torch.tensor(verts_seq[t], device=device)
        mean, quat, scale, opa, col = model.world(V)
        viewmat = torch.eye(4, device=device)
        viewmat[:3, :3] = torch.tensor(c.R, device=device)
        viewmat[:3, 3] = torch.tensor(c.t, device=device)
        K = torch.tensor(c.K, dtype=torch.float32, device=device)
        img, alpha, _ = rasterization(mean, quat, scale, opa, col, viewmat[None], K[None], c.width, c.height)
        gt = torch.tensor(capture.read_frame(names[k], t), device=device).float() / 255
        m = torch.tensor(capture.read_mask(names[k], t, obj), device=device).float()   # this object's pixels
        loss = ((img[0] - gt).abs() * m[..., None]).mean() + 0.5 * ((alpha[0, ..., 0] - m) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return model
