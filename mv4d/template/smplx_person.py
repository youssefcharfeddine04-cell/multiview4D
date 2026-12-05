"""
M6.4 - People: the SMPL-X body model fitted with EasyMocap.  (GPU / external tools;
NOT tested in the CPU build environment.)

SMPL-X is a standard 3D human body model: a fixed mesh (10,475 vertices) whose
shape is controlled by ~10 "beta" numbers and whose pose by joint rotations
(body, hands, face). Fitting it to the 4 views gives a complete body, including
parts no camera sees well, and a motion model with ~165 numbers per frame.

Steps
-----
1. Export the cameras for EasyMocap:   mv4d.calib.export.write_easymocap
2. Run EasyMocap's multi-view SMPL-X fitting on the synced frames (see its README:
   2D keypoints per view, then the "mv1p" fitting), once per person. It writes one
   JSON of SMPL-X parameters per frame; set this person's "easymocap" in
   objects.json to that output folder.
3. This adapter loads the rest-frame parameters, builds the body mesh with the
   `smplx` package (needs the SMPL-X model files, research licence, from
   smpl-x.is.tue.mpg.de), and adds per-vertex offsets for clothes and hair,
   fitted to the visual hull.
4. The tracker optimises the body pose per frame (SMPLXMotion), starting from
   EasyMocap's per-frame estimate.

Licences: SMPL-X model files are for non-commercial research only.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from ..io import Capture
from .base import Template, TemplateAdapter, load_rest_hull_mesh


def load_easymocap_params(path: Path) -> dict:
    """One EasyMocap output file -> dict of numpy arrays (first person in the file)."""
    d = json.loads(Path(path).read_text())
    person = d[0] if isinstance(d, list) else d
    return {k: np.asarray(v, np.float32) for k, v in person.items() if k != "id"}


class SMPLXMotion:
    """Motion model: SMPL-X pose parameters per frame; shape and offsets fixed."""
    kind = "smplx"

    def __init__(self, template: Template, model_dir: str = "models", device="cpu"):
        import smplx                                     # pip install smplx
        self.device = device
        self.model = smplx.create(model_dir, model_type="smplx", gender="neutral", use_pca=False,
                                  num_betas=10).to(device)
        self.betas = torch.tensor(template.data["betas"], device=device).view(1, -1)
        self.offsets = torch.tensor(template.data["offsets"], device=device)
        self.rest = torch.tensor(template.verts, device=device, dtype=torch.float32)
        self.centre = self.rest.mean(0)

    def init_params(self) -> dict:
        z = lambda n: torch.zeros(1, n, device=self.device)
        return {"global_orient": z(3), "transl": z(3), "body_pose": z(63),
                "left_hand_pose": z(45), "right_hand_pose": z(45), "jaw_pose": z(3)}

    def verts(self, p: dict) -> torch.Tensor:
        out = self.model(betas=self.betas, **p)
        return out.vertices[0] + self.offsets

    def regulariser(self, p: dict) -> torch.Tensor:
        # keep poses small (a proper pose prior such as VPoser can replace this)
        return 1e-3 * sum((v ** 2).sum() for k, v in p.items() if k.endswith("pose"))


class SMPLXPersonAdapter(TemplateAdapter):
    name = "smplx_person"

    def __init__(self, easymocap_dir: str, model_dir: str = "models", offset_iters: int = 200):
        self.easymocap_dir, self.model_dir, self.offset_iters = Path(easymocap_dir), model_dir, offset_iters

    def build(self, capture: Capture, obj: int, rest_frame: int) -> Template:
        import smplx
        files = sorted(self.easymocap_dir.glob("*.json"))
        params = load_easymocap_params(files[rest_frame])
        model = smplx.create(self.model_dir, model_type="smplx", gender="neutral", use_pca=False, num_betas=10)
        to_t = lambda k, n: torch.tensor(params.get(k, np.zeros((1, n))), dtype=torch.float32).view(1, -1)
        with torch.no_grad():
            out = model(betas=to_t("shapes", 10), global_orient=to_t("Rh", 3), transl=to_t("Th", 3),
                        body_pose=to_t("poses", 63)[:, :63])
        v = out.vertices[0].numpy()
        f = model.faces.astype(np.int64)
        offsets = fit_offsets(v, f, *load_rest_hull_mesh(capture, obj, rest_frame), iters=self.offset_iters)
        return Template(v + offsets, f, motion="smplx", obj=obj, rest_frame=rest_frame, adapter=self.name,
                        data={"betas": params.get("shapes", np.zeros((1, 10))), "offsets": offsets})


def fit_offsets(v: np.ndarray, f: np.ndarray, hull_v: np.ndarray, hull_f: np.ndarray, iters: int = 200,
                max_offset: float = 0.05) -> np.ndarray:
    """Small per-vertex offsets (clothes, hair) that bring the body towards the hull surface,
    kept smooth with a Laplacian term."""
    from scipy.spatial import cKDTree
    from .base import uniform_laplacian
    L = uniform_laplacian(len(v), f)
    tree = cKDTree(hull_v)
    off = np.zeros_like(v)
    for _ in range(iters):
        cur = v + off
        _, j = tree.query(cur)
        grad = (cur - hull_v[j]) + 0.5 * (L.T @ (L @ off))      # data term + smoothness term
        off -= 0.1 * grad
        n = np.linalg.norm(off, axis=1, keepdims=True)
        off *= np.minimum(1, max_offset / np.maximum(n, 1e-9))
    return off.astype(np.float32)
