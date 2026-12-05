"""
M7 - The 4D tracker: moves ONE object's template so that it matches every frame.

Each object is tracked on its own; the other objects only matter through the
label masks: pixels they cover are treated as "this object may be hidden here"
(see track/energy.py), so occlusions do not pull the mesh in the wrong direction.

For each frame, starting from the rest frame and going forwards (then backwards):

1. Warm start: begin from the previous frame's parameters, extrapolated with
   constant velocity (p_t ~ 2 p_{t-1} - p_{t-2}).
2. Coarse to fine: optimise at 1/4 image size, then 1/2 (masks resized).
3. Adam on the energy of track/energy.py; stop early when it stops improving.
4. Check: render the mesh exactly (CPU rasterizer) and compute the silhouette
   IoU in every camera, ignoring pixels covered by other objects. If one camera
   is below `iou_fail`, re-initialise the frame with a rigid ICP onto the
   object's visual hull for that frame and optimise again.
5. After all frames: "global" sweeps that re-optimise each frame with its
   neighbours on both sides, which removes remaining jitter.

Output (track/obj_kk/): verts.npy (T, V, 3), faces.npy, params.npz, report.json
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from ..geometry import icp, matrix_to_axis_angle, axis_angle_to_matrix as aa2m
from ..io import Capture, load_mesh, load_points
from ..render_cpu import rasterize
from ..template.base import Template
from .energy import FrameTargets, Weights, e_out, e_photo, e_pts, e_sil, e_temp, e_trk, label_at, sample_image
from .motion import make_motion
from .render import TorchCamera, sample_surface, surface_points

torch.set_num_threads(max(1, os.cpu_count() or 1))


@dataclass
class TrackConfig:
    levels: tuple = (0.25, 0.5)           # image scales, coarse to fine
    iters: tuple = (80, 50)               # max Adam iterations per level
    n_samples: int = 0                    # surface sample points (0 = automatic: ~0.7 px apart at the finest level)
    n_nodes: int = 250                    # deformation-graph nodes
    iou_fail: float = 0.85                # re-initialise a frame below this IoU
    global_sweeps: int = 1
    global_iters: int = 25
    use_points: bool = True               # use the object's fused depth points (E_pts)
    weights: Weights = field(default_factory=Weights)
    lr: dict = field(default_factory=lambda: {"rot": 0.01, "trans": 0.004, "rot6d": 0.01,
                                              "g_rot": 0.01, "g_trans": 0.004})
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    verbose: bool = True


class Tracker:
    def __init__(self, capture: Capture, template: Template, cfg: TrackConfig | None = None,
                 cam_subset: list[int] | None = None):
        self.cap, self.tpl = capture, template
        self.obj = template.obj
        self.cfg = cfg or TrackConfig()
        dev = self.cfg.device
        cams = capture.cameras()
        self.cam_idx = cam_subset if cam_subset is not None else list(range(len(cams)))
        self.cams = [cams[i] for i in self.cam_idx]
        self.T = capture.num_frames()
        kw = {"n_nodes": self.cfg.n_nodes} if template.motion == "graph" else {}
        if template.motion == "smplx":
            kw = {"template": template}
        self.motion = make_motion(template.motion, template.verts, dev, **kw)
        self.faces_np = template.faces
        self.faces = torch.tensor(template.faces, dtype=torch.long, device=dev)
        v, f = template.verts, template.faces
        area = 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1).sum()
        n = self.cfg.n_samples or self._auto_samples(area)
        fid, bary = sample_surface(v, f, n)
        self.fid = torch.tensor(fid, dtype=torch.long, device=dev)
        self.bary = torch.tensor(bary, dtype=torch.float32, device=dev)
        self.spacing = float(np.sqrt(area / n))
        self.tcams = {s: [TorchCamera(c, s, dev) for c in self.cams] for s in self.cfg.levels}
        self.measure_dir = Capture.obj_dir(capture.measure_dir, self.obj)
        self.has_depth_points = self.cfg.use_points and any(self.measure_dir.glob("points_*.ply"))
        self.tracks = self._load_tracks()
        self._targets: dict = {}
        if self.cfg.weights.photo > 0:
            self._init_reference_colours()

    def _auto_samples(self, area: float) -> int:
        """Enough points that neighbours are ~0.7 pixel apart at the finest level (no holes)."""
        c = self.tpl.verts.mean(0)
        depth = np.median([np.linalg.norm(cam.center - c) for cam in self.cams])
        focal = np.median([cam.K[0, 0] for cam in self.cams]) * self.cfg.levels[-1]
        pix_m = depth / focal                                  # size of one pixel on the object
        return int(np.clip(area / (0.7 * pix_m) ** 2, 4000, 60000))

    # ------------------------------------------------------------- data
    def labels(self, t: int) -> list[np.ndarray]:
        return [self.cap.read_labels(c.name, t) for c in self.cams]

    def targets(self, t: int, s: float) -> FrameTargets:
        key = (t, s)
        if key not in self._targets:
            if len(self._targets) > 40:
                self._targets.clear()
            imgs = [self.cap.read_frame(c.name, t) for c in self.cams] if self.cfg.weights.photo > 0 else None
            self._targets[key] = FrameTargets(self.labels(t), self.obj, self.tcams[s], self.cfg.device, images=imgs)
        return self._targets[key]

    def _init_reference_colours(self):
        """Colour of every surface sample point at the rest frame, from the camera that sees it best."""
        r = self.tpl.rest_frame
        V = torch.tensor(self.tpl.verts, dtype=torch.float32, device=self.cfg.device)
        pts = surface_points(V, self.faces, self.fid, self.bary)
        nrm = self.face_normals(V)[self.fid]
        best = torch.full((len(pts),), -1.0, device=pts.device)
        col = torch.zeros(len(pts), 3, device=pts.device)
        s = self.cfg.levels[-1]
        for k, (c, tc) in enumerate(zip(self.cams, self.tcams[s])):
            depth = rasterize(c.scaled(s), self.tpl.verts, self.faces_np).depth
            uv, z = tc.project(pts)
            u = uv[:, 0].round().long().clamp(0, tc.width - 1)
            v = uv[:, 1].round().long().clamp(0, tc.height - 1)
            visible = (torch.tensor(depth, device=pts.device)[v, u] - z).abs() < 0.01
            tg = self.targets(r, s)
            visible &= label_at(tg.labels[k], uv) == self.obj          # not hidden by another object
            view = -(tc.R.T @ tc.t) - pts
            cos = (nrm * view / view.norm(dim=-1, keepdim=True)).sum(-1) * visible
            img = tg.images[k]
            better = cos > best
            col[better] = sample_image(img, uv[better], tc)
            best = torch.maximum(best, cos)
        self.ref_colors, self.ref_valid = col, best > 0.3

    def face_normals(self, V: torch.Tensor) -> torch.Tensor:
        a, b, c = V[self.faces[:, 0]], V[self.faces[:, 1]], V[self.faces[:, 2]]
        n = torch.cross(b - a, c - a, dim=-1)
        return n / n.norm(dim=-1, keepdim=True).clamp(min=1e-12)

    def measured(self, t: int):
        if not self.has_depth_points:
            return None
        p = self.measure_dir / f"points_{t:05d}.ply"
        if not p.exists():
            return None
        return torch.tensor(load_points(p), dtype=torch.float32, device=self.cfg.device)

    def _load_tracks(self):
        p = Capture.obj_dir(self.cap.track_dir, self.obj) / "tracks2d.npz"
        if not p.exists():
            return None
        d = np.load(p)
        dev = self.cfg.device
        return {"vid": torch.tensor(d["vid"], device=dev),
                "uv": torch.tensor(d["uv"][:, self.cam_idx], dtype=torch.float32, device=dev),
                "vis": torch.tensor(d["vis"][:, self.cam_idx], dtype=torch.bool, device=dev)}

    def tracks_at(self, t: int, s: float):
        if self.tracks is None:
            return None
        return {"vid": self.tracks["vid"], "uv": self.tracks["uv"][t] * s, "vis": self.tracks["vis"][t]}

    # ------------------------------------------------------------- energy
    def energy(self, p, t, s, prev1, prev2, nxt=None):
        w = self.cfg.weights
        verts = self.motion.verts(p)
        pts = surface_points(verts, self.faces, self.fid, self.bary)
        tg = self.targets(t, s)
        E = w.sil * e_sil(pts, self.tcams[s], tg) + w.out * e_out(pts, self.tcams[s], tg)
        if w.photo > 0:
            nrm = self.face_normals(verts.detach())[self.fid]
            E = E + w.photo * e_photo(pts, nrm, self.ref_colors, self.ref_valid, self.tcams[s], tg, self.obj)
        if self.has_depth_points:
            E = E + w.pts * e_pts(self.measured(t), pts)
        if self.tracks is not None:
            E = E + w.trk * e_trk(verts, self.tracks_at(t, s), self.tcams[s])
        E = E + w.reg * self.motion.regulariser(p) + w.temp * 1e3 * e_temp(p, prev1, prev2, nxt)
        return E

    def optimise(self, p0: dict, t: int, prev1=None, prev2=None, nxt=None, levels=None, iters=None) -> dict:
        p = {k: v.detach().clone().requires_grad_(True) for k, v in p0.items()}
        groups = [{"params": [v], "lr": self.cfg.lr.get(k, 0.005)} for k, v in p.items()]
        opt = torch.optim.Adam(groups)
        levels = levels or self.cfg.levels
        iters = iters or self.cfg.iters
        for s, n in zip(levels, iters):
            best, stall = np.inf, 0
            for _ in range(n):
                opt.zero_grad()
                E = self.energy(p, t, s, prev1, prev2, nxt)
                E.backward()
                opt.step()
                e = float(E.detach())
                # early stop: no improvement of at least 0.1 % for 15 iterations
                improved = (not np.isfinite(best)) or e < best - 1e-3 * abs(best)
                if improved:
                    best, stall = e, 0
                else:
                    stall += 1
                    if stall >= 15:
                        break
        return {k: v.detach() for k, v in p.items()}

    # ------------------------------------------------------------- checks
    def verts_np(self, p: dict) -> np.ndarray:
        with torch.no_grad():
            return self.motion.verts(p).cpu().numpy()

    def iou(self, verts: np.ndarray, t: int, scale: float | None = None) -> list[float]:
        """Silhouette IoU per camera (CPU rasterizer), ignoring pixels covered by other objects
        (where this object may be hidden, a mismatch is not an error)."""
        import cv2
        s = scale or self.cfg.levels[-1]
        out = []
        for c, lab in zip(self.cams, self.labels(t)):
            cs = c.scaled(s)
            r = rasterize(cs, verts, self.faces_np).mask
            small = cv2.resize(lab, (cs.width, cs.height), interpolation=cv2.INTER_NEAREST)
            mm = small == self.obj
            other = (small > 0) & ~mm
            u = ((r | mm) & ~other).sum()
            out.append(float((r & mm).sum() / u) if u else 1.0)
        return out

    def reinit(self, p: dict, t: int) -> dict:
        """Rigidly snap the current mesh onto this frame's visual hull (ICP), as a new start."""
        hull = self.measure_dir / f"hull_{t:05d}.ply"
        if not hull.exists():
            return p
        hv, _ = load_mesh(hull)
        v = self.verts_np(p)
        R, tr, _ = icp(v[::max(1, len(v) // 3000)], hv[::max(1, len(hv) // 6000)])
        p = {k: x.clone() for k, x in p.items()}
        c = self.motion.centre.cpu().numpy()
        if self.motion.kind == "rigid":
            Rg, Tg, rk, tk = aa2m(p["rot"].cpu().numpy()), p["trans"].cpu().numpy(), "rot", "trans"
        elif "g_rot" in p:
            Rg, Tg, rk, tk = aa2m(p["g_rot"].cpu().numpy()), p["g_trans"].cpu().numpy(), "g_rot", "g_trans"
        else:
            return p
        # new mesh = R (old mesh) + tr  ->  compose with the global transform
        p[rk] = torch.tensor(matrix_to_axis_angle(R @ Rg), dtype=torch.float32, device=self.cfg.device)
        p[tk] = torch.tensor(R @ (c + Tg) + tr - c, dtype=torch.float32, device=self.cfg.device)
        return p

    # ------------------------------------------------------------- main loop
    def run(self) -> dict:
        t0 = time.time()
        r = self.tpl.rest_frame
        params: dict[int, dict] = {}
        report = {"frames": {}, "reinit": []}
        order = [list(range(r, self.T)), list(range(r - 1, -1, -1))]
        for seq in order:
            for n, t in enumerate(seq):
                if t == r:
                    prev1 = prev2 = None
                    init = self.motion.init_params()
                else:
                    step = 1 if seq[0] >= r else -1
                    prev1 = params[t - step]
                    prev2 = params.get(t - 2 * step)
                    init = ({k: 2 * prev1[k] - prev2[k] for k in prev1} if prev2 is not None else prev1)
                p = self.optimise(init, t, prev1, prev2)
                ious = self.iou(self.verts_np(p), t)
                if min(ious) < self.cfg.iou_fail and t != r:
                    p2 = self.optimise(self.reinit(p, t), t, prev1, None)
                    ious2 = self.iou(self.verts_np(p2), t)
                    report["reinit"].append({"frame": t, "iou_before": min(ious), "iou_after": min(ious2)})
                    if min(ious2) > min(ious):
                        p, ious = p2, ious2
                params[t] = p
                report["frames"][t] = {"iou": ious}
                if self.cfg.verbose:
                    print(f"frame {t:4d}  IoU per camera {np.round(ious, 3)}", flush=True)

        for sweep in range(self.cfg.global_sweeps):
            for t in range(self.T):
                prev1, nxt = params.get(t - 1), params.get(t + 1)
                prev2 = params.get(t - 2)
                if t == r:
                    continue
                params[t] = self.optimise(params[t], t, prev1, prev2 if prev1 is not None else None, nxt,
                                          levels=self.cfg.levels[-1:], iters=(self.cfg.global_iters,))
            for t in range(self.T):
                report["frames"][t]["iou_final"] = self.iou(self.verts_np(params[t]), t)

        verts = np.stack([self.verts_np(params[t]) for t in range(self.T)]).astype(np.float32)
        all_iou = np.array([report["frames"][t].get("iou_final", report["frames"][t]["iou"]) for t in range(self.T)])
        report.update(mean_iou=float(all_iou.mean()), min_iou=float(all_iou.min()),
                      seconds=time.time() - t0, motion=self.tpl.motion, adapter=self.tpl.adapter, obj=self.obj,
                      cameras=[c.name for c in self.cams])
        self.params = params
        return {"verts": verts, "faces": self.faces_np, "params": params, "report": report}


def save_result(capture: Capture, res: dict, folder=None) -> None:
    """Write one object's tracking result to track/obj_kk/ (or `folder`)."""
    out = folder or Capture.obj_dir(capture.track_dir, res["report"]["obj"])
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "verts.npy", res["verts"])
    np.save(out / "faces.npy", res["faces"])
    keys = res["params"][0].keys()
    T = len(res["params"])
    np.savez(out / "params.npz", **{k: np.stack([res["params"][t][k].cpu().numpy() for t in range(T)]) for k in keys})
    capture.write_report(out, res["report"])
