"""
M10b - Evaluation stage: tables and plots for one capture.

What is measured
----------------
1. Silhouette IoU of the tracked mesh, per camera and frame.
2. Image quality of the textured mesh re-rendered into the cameras (PSNR, SSIM,
   LPIPS if installed) inside the object's bounding box. With --loo, the mesh is
   re-tracked and re-textured WITHOUT one camera and rendered into that camera:
   the honest test (leave-one-camera-out).
3. If ground truth exists (synthetic scenes): Chamfer distance to the true surface,
   and the displacement error of surface points (does vertex i follow the same
   physical point?).
4. Jitter (mean vertex acceleration), runtime.
5. Route A baseline: per-frame visual hull (IoU, Chamfer) on the same data.

Outputs: eval/metrics.md, eval/metrics.csv, eval/plots/*.png, eval/report.json
"""
from __future__ import annotations

import csv

import numpy as np

from ..export.smooth import acceleration
from ..io import Capture, load_mesh
from . import metrics as M


def _appearance(capture: Capture):
    p = capture.appearance_dir / "appearance.npz"
    return dict(np.load(p)) if p.exists() else None


def evaluate_track(capture: Capture, verts, faces, appearance, cams_idx=None, every: int = 3) -> dict:
    cams = capture.cameras()
    idx = cams_idx if cams_idx is not None else range(len(cams))
    T = len(verts)
    ious = np.array([[M.silhouette_iou(cams[k], verts[t], faces, capture.read_mask(cams[k].name, t))
                      for k in idx] for t in range(T)])
    ps, ss, lp = [], [], []
    for t in range(0, T, every):
        for k in idx:
            c = cams[k]
            real = capture.read_frame(c.name, t)
            img, m = M.render_appearance(c, verts[t], faces, appearance, background=real)
            region = m | capture.read_mask(c.name, t)
            a, b = M.bbox_crop(img, real, mask=region)
            ps.append(M.psnr(a, b))
            ss.append(M.ssim(a, b))
            l = M.lpips_distance(a, b)
            if l is not None:
                lp.append(l)
    return dict(iou=ious, psnr=float(np.mean(ps)), ssim=float(np.mean(ss)),
                lpips=float(np.mean(lp)) if lp else None)


def run_eval(capture: Capture, loo: bool = False, loo_cams: list[int] | None = None,
             baseline_a: bool = True, every: int = 3) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = capture.eval_dir
    (out / "plots").mkdir(parents=True, exist_ok=True)
    verts = np.load(capture.track_dir / "verts.npy")
    faces = np.load(capture.track_dir / "faces.npy")
    T = len(verts)
    cams = capture.cameras()
    app = _appearance(capture)
    track_rep = capture.read_report(capture.track_dir)
    rows = []

    ev = evaluate_track(capture, verts, faces, app, every=every)
    res = {"route_c": dict(mean_iou=float(ev["iou"].mean()), min_iou=float(ev["iou"].min()),
                           psnr_in_sample=ev["psnr"], ssim_in_sample=ev["ssim"], lpips_in_sample=ev["lpips"],
                           jitter_mm=1000 * acceleration(verts), track_seconds=track_rep.get("seconds"))}

    has_gt = capture.path("gt", "verts.npy").exists()
    if has_gt:
        GV, GF = np.load(capture.path("gt", "verts.npy")), np.load(capture.path("gt", "faces.npy"))
        ch = [M.chamfer_mm(verts[t], faces, GV[t], GF) for t in range(T)]
        from scipy.spatial import cKDTree
        _, j = cKDTree(GV[0]).query(verts[0])
        disp = [1000 * np.linalg.norm((verts[t] - verts[0]) - (GV[t][j] - GV[0][j]), axis=1).mean() for t in range(T)]
        res["route_c"].update(chamfer_mm=float(np.mean(ch)), chamfer_max_mm=float(np.max(ch)),
                              displacement_error_mm=float(np.mean(disp)), gt_jitter_mm=1000 * acceleration(GV))
    if baseline_a and (capture.measure_dir / "hull_00000.ply").exists():
        hulls = [load_mesh(capture.measure_dir / f"hull_{t:05d}.ply") for t in range(T)]
        iouA = np.array([[M.silhouette_iou(c, hulls[t][0], hulls[t][1], capture.read_mask(c.name, t))
                          for c in cams] for t in range(T)])
        res["route_a"] = dict(mean_iou=float(iouA.mean()), min_iou=float(iouA.min()))
        if has_gt:
            chA = [M.chamfer_mm(hulls[t][0], hulls[t][1], GV[t], GF) for t in range(T)]
            res["route_a"].update(chamfer_mm=float(np.mean(chA)), chamfer_max_mm=float(np.max(chA)))

    if loo:
        res["loo"] = leave_one_camera_out(capture, loo_cams, every)

    # ---------------------------------------------------------------- plots
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for k, c in enumerate(cams):
        ax.plot(ev["iou"][:, k], label=c.name)
    ax.set_xlabel("frame"); ax.set_ylabel("silhouette IoU"); ax.set_ylim(min(0.8, ev["iou"].min() - 0.02), 1.0)
    ax.legend(ncol=4, fontsize=8); ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(out / "plots" / "iou_over_time.png", dpi=120); plt.close(fig)
    if has_gt:
        fig, ax = plt.subplots(figsize=(7, 3.2))
        ax.plot(ch, label="Route C (tracked template)")
        if "route_a" in res and "chamfer_mm" in res["route_a"]:
            ax.plot(chA, label="Route A (per-frame hull)")
        ax.set_xlabel("frame"); ax.set_ylabel("Chamfer to ground truth (mm)"); ax.legend(); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(out / "plots" / "chamfer_over_time.png", dpi=120); plt.close(fig)

    # ---------------------------------------------------------------- tables
    for route, d in res.items():
        if route == "loo":
            for k, v in d.items():
                rows.append({"method": f"route_c_loo_{k}", **v})
        else:
            rows.append({"method": route, **d})
    keys = sorted({k for r in rows for k in r if k != "method"})
    with open(out / "metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["method"] + keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    fmt = lambda v: "" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))
    md = ["| method | " + " | ".join(keys) + " |", "|---" * (len(keys) + 1) + "|"]
    md += ["| " + r["method"] + " | " + " | ".join(fmt(r.get(k)) for k in keys) + " |" for r in rows]
    (out / "metrics.md").write_text("\n".join(md) + "\n")
    capture.write_report(out, res)
    return res


def leave_one_camera_out(capture: Capture, cams_out: list[int] | None = None, every: int = 3) -> dict:
    """Track and texture with 3 cameras, evaluate on the 4th (repeat for each camera)."""
    from ..appearance.uv import bake
    from ..template.base import Template
    from ..track.tracker import Tracker
    tpl = Template.load(capture.template_dir)
    cams = capture.cameras()
    out = {}
    for k in (cams_out if cams_out is not None else range(len(cams))):
        train = [i for i in range(len(cams)) if i != k]
        res = Tracker(capture, tpl, cam_subset=train).run()
        app = bake(capture, res["verts"], res["faces"], cam_subset=train)
        ev = evaluate_track(capture, res["verts"], res["faces"], app, cams_idx=[k], every=every)
        out[cams[k].name] = dict(iou=float(ev["iou"].mean()), psnr=ev["psnr"], ssim=ev["ssim"], lpips=ev["lpips"])
    return out
