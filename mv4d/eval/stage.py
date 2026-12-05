"""
M10b - Evaluation stage: tables and plots for one capture, per object.

What is measured
----------------
1. Silhouette IoU of each tracked object, per camera and frame. Pixels where
   ANOTHER object is in front are left out (the object may be hidden there).
2. Image quality of the whole scene re-rendered into the cameras (all objects,
   textured, nearest one in front): PSNR, SSIM, LPIPS (if installed) inside the
   bounding box of the objects. With --loo, every object is re-tracked and
   re-textured WITHOUT one camera and the scene is rendered into that camera:
   the honest test (leave-one-camera-out).
3. If ground truth exists (synthetic scenes): each object is matched to its true
   object (largest mask overlap), then Chamfer distance to the true surface and
   displacement error of surface points (does vertex i follow the same point?).
4. Jitter (mean vertex acceleration), tracking time.
5. Route A baseline: the per-frame, occlusion-aware visual hull of each object
   (IoU, Chamfer) on the same data.
6. Still part (if the static stage ran and ground truth exists): Chamfer of each
   true still object inside the area to the nearest rebuilt one, and whether
   still things OUTSIDE the area were left out as they should be.

Outputs: eval/metrics.md, eval/metrics.csv, eval/plots/*.png, eval/report.json
"""
from __future__ import annotations

import csv

import cv2
import numpy as np

from ..export.smooth import acceleration
from ..io import Capture, load_mesh
from . import metrics as M


def load_objects(capture: Capture, ids=None) -> dict:
    """{obj: {"verts", "faces", "appearance"}} for every tracked object."""
    out = {}
    for k in ids or capture.object_ids():
        d = Capture.obj_dir(capture.track_dir, k)
        if not (d / "verts.npy").exists():
            continue
        p = Capture.obj_dir(capture.appearance_dir, k) / "appearance.npz"
        out[k] = dict(verts=np.load(d / "verts.npy"), faces=np.load(d / "faces.npy"),
                      appearance=dict(np.load(p)) if p.exists() else None)
    return out


def object_ious(capture: Capture, obj: int, verts, faces, cams_idx=None) -> np.ndarray:
    """(T, n_cams) silhouette IoU of one object, ignoring pixels of other objects."""
    cams = capture.cameras()
    idx = cams_idx if cams_idx is not None else range(len(cams))
    out = []
    for t in range(len(verts)):
        row = []
        for k in idx:
            lab = capture.read_labels(cams[k].name, t)
            row.append(M.silhouette_iou(cams[k], verts[t], faces, lab == obj, ignore=(lab > 0) & (lab != obj)))
        out.append(row)
    return np.array(out)


def image_quality(capture: Capture, objects: dict, cams_idx=None, every: int = 3) -> dict:
    """PSNR / SSIM / LPIPS of the re-rendered scene (all objects) against the real images."""
    cams = capture.cameras()
    idx = cams_idx if cams_idx is not None else range(len(cams))
    T = len(next(iter(objects.values()))["verts"])
    ps, ss, lp = [], [], []
    for t in range(0, T, every):
        for k in idx:
            c = cams[k]
            real = capture.read_frame(c.name, t)
            scene = [(o["verts"][t], o["faces"], o["appearance"]) for o in objects.values()]
            img, m = M.render_scene(c, scene, real)
            a, b = M.bbox_crop(img, real, mask=m | (capture.read_labels(c.name, t) > 0))
            ps.append(M.psnr(a, b))
            ss.append(M.ssim(a, b))
            l = M.lpips_distance(a, b)
            if l is not None:
                lp.append(l)
    return dict(psnr=float(np.mean(ps)), ssim=float(np.mean(ss)), lpips=float(np.mean(lp)) if lp else None)


def match_ground_truth(capture: Capture, ids, frames) -> dict:
    """Our object id -> true object id, by the largest overlap of masks with the true masks."""
    import json
    gt_ids = [o["id"] for o in json.loads(capture.path("gt", "objects.json").read_text())["objects"]]
    votes = np.zeros((len(ids), len(gt_ids)))
    for t in frames:
        for c in capture.camera_names():
            ours = capture.read_labels(c, t)
            gt = cv2.imread(str(capture.path("gt", "masks", c, f"frame_{t:05d}.png")), cv2.IMREAD_UNCHANGED)
            for i, k in enumerate(ids):
                for j, g in enumerate(gt_ids):
                    votes[i, j] += ((ours == k) & (gt == g)).sum()
    return {k: gt_ids[int(np.argmax(votes[i]))] for i, k in enumerate(ids)}


def run_eval(capture: Capture, loo: bool = False, loo_cams: list[int] | None = None,
             baseline_a: bool = True, every: int = 3) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = capture.eval_dir
    (out / "plots").mkdir(parents=True, exist_ok=True)
    objects = load_objects(capture)
    if not objects:
        raise FileNotFoundError("no tracked objects in track/: run the track stage first")
    cams = capture.cameras()
    T = len(next(iter(objects.values()))["verts"])
    has_gt = capture.path("gt", "objects.json").exists()
    gt_of = match_ground_truth(capture, list(objects), range(0, T, max(1, T // 6))) if has_gt else {}

    res = {"scene": image_quality(capture, objects, every=every), "objects": {}}
    fig_iou, ax_iou = plt.subplots(figsize=(7, 3.2))
    fig_ch, ax_ch = plt.subplots(figsize=(7, 3.2))
    for k, o in objects.items():
        v, f = o["verts"], o["faces"]
        ious = object_ious(capture, k, v, f)
        rep = capture.read_report(Capture.obj_dir(capture.track_dir, k))
        r = {"route_c": dict(mean_iou=float(ious.mean()), min_iou=float(ious.min()),
                             jitter_mm=1000 * acceleration(v), track_seconds=rep.get("seconds"))}
        ax_iou.plot(ious.mean(1), label=f"obj {k}")
        if has_gt:
            g = gt_of[k]
            gdir = capture.path("gt", f"obj_{g:02d}")
            GV, GF = np.load(gdir / "verts.npy"), np.load(gdir / "faces.npy")
            ch = [M.chamfer_mm(v[t], f, GV[t], GF) for t in range(T)]
            from scipy.spatial import cKDTree
            _, j = cKDTree(GV[0]).query(v[0])
            disp = [1000 * np.linalg.norm((v[t] - v[0]) - (GV[t][j] - GV[0][j]), axis=1).mean() for t in range(T)]
            r["gt_object"] = g
            r["route_c"].update(chamfer_mm=float(np.mean(ch)), chamfer_max_mm=float(np.max(ch)),
                                displacement_error_mm=float(np.mean(disp)))
            ax_ch.plot(ch, label=f"obj {k}, Route C")
        hdir = Capture.obj_dir(capture.measure_dir, k)
        if baseline_a and (hdir / "hull_00000.ply").exists():
            hulls = [load_mesh(hdir / f"hull_{t:05d}.ply") for t in range(T)]
            iouA = np.array([[M.silhouette_iou(c, hulls[t][0], hulls[t][1], (lab := capture.read_labels(c.name, t)) == k,
                                               ignore=(lab > 0) & (lab != k)) for c in cams] for t in range(T)])
            r["route_a"] = dict(mean_iou=float(iouA.mean()), min_iou=float(iouA.min()))
            if has_gt:
                chA = [M.chamfer_mm(hulls[t][0], hulls[t][1], GV[t], GF) for t in range(T)]
                r["route_a"].update(chamfer_mm=float(np.mean(chA)), chamfer_max_mm=float(np.max(chA)))
                ax_ch.plot(chA, "--", label=f"obj {k}, Route A")
        res["objects"][k] = r

    if loo:
        res["loo"] = leave_one_camera_out(capture, list(objects), loo_cams, every)
    if has_gt and (capture.static_dir / "report.json").exists():
        res["still"] = eval_still(capture)

    # ---------------------------------------------------------------- plots
    ax_iou.set_xlabel("frame"); ax_iou.set_ylabel("silhouette IoU (mean over cameras)")
    ax_iou.legend(fontsize=8); ax_iou.grid(alpha=0.3); fig_iou.tight_layout()
    fig_iou.savefig(out / "plots" / "iou_over_time.png", dpi=120)
    if has_gt:
        ax_ch.set_xlabel("frame"); ax_ch.set_ylabel("Chamfer to ground truth (mm)")
        ax_ch.legend(fontsize=8); ax_ch.grid(alpha=0.3); fig_ch.tight_layout()
        fig_ch.savefig(out / "plots" / "chamfer_over_time.png", dpi=120)
    plt.close(fig_iou); plt.close(fig_ch)

    # ---------------------------------------------------------------- tables
    rows = [{"method": "scene (all objects)", **res["scene"]}]
    for k, r in res["objects"].items():
        for route in ("route_c", "route_a"):
            if route in r:
                rows.append({"method": f"obj {k} {route}", **r[route]})
    for cam, d in res.get("loo", {}).items():
        rows.append({"method": f"loo {cam}", **d})
    for name, d in res.get("still", {}).items():
        if isinstance(d, dict) and "chamfer_mm" in d:
            rows.append({"method": f"still {name}", "chamfer_mm": d["chamfer_mm"]})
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


def eval_still(capture: Capture) -> dict:
    """Still things against the ground truth (synthetic scenes)."""
    import json
    rebuilt = [load_mesh(p) for p in sorted(capture.static_dir.glob("still_*.ply"))]
    out = {"rebuilt_objects": len(rebuilt)}
    for d in json.loads(capture.path("gt", "static.json").read_text()):
        g = capture.path("gt", "static", d["name"])
        GV, GF = np.load(g / "verts.npy"), np.load(g / "faces.npy")
        if d["inside_area"]:
            ch = [M.chamfer_mm(v, f, GV, GF) for v, f in rebuilt]
            out[d["name"]] = dict(inside_area=True, chamfer_mm=float(min(ch)) if ch else None)
        else:
            from scipy.spatial import cKDTree
            near = [float(cKDTree(GV).query(v)[0].min()) for v, f in rebuilt]
            out[d["name"]] = dict(inside_area=False, left_out=all(x > 0.1 for x in near))
    return out


def leave_one_camera_out(capture: Capture, ids, cams_out: list[int] | None = None, every: int = 3) -> dict:
    """Track and texture every object with 3 cameras, evaluate the scene on the 4th (for each camera)."""
    from ..appearance.uv import bake
    from ..template.base import Template
    from ..track.tracker import Tracker
    cams = capture.cameras()
    out = {}
    for k in (cams_out if cams_out is not None else range(len(cams))):
        train = [i for i in range(len(cams)) if i != k]
        objs, ious = {}, []
        for obj in ids:
            res = Tracker(capture, Template.load(capture, obj), cam_subset=train).run()
            objs[obj] = dict(verts=res["verts"], faces=res["faces"],
                             appearance=bake(capture, obj, res["verts"], res["faces"], cam_subset=train))
            ious.append(object_ious(capture, obj, res["verts"], res["faces"], cams_idx=[k]).mean())
        q = image_quality(capture, objs, cams_idx=[k], every=every)
        out[cams[k].name] = dict(iou=float(np.mean(ious)), **q)
    return out
