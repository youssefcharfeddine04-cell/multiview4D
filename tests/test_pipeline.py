"""
Integration tests on small synthetic scenes (a few minutes on a laptop CPU).
Run:  python -m pytest -q tests/test_pipeline.py

The GPU models (SAM 3.1, Depth Anything 3, CoTracker3) are replaced by stand-ins
built from the scene's ground truth (tests/fakes.py), passed through the same
hooks the models use. Everything around the models is the real pipeline code.
"""
import numpy as np
import pytest

from mv4d import pipeline as P
from mv4d.cameras import load_cameras, rotation_angle_deg
from mv4d.io import Capture
from tests.fakes import fake_depth, fake_sam, fake_tracker, gt_objects


@pytest.fixture(scope="module")
def multi(tmp_path_factory):
    """Two objects that pass in front of each other, masked by fake SAM (ids shuffled per camera),
    a still stool inside the capture area and a pillar outside it."""
    cap = P.stage_synth(str(tmp_path_factory.mktemp("multi") / "scene"), "multi", frames=8,
                        width=480, height=360, lens=False)
    P.stage_masks(cap, ["box", "cylinder"], rest_frame=0, instance_fn=fake_sam(cap, seed=3))
    return cap


def _gt_labels(cap, cam, t):
    import cv2
    return cv2.imread(str(cap.path("gt", "masks", cam, f"frame_{t:05d}.png")), cv2.IMREAD_UNCHANGED)


def test_charuco_calibration_on_synthetic_rig(tmp_path):
    cap = P.stage_synth(str(tmp_path / "calib"), "rigid", frames=1, with_calib=False)
    P.stage_calib(cap, "synthetic")
    gt = load_cameras(cap.path("gt", "cameras.json"))
    for g, e in zip(gt, cap.cameras()):
        assert rotation_angle_deg(g.R, e.R) < 0.5
        assert np.linalg.norm(g.center - e.center) < 0.015          # 1.5 cm
    assert (cap.calib_dir / "export" / "colmap" / "sparse" / "0" / "images.txt").exists()


def test_objects_matched_across_cameras(multi):
    """The same object must get the same id in every camera and frame."""
    from mv4d.eval.stage import match_ground_truth
    T = multi.num_frames()
    assert multi.object_ids() == [1, 2]
    gt_of = match_ground_truth(multi, [1, 2], range(T))
    assert sorted(gt_of.values()) == [1, 2]
    agree = total = 0
    for c in multi.camera_names():
        for t in range(T):
            ours, gt = multi.read_labels(c, t), _gt_labels(multi, c, t)
            for k, g in gt_of.items():
                agree += ((ours == k) & (gt == g)).sum()
            total += (gt > 0).sum()
    assert agree / total > 0.98


def test_objects_matched_when_they_touch_in_every_frame(tmp_path):
    """A box pressed against the cylinder for the whole take: the hull is one blob in every
    frame, and the ids must still be matched (voxels painted by each camera)."""
    import cv2
    from mv4d.eval.stage import match_ground_truth
    cap = P.stage_synth(str(tmp_path / "contact"), "contact", frames=8, width=480, height=360, lens=False)
    rep = P.stage_masks(cap, ["box", "cylinder"], rest_frame=0, instance_fn=fake_sam(cap, seed=3))
    assert rep["n_objects"] == 2
    gt_of = match_ground_truth(cap, [1, 2], range(cap.num_frames()))
    assert sorted(gt_of.values()) == [1, 2]
    agree = total = 0
    for c in cap.camera_names():
        for t in range(cap.num_frames()):
            ours, gt = cap.read_labels(c, t), _gt_labels(cap, c, t)
            for k, g in gt_of.items():
                agree += ((ours == k) & (gt == g)).sum()
            total += (gt > 0).sum()
    assert agree / total > 0.98


def test_occlusion_aware_hulls_keep_hidden_parts(multi):
    """Each object's hull must contain its true surface, even where the other object hides it."""
    from mv4d.eval.stage import match_ground_truth
    from mv4d.measure.hull import object_hulls
    cams = multi.cameras()
    gt_of = match_ground_truth(multi, [1, 2], range(multi.num_frames()))
    for t in range(multi.num_frames()):
        hulls = object_hulls(cams, [multi.read_labels(c.name, t) for c in cams], [1, 2], resolution=64)
        for k, g in gt_of.items():
            V = np.load(multi.path("gt", f"obj_{g:02d}", "verts.npy"))[t]
            assert hulls[k].contains(V, margin_vox=1).mean() > 0.95


def test_end_to_end_two_objects(multi):
    P.stage_measure(multi, resolution=64, depth_fn=fake_depth(multi))
    rep = P.stage_static(multi, n_frames=4, depth_fn=fake_depth(multi))
    assert len(rep["objects"]) == 1                  # the stool inside the area; the pillar outside is left out
    rep = multi.read_report(multi.measure_dir)
    for k in ("1", "2"):
        a = rep["objects"][k] if k in rep.get("objects", {}) else None
        assert (Capture.obj_dir(multi.measure_dir, int(k)) / "points_00000.ply").exists(), a
    from mv4d.eval.stage import match_ground_truth
    from mv4d.io import save_mesh
    from mv4d.template.base import Template
    from mv4d.track.tracker import TrackConfig
    gt_of = match_ground_truth(multi, [1, 2], range(multi.num_frames()))
    kind = {o["id"]: o["kind"] for o in gt_objects(multi)}
    objs = multi.objects()
    for o in objs:
        g = gt_of[o["id"]]
        if kind[g] == "crossing":                    # the box: rigid fusion
            o["template"] = "rigid"
        else:                                        # the bending cylinder: "ai" template. Stand-in for the
            o["template"] = "ai"                     # TRELLIS mesh: the true shape, moved and resized
            V = np.load(multi.path("gt", f"obj_{g:02d}", "verts.npy"))[0]
            F = np.load(multi.path("gt", f"obj_{g:02d}", "faces.npy"))
            o["mesh"] = str(multi.root / "generated.ply")
            save_mesh(o["mesh"], (V - V.mean(0)) * 3.0 + [1, 2, 3], F)
    multi.save_objects(objs, rest_frame=0)
    fast = dict(levels=(0.25, 0.5), iters=(40, 25), global_sweeps=0, verbose=False)
    for o in objs:
        tpl = P.build_template(multi, o, 0, track_cfg=TrackConfig(**fast))
        tpl.save(multi)
        if o["template"] == "ai":
            assert tpl.data["alignment_iou"] > 0.85
    for k, g in gt_of.items():
        tpl = Template.load(multi, k)
        P.stage_tracks2d(multi, [k], n_points=100, track_fn=fake_tracker(multi, g, tpl.verts))
    reps = P.stage_track(multi, **fast)
    for k, r in reps.items():
        assert r["mean_iou"] > 0.85, (k, r["mean_iou"])
    P.stage_appearance(multi, size=256)
    P.stage_export(multi)
    assert (multi.export_dir / "animation.glb").exists() and (multi.export_dir / "viewer.html").exists()
    res = P.stage_eval(multi, every=4)
    assert res["still"]["stool"]["chamfer_mm"] < 20
    assert res["still"]["pillar"]["left_out"]
    import pygltflib
    g = pygltflib.GLTF2().load(str(multi.export_dir / "animation.glb"))
    assert {"floor", "still_01"} <= {n.name for n in g.nodes}
    for k, r in res["objects"].items():
        assert r["route_c"]["mean_iou"] > 0.85
        assert r["route_c"]["chamfer_mm"] < r["route_a"]["chamfer_mm"]      # beats the per-frame hull
        assert r["route_c"]["chamfer_mm"] < 20
    assert (multi.eval_dir / "metrics.md").exists()


def test_ai_template_generated_automatically(multi):
    """The "ai" template without a mesh: crops -> named views -> generator -> alignment.
    Stand-in for Hunyuan3D-2mv: the true shape, turned, resized and moved (runs after the
    end-to-end test, which measured the hulls)."""
    from scipy.spatial.transform import Rotation
    from mv4d.eval.stage import match_ground_truth
    from mv4d.io import save_mesh
    from mv4d.template.ai_template import AITemplateAdapter
    gt_of = match_ground_truth(multi, [1, 2], range(multi.num_frames()))
    kind = {o["id"]: o["kind"] for o in gt_objects(multi)}
    k = next(k for k, g in gt_of.items() if kind[g] == "articulated")
    g = gt_of[k]
    V = np.load(multi.path("gt", f"obj_{g:02d}", "verts.npy"))[0]
    F = np.load(multi.path("gt", f"obj_{g:02d}", "faces.npy"))
    seen = {}

    def fake_generator(views, out):
        seen.update(views)
        R = Rotation.from_euler("y", 90, degrees=True).as_matrix()
        save_mesh(out, ((V - V.mean(0)) @ R.T) * 2.5, F)
        return out

    tpl = AITemplateAdapter(generator=fake_generator).build(multi, k, 0)
    assert "front" in seen and len(seen) >= 2 and all(p.exists() for p in seen.values())
    assert tpl.motion == "graph" and float(tpl.data["alignment_iou"]) > 0.85


def test_ai_template_falls_back_to_hull(multi, monkeypatch):
    """If the generator is not available, the template stage still produces a template."""
    import mv4d.external.hunyuan3d as h
    monkeypatch.setattr(h, "generate_mesh", lambda views, out: (_ for _ in ()).throw(ImportError("no hy3dgen")))
    tpl = P.build_template(multi, {"id": 1, "template": "ai"}, 0)
    assert tpl.adapter == "hull" and tpl.motion == "graph" and "no hy3dgen" in str(tpl.data["fallback_reason"])
