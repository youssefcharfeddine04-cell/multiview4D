"""
Integration tests on small synthetic scenes (about 1-2 minutes on a laptop CPU).
Run:  python -m pytest -q tests/test_pipeline.py
"""
import numpy as np

from mv4d import pipeline as P
from mv4d.cameras import load_cameras, rotation_angle_deg
from mv4d.io import Capture


def test_charuco_calibration_on_synthetic_rig(tmp_path):
    cap = P.stage_synth(str(tmp_path / "calib"), "rigid", frames=1)
    P.stage_calib(cap, "synthetic")
    gt = load_cameras(cap.path("gt", "cameras.json"))
    for g, e in zip(gt, cap.cameras()):
        assert rotation_angle_deg(g.R, e.R) < 0.5
        assert np.linalg.norm(g.center - e.center) < 0.015          # 1.5 cm
    assert (cap.calib_dir / "export" / "colmap" / "sparse" / "0" / "images.txt").exists()


def test_end_to_end_small_rigid_scene(tmp_path):
    cap = P.stage_synth(str(tmp_path / "e2e"), "rigid", frames=5, with_calib=True, width=640, height=480, lens=False)
    P.stage_masks(cap, "background")
    P.stage_measure(cap, resolution=64)
    P.stage_template(cap, "generic")
    rep = P.stage_track(cap, motion="rigid", levels=(0.25, 0.5), iters=(40, 25), global_sweeps=0, verbose=False)
    assert rep["mean_iou"] > 0.8          # small images + coarse generic template: a smoke test
    P.stage_appearance(cap, size=256)
    P.stage_export(cap)
    assert (cap.export_dir / "animation.glb").exists() and (cap.export_dir / "viewer.html").exists()
    res = P.stage_eval(cap, every=2)
    assert res["route_c"]["mean_iou"] > 0.8
    assert (cap.eval_dir / "metrics.md").exists()
