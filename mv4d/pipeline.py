"""
One function per pipeline stage. The CLI (cli/mv4d.py) calls these; you can
also call them from a notebook. Each stage reads and writes the capture folder,
writes a report.json, and can be re-run on its own.

    synth -> sync -> calib -> masks -> measure -> template -> track -> appearance -> export -> eval
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .io import Capture


def stage_synth(out: str, scene: str = "rigid", frames: int = 30, with_calib: bool = False, **kw) -> Capture:
    from synthetic.make_scene import make_scene
    return Capture(make_scene(Path(out), scene, frames, with_calib=with_calib, **kw))


def stage_sync(cap: Capture, method: str = "audio", fps: float = 30, skip: float = 0.5,
               duration: float | None = None, width: int | None = None) -> dict:
    from .sync import sync_capture
    return sync_capture(cap, method, fps, skip_s=skip, duration_s=duration, width=width)


def stage_board(paper: str = "a4", out: str = "board.pdf") -> Path:
    from .calib.board import PRESETS, save_pdf
    return save_pdf(PRESETS[paper], paper, Path(out))


def stage_calib(cap: Capture, board: str = "a4", same_model: bool = True) -> dict:
    from .calib.export import export_all
    from .calib.extrinsics import calibrate_capture
    rep = calibrate_capture(cap, board, same_model=same_model)
    export_all(cap.cameras(), cap.calib_dir / "export")
    return rep


def stage_masks(cap: Capture, method: str = "background", prompt: str = "person", clicks: str | None = None,
                n_objects: int = 1) -> dict:
    from .masks.stage import run_masks
    return run_masks(cap, method, prompt, clicks, n_objects)


def stage_measure(cap: Capture, depth: str = "none", resolution: int = 128, tolerance: int = 0) -> dict:
    from .measure.stage import run_measure
    return run_measure(cap, depth, resolution, tolerance)


def stage_template(cap: Capture, kind: str = "generic", rest_frame: int = 0, mesh: str | None = None,
                   easymocap: str | None = None, smplx_models: str = "models"):
    from .template.base import Template
    if kind == "generic":
        from .template.generic_hull import GenericHullAdapter
        tpl = GenericHullAdapter().build(cap, rest_frame)
    elif kind == "rigid":
        from .template.rigid_fusion import RigidFusionAdapter
        tpl = RigidFusionAdapter().build(cap, rest_frame)
    elif kind == "ai":
        from .template.ai_template import AITemplateAdapter
        tpl = AITemplateAdapter(mesh).build(cap, rest_frame)
    elif kind == "person":
        from .template.smplx_person import SMPLXPersonAdapter
        if not easymocap:
            raise ValueError("--easymocap folder with EasyMocap SMPL-X outputs is required for --object person")
        tpl = SMPLXPersonAdapter(easymocap, smplx_models).build(cap, rest_frame)
    elif kind == "animal":
        raise NotImplementedError("SMAL animal adapter: stretch goal (see PLAN.md, M6.5)")
    else:
        raise ValueError(kind)
    tpl.save(cap.template_dir)
    cap.write_report(cap.template_dir, dict(adapter=tpl.adapter, motion=tpl.motion, rest_frame=rest_frame,
                                            vertices=len(tpl.verts), faces=len(tpl.faces)))
    return tpl


def stage_tracks2d(cap: Capture, method: str = "lk", n_points: int = 500) -> dict:
    """Optional: 2D point tracks used by the tracker's E_trk term (track/tracks2d.npz)."""
    from .template.base import Template
    from .track.tracks2d import lk_tracks
    tpl = Template.load(cap.template_dir)
    if method == "lk":
        return lk_tracks(cap, tpl, n_points)
    raise NotImplementedError("cotracker: run mv4d.track.tracks2d.cotracker_video on a GPU machine")


def stage_track(cap: Capture, motion: str | None = None, **cfg_kw) -> dict:
    from .template.base import Template
    from .track.tracker import TrackConfig, Tracker, save_result
    tpl = Template.load(cap.template_dir)
    if motion:
        tpl.motion = motion
    res = Tracker(cap, tpl, TrackConfig(**cfg_kw)).run()
    save_result(cap, res)
    return res["report"]


def stage_appearance(cap: Capture, size: int = 1024, gaussians: bool = False) -> dict:
    from .appearance.uv import bake
    verts = np.load(cap.track_dir / "verts.npy")
    faces = np.load(cap.track_dir / "faces.npy")
    app = bake(cap, verts, faces, size)
    out = cap.appearance_dir
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "appearance.npz", **{k: v for k, v in app.items() if isinstance(v, np.ndarray)})
    from .io import write_rgb
    write_rgb(out / "texture.png", app["texture"])
    rep = dict(texture_size=size, seen_fraction=app["seen_fraction"], camera_gains=app["gains"])
    if gaussians:
        from .appearance.gaussians import train
        import torch
        n = len(cap.camera_names())
        model = train(cap, verts, faces, train_cams=list(range(n - 1)))
        torch.save(model.state_dict(), out / "gaussians.pt")
        rep["gaussians"] = "gaussians.pt (trained on all cameras but the last)"
    cap.write_report(out, rep)
    return rep


def stage_export(cap: Capture, smooth: int = 5, fps: float | None = None) -> dict:
    import json
    from .export.glb import write_animated_glb, write_ply_sequence
    from .export.smooth import acceleration, floor_clamp, temporal_smooth
    from .export.viewer import write_viewer
    verts = np.load(cap.track_dir / "verts.npy")
    faces = np.load(cap.track_dir / "faces.npy")
    fps = fps or (json.loads((cap.root / "sync.json").read_text())["fps"] if (cap.root / "sync.json").exists() else 30.0)
    sm = floor_clamp(temporal_smooth(verts, smooth)) if smooth > 1 else verts
    out = cap.export_dir
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "verts_smoothed.npy", sm)
    p = cap.appearance_dir / "appearance.npz"
    app = dict(np.load(p)) if p.exists() else None
    if app is not None:
        glb = write_animated_glb(out / "animation.glb", sm, faces, fps, app["uvs"], app["vmap"], app["uv_faces"], app["texture"])
        colors = app["vertex_colors"]
    else:
        glb = write_animated_glb(out / "animation.glb", sm, faces, fps)
        colors = None
    write_ply_sequence(out / "frames", sm, faces, colors)
    cams = cap.cameras()
    rest = int(np.load(cap.template_dir / "template_info.npz")["rest_frame"])
    photos = [cap.read_frame(c.name, rest) for c in cams]
    write_viewer(out / "viewer.html", glb, cams, photos, fps, target=sm[rest].mean(0))
    rep = dict(fps=fps, smoothing_window=smooth, jitter_before_mm=1000 * acceleration(verts),
               jitter_after_mm=1000 * acceleration(sm), mean_shift_mm=float(1000 * np.linalg.norm(sm - verts, axis=-1).mean()),
               files=["animation.glb", "viewer.html", "frames/"])
    cap.write_report(out, rep)
    return rep


def stage_eval(cap: Capture, loo: bool = False, every: int = 3) -> dict:
    from .eval.stage import run_eval
    return run_eval(cap, loo=loo, every=every)
