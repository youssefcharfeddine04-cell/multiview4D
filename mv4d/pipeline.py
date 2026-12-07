"""
One function per pipeline stage. The CLI (cli/mv4d.py) calls these; you can
also call them from a notebook. Each stage reads and writes the capture folder,
writes a report.json, and can be re-run on its own.

    sync -> calib -> area -> masks -> measure -> static -> template -> tracks2d -> track
         -> appearance -> export -> eval

Only the capture area is rebuilt: the square between the 4 cameras (area.json,
made from the cameras at calibration; the `area` stage changes its size).
Inside it: the moving objects (named with prompts, tracked with templates) and
the still part (floor and objects that never move, found from depth, no names).

From the masks stage on, the scene may contain several objects. objects.json (at
the capture root, written by the masks stage) lists them; every later stage runs
once per object and writes into obj_kk/ sub-folders. Edit objects.json between
the masks and template stages to choose each object's template:
    "person" (+ "easymocap": folder)  |  "ai" (+ "mesh": generated file)  |  "rigid"

GPU models used: SAM 3.1 (masks), Depth Anything 3 (measure), TRELLIS or
Hunyuan3D-2 (ai templates), EasyMocap + SMPL-X (people), CoTracker3 (tracks2d),
gsplat (Gaussians, optional).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .io import Capture


def stage_synth(out: str, scene: str = "multi", frames: int = 30, with_calib: bool = True, **kw) -> Capture:
    """Synthetic test scene with ground truth (no phones needed)."""
    from synthetic.make_scene import make_scene
    return Capture(make_scene(Path(out), scene, frames, with_calib=with_calib, **kw))


def stage_import_behave(videos: str, seq: str, calibs: str, out: str, fps: float = 15.0, start: float = 1.0,
                        duration: float | None = 10.0, width: int | None = 960) -> dict:
    """A BEHAVE recording -> capture folder (replaces sync and calib)."""
    from .importers.behave import import_behave
    return import_behave(Path(videos), seq, Path(calibs), Path(out), fps, start, duration, width)


def stage_sync(cap: Capture, fps: float = 30, skip: float = 0.5, duration: float | None = None,
               width: int | None = None) -> dict:
    from .sync import sync_capture
    return sync_capture(cap, fps, skip_s=skip, duration_s=duration, width=width)


def stage_board(paper: str = "a4", out: str = "board.pdf") -> Path:
    from .calib.board import PRESETS, save_pdf
    return save_pdf(PRESETS[paper], paper, Path(out))


def stage_calib(cap: Capture, board: str = "a4") -> dict:
    from .calib.export import export_all
    from .calib.extrinsics import calibrate_capture
    rep = calibrate_capture(cap, board)
    export_all(cap.cameras(), cap.calib_dir / "export")
    rep["area"] = stage_area(cap)                 # default capture area, check the previews
    return rep


def stage_area(cap: Capture, margin: float = 0.4, height: float = 2.0, frame: int = 0) -> dict:
    """(Re)make area.json from the cameras and draw it on every camera (area/preview_cam_XX.jpg)."""
    from .area import CaptureArea, write_previews
    a = CaptureArea.from_cameras(cap.cameras(), margin, height)
    a.save(cap.root / "area.json")
    write_previews(cap, a, frame)
    return dict(polygon=a.polygon.round(3).tolist(), height=a.height, previews=str(cap.path("area")))


def stage_masks(cap: Capture, prompts: list[str], rest_frame: int = 0, instance_fn=None) -> dict:
    from .masks.stage import run_masks
    return run_masks(cap, prompts, rest_frame, instance_fn=instance_fn)


def stage_measure(cap: Capture, resolution: int = 128, depth_fn=None) -> dict:
    from .measure.stage import run_measure
    return run_measure(cap, resolution, depth_fn=depth_fn)


def stage_static(cap: Capture, n_frames: int = 8, voxel: float = 0.02, depth_fn=None) -> dict:
    """Floor and still objects of the capture area (depth carving, no names)."""
    from .static.stage import run_static
    return run_static(cap, n_frames, voxel, depth_fn=depth_fn)


def _objects(cap: Capture, only: list[int] | None = None) -> list[dict]:
    objs = cap.objects()
    return [o for o in objs if only is None or o["id"] in only]


def build_template(cap: Capture, obj: dict, rest_frame: int, smplx_models: str = "models", track_cfg=None):
    kind = obj.get("template", "ai")
    if kind == "rigid":
        from .template.rigid_fusion import RigidFusionAdapter
        adapter = RigidFusionAdapter(track_cfg=track_cfg)
    elif kind == "ai":
        from .template.ai_template import AITemplateAdapter
        adapter = AITemplateAdapter(obj.get("mesh"))
    elif kind == "person":
        from .template.smplx_person import SMPLXPersonAdapter
        if not obj.get("easymocap"):
            raise ValueError(f'object {obj["id"]}: set "easymocap" (folder of EasyMocap SMPL-X outputs) in objects.json')
        adapter = SMPLXPersonAdapter(obj["easymocap"], smplx_models)
    else:
        raise ValueError(f'object {obj["id"]}: unknown template "{kind}" (person | ai | rigid)')
    return adapter.build(cap, obj["id"], rest_frame)


def stage_template(cap: Capture, only: list[int] | None = None, smplx_models: str = "models") -> dict:
    rest = int(json.loads(cap.objects_path.read_text()).get("rest_frame", 0))
    rep = {}
    for o in _objects(cap, only):
        tpl = build_template(cap, o, rest, smplx_models)
        folder = tpl.save(cap)
        rep[o["id"]] = dict(adapter=tpl.adapter, motion=tpl.motion, rest_frame=rest,
                            vertices=len(tpl.verts), faces=len(tpl.faces))
        cap.write_report(folder, rep[o["id"]])
    return rep


def stage_tracks2d(cap: Capture, only: list[int] | None = None, n_points: int = 400, track_fn=None) -> dict:
    """CoTracker3 point tracks per object (used by the tracker's E_trk term)."""
    from .template.base import Template
    from .track.tracks2d import track_object
    return {o["id"]: track_object(cap, Template.load(cap, o["id"]), n_points, track_fn)
            for o in _objects(cap, only)}


def stage_track(cap: Capture, only: list[int] | None = None, **cfg_kw) -> dict:
    from .template.base import Template
    from .track.tracker import TrackConfig, Tracker, save_result
    rep = {}
    for o in _objects(cap, only):
        res = Tracker(cap, Template.load(cap, o["id"]), TrackConfig(**cfg_kw)).run()
        save_result(cap, res)
        rep[o["id"]] = res["report"]
    return rep


def stage_appearance(cap: Capture, only: list[int] | None = None, size: int = 1024, gaussians: bool = False) -> dict:
    from .appearance.uv import bake
    from .io import write_rgb
    rep = {}
    for o in _objects(cap, only):
        k = o["id"]
        tdir = Capture.obj_dir(cap.track_dir, k)
        verts, faces = np.load(tdir / "verts.npy"), np.load(tdir / "faces.npy")
        app = bake(cap, k, verts, faces, size)
        out = Capture.obj_dir(cap.appearance_dir, k)
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / "appearance.npz", **{a: v for a, v in app.items() if isinstance(v, np.ndarray)})
        write_rgb(out / "texture.png", app["texture"])
        r = dict(texture_size=size, seen_fraction=app["seen_fraction"], camera_gains=app["gains"])
        if gaussians:
            import torch
            from .appearance.gaussians import train
            n = len(cap.camera_names())
            model = train(cap, k, verts, faces, train_cams=list(range(n - 1)))
            torch.save(model.state_dict(), out / "gaussians.pt")
            r["gaussians"] = "gaussians.pt (trained on all cameras but the last)"
        cap.write_report(out, r)
        rep[k] = r
    return rep


def stage_export(cap: Capture, smooth: int = 5, fps: float | None = None) -> dict:
    from .export.glb import write_ply_sequence, write_scene_glb
    from .export.smooth import acceleration, floor_clamp, temporal_smooth
    from .export.viewer import write_viewer
    fps = fps or (json.loads((cap.root / "sync.json").read_text())["fps"] if (cap.root / "sync.json").exists() else 30.0)
    out = cap.export_dir
    out.mkdir(parents=True, exist_ok=True)
    objects, rep = [], {"fps": fps, "smoothing_window": smooth, "objects": {}}
    for o in cap.objects():
        k = o["id"]
        tdir = Capture.obj_dir(cap.track_dir, k)
        if not (tdir / "verts.npy").exists():
            continue
        verts, faces = np.load(tdir / "verts.npy"), np.load(tdir / "faces.npy")
        sm = floor_clamp(temporal_smooth(verts, smooth)) if smooth > 1 else verts
        p = Capture.obj_dir(cap.appearance_dir, k) / "appearance.npz"
        app = dict(np.load(p)) if p.exists() else None
        objects.append(dict(name=f"obj_{k:02d}_{o.get('prompt', '')}", verts=sm, faces=faces, appearance=app))
        write_ply_sequence(Capture.obj_dir(out, k) / "frames", sm, faces, app["vertex_colors"] if app else None)
        np.save(Capture.obj_dir(out, k) / "verts_smoothed.npy", sm)
        rep["objects"][k] = dict(jitter_before_mm=1000 * acceleration(verts), jitter_after_mm=1000 * acceleration(sm),
                                 mean_shift_mm=float(1000 * np.linalg.norm(sm - verts, axis=-1).mean()))
    if not objects:
        raise FileNotFoundError("no tracked objects in track/: run the track stage first")
    from .static.stage import load_static
    still = load_static(cap)                      # floor + still objects (static stage), if run
    rep["still"] = [o["name"] for o in still]
    glb = write_scene_glb(out / "animation.glb", objects + still, fps)
    cams = cap.cameras()
    rest = int(json.loads(cap.objects_path.read_text()).get("rest_frame", 0))
    photos = [cap.read_frame(c.name, rest) for c in cams]
    centre = np.concatenate([o["verts"][rest] for o in objects]).mean(0)
    write_viewer(out / "viewer.html", glb, cams, photos, fps, target=centre)
    rep["files"] = ["animation.glb", "viewer.html", "obj_kk/frames/"]
    cap.write_report(out, rep)
    return rep


def stage_eval(cap: Capture, loo: bool = False, every: int = 3) -> dict:
    from .eval.stage import run_eval
    return run_eval(cap, loo=loo, every=every)
