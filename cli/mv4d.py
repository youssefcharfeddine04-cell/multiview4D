"""
MultiView4D command line: one sub-command per pipeline stage.

    python -m cli.mv4d synth      --out captures/synth_rigid --scene rigid
    python -m cli.mv4d sync       --capture captures/take01
    python -m cli.mv4d board      --paper a4 --out board_a4.pdf
    python -m cli.mv4d calib      --capture captures/take01 --board a4
    python -m cli.mv4d masks      --capture captures/take01 --method background
    python -m cli.mv4d measure    --capture captures/take01 [--depth da3]
    python -m cli.mv4d template   --capture captures/take01 --object generic --rest-frame 0
    python -m cli.mv4d tracks2d   --capture captures/take01        (optional)
    python -m cli.mv4d track      --capture captures/take01
    python -m cli.mv4d appearance --capture captures/take01
    python -m cli.mv4d export     --capture captures/take01
    python -m cli.mv4d eval       --capture captures/take01 [--loo]
    python -m cli.mv4d all        --capture captures/take01 --object generic

Run from the repository root.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mv4d import pipeline as P          # noqa: E402
from mv4d.io import Capture             # noqa: E402


def _print(d):
    print(json.dumps(d, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))[:4000])


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mv4d", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("synth", help="make a synthetic test scene with ground truth")
    s.add_argument("--out", required=True)
    s.add_argument("--scene", choices=["rigid", "articulated", "soft"], default="rigid")
    s.add_argument("--frames", type=int, default=30)
    s.add_argument("--with-calib", action="store_true", help="write the true cameras to calib/ (skip calibration)")

    s = sub.add_parser("sync", help="find the clap, export synced frames")
    s.add_argument("--capture", required=True)
    s.add_argument("--method", choices=["audio", "flash"], default="audio")
    s.add_argument("--fps", type=float, default=30)
    s.add_argument("--skip", type=float, default=0.5, help="seconds dropped after the clap")
    s.add_argument("--duration", type=float)
    s.add_argument("--width", type=int, help="resize frames to this width")

    s = sub.add_parser("board", help="printable ChArUco board (PDF)")
    s.add_argument("--paper", choices=["a4", "a3"], default="a4")
    s.add_argument("--out", default="board.pdf")

    s = sub.add_parser("calib", help="ChArUco calibration of the 4 cameras")
    s.add_argument("--capture", required=True)
    s.add_argument("--board", default="a4", help="a4 | a3 | synthetic")
    s.add_argument("--different-phones", action="store_true", help="do not share one focal length between cameras")

    s = sub.add_parser("masks", help="object masks for every frame")
    s.add_argument("--capture", required=True)
    s.add_argument("--method", choices=["background", "sam3", "sam2", "gt"], default="background")
    s.add_argument("--prompt", default="person", help="text prompt for SAM 3")
    s.add_argument("--clicks", help="JSON file with SAM 2 clicks per camera")
    s.add_argument("--objects", type=int, default=1, help="number of separate objects to keep")

    s = sub.add_parser("measure", help="visual hull (+ fused depth points) per frame")
    s.add_argument("--capture", required=True)
    s.add_argument("--depth", choices=["none", "da3", "gt"], default="none")
    s.add_argument("--resolution", type=int, default=128)
    s.add_argument("--tolerance", type=int, default=0, help="cameras a voxel may disagree with")

    s = sub.add_parser("template", help="build the object template at the rest frame")
    s.add_argument("--capture", required=True)
    s.add_argument("--object", dest="kind", choices=["generic", "rigid", "ai", "person", "animal"], default="generic")
    s.add_argument("--rest-frame", type=int, default=0)
    s.add_argument("--mesh", help="generated mesh for --object ai (TRELLIS / Hunyuan3D-2 output)")
    s.add_argument("--easymocap", help="EasyMocap SMPL-X output folder for --object person")
    s.add_argument("--smplx-models", default="models")

    s = sub.add_parser("tracks2d", help="optional 2D point tracks (optical flow) for the tracker")
    s.add_argument("--capture", required=True)
    s.add_argument("--method", choices=["lk", "cotracker"], default="lk")
    s.add_argument("--points", type=int, default=500)

    s = sub.add_parser("track", help="4D tracking of the template")
    s.add_argument("--capture", required=True)
    s.add_argument("--motion", choices=["rigid", "graph", "smplx"], help="override the template's motion model")
    s.add_argument("--quiet", action="store_true")

    s = sub.add_parser("appearance", help="texture (and optional mesh-bound Gaussians)")
    s.add_argument("--capture", required=True)
    s.add_argument("--size", type=int, default=1024)
    s.add_argument("--gaussians", action="store_true", help="train mesh-bound Gaussians (GPU, gsplat)")

    s = sub.add_parser("export", help="smoothing, animated GLB, PLY frames, viewer")
    s.add_argument("--capture", required=True)
    s.add_argument("--smooth", type=int, default=5, help="temporal smoothing window (frames), 0 = off")

    s = sub.add_parser("eval", help="metrics, tables and plots")
    s.add_argument("--capture", required=True)
    s.add_argument("--loo", action="store_true", help="leave-one-camera-out (slow: tracks 4 more times)")

    s = sub.add_parser("all", help="calib (if needed) -> masks -> measure -> template -> track -> appearance -> export -> eval")
    s.add_argument("--capture", required=True)
    s.add_argument("--object", dest="kind", choices=["generic", "rigid", "ai", "person"], default="generic")
    s.add_argument("--board", default="a4")
    s.add_argument("--masks", choices=["background", "sam3", "sam2", "gt"], default="background")
    s.add_argument("--depth", choices=["none", "da3", "gt"], default="none")
    s.add_argument("--rest-frame", type=int, default=0)
    s.add_argument("--mesh")

    a = ap.parse_args(argv)
    if a.cmd == "synth":
        cap = P.stage_synth(a.out, a.scene, a.frames, a.with_calib)
        print(f"wrote {cap.root}")
        return
    if a.cmd == "board":
        print(f"wrote {P.stage_board(a.paper, a.out)}")
        return
    cap = Capture(a.capture)
    if a.cmd == "sync":
        _print(P.stage_sync(cap, a.method, a.fps, a.skip, a.duration, a.width))
    elif a.cmd == "calib":
        _print(P.stage_calib(cap, a.board, not a.different_phones))
    elif a.cmd == "masks":
        _print(P.stage_masks(cap, a.method, a.prompt, a.clicks, a.objects))
    elif a.cmd == "measure":
        rep = P.stage_measure(cap, a.depth, a.resolution, a.tolerance)
        print(f"measured {len(rep['frames'])} frames")
    elif a.cmd == "template":
        tpl = P.stage_template(cap, a.kind, a.rest_frame, a.mesh, a.easymocap, a.smplx_models)
        print(f"template: {tpl.adapter}, {len(tpl.verts)} vertices, motion = {tpl.motion}")
    elif a.cmd == "tracks2d":
        _print(P.stage_tracks2d(cap, a.method, a.points))
    elif a.cmd == "track":
        rep = P.stage_track(cap, a.motion, verbose=not a.quiet)
        print(f"mean IoU {rep['mean_iou']:.3f}, min {rep['min_iou']:.3f}, {rep['seconds']:.0f} s")
    elif a.cmd == "appearance":
        _print(P.stage_appearance(cap, a.size, a.gaussians))
    elif a.cmd == "export":
        _print(P.stage_export(cap, a.smooth))
    elif a.cmd == "eval":
        _print(P.stage_eval(cap, a.loo))
        print((cap.eval_dir / "metrics.md").read_text())
    elif a.cmd == "all":
        if not (cap.calib_dir / "cameras.json").exists():
            P.stage_calib(cap, a.board)
        P.stage_masks(cap, a.masks)
        P.stage_measure(cap, a.depth)
        P.stage_template(cap, a.kind, a.rest_frame, a.mesh)
        P.stage_track(cap)
        P.stage_appearance(cap)
        P.stage_export(cap)
        P.stage_eval(cap)
        print((cap.eval_dir / "metrics.md").read_text())


if __name__ == "__main__":
    main()
