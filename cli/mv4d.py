"""
MultiView4D command line: one sub-command per pipeline stage.

    python -m cli.mv4d synth      --out captures/synth_multi                (test scene, 2 objects)
    python -m cli.mv4d import-behave --videos data/behave/video --calibs data/behave/calibs \
                                     --seq Date01_Sub01_boxsmall_hand --out captures/behave01   (instead of sync + calib)
    python -m cli.mv4d sync       --capture captures/take01
    python -m cli.mv4d board      --paper a4 --out board_a4.pdf
    python -m cli.mv4d calib      --capture captures/take01 --board a4
    python -m cli.mv4d area       --capture captures/take01 --margin 0.4 --height 2.0   (optional: resize it)
    python -m cli.mv4d masks      --capture captures/take01 --prompts person ball
        -> edit captures/take01/objects.json: template of each object (person | ai | rigid)
    python -m cli.mv4d measure    --capture captures/take01
    python -m cli.mv4d static     --capture captures/take01            (floor + still objects)
    python -m cli.mv4d template   --capture captures/take01
    python -m cli.mv4d tracks2d   --capture captures/take01
    python -m cli.mv4d track      --capture captures/take01
    python -m cli.mv4d appearance --capture captures/take01
    python -m cli.mv4d export     --capture captures/take01
    python -m cli.mv4d eval       --capture captures/take01 [--loo]
    python -m cli.mv4d all        --capture captures/take01            (measure -> eval, objects.json ready)

Only the capture area is rebuilt: the square between the cameras (see area/preview_cam_XX.jpg).

Per-object stages take --objects 1 3 to run only some objects.
Run from the repository root, on a machine with an NVIDIA GPU.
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

    def per_object(s):
        s.add_argument("--capture", required=True)
        s.add_argument("--objects", type=int, nargs="+", help="only these object ids (default: all)")

    s = sub.add_parser("synth", help="make a synthetic test scene with ground truth")
    s.add_argument("--out", required=True)
    s.add_argument("--scene", choices=["multi", "contact", "rigid", "articulated", "soft"], default="multi")
    s.add_argument("--frames", type=int, default=30)
    s.add_argument("--no-calib", action="store_true", help="do not write the true cameras (test calibration)")

    s = sub.add_parser("import-behave", help="BEHAVE recording -> capture folder (replaces sync and calib)")
    s.add_argument("--videos", required=True, help="folder with <seq>.<k>.color.mp4 and <seq>.<k>.time.json")
    s.add_argument("--calibs", required=True, help="BEHAVE calibs folder (intrinsics/, DateXX/config, DateXX/background)")
    s.add_argument("--seq", required=True, help="sequence name, e.g. Date01_Sub01_boxsmall_hand")
    s.add_argument("--out", required=True, help="capture folder to write")
    s.add_argument("--fps", type=float, default=15, help="output frame rate (BEHAVE records at 30)")
    s.add_argument("--start", type=float, default=1.0, help="seconds skipped at the start")
    s.add_argument("--duration", type=float, default=10.0, help="seconds kept (0 = all)")
    s.add_argument("--width", type=int, default=960, help="resize frames to this width (0 = keep 2048)")

    s = sub.add_parser("sync", help="find the clap, export synced frames")
    s.add_argument("--capture", required=True)
    s.add_argument("--fps", type=float, default=30)
    s.add_argument("--skip", type=float, default=0.5, help="seconds dropped after the clap")
    s.add_argument("--duration", type=float)
    s.add_argument("--width", type=int, help="resize frames to this width")

    s = sub.add_parser("board", help="printable ChArUco board (PDF)")
    s.add_argument("--paper", choices=["a4", "a3"], default="a4")
    s.add_argument("--out", default="board.pdf")

    s = sub.add_parser("calib", help="ChArUco calibration of the 4 cameras (lens clips + floor board)")
    s.add_argument("--capture", required=True)
    s.add_argument("--board", default="a4", help="a4 | a3 | synthetic")

    s = sub.add_parser("area", help="the square between the cameras that is rebuilt (area.json + previews)")
    s.add_argument("--capture", required=True)
    s.add_argument("--margin", type=float, default=0.4, help="metres between the cameras and the area")
    s.add_argument("--height", type=float, default=2.0, help="height of the area (m)")
    s.add_argument("--frame", type=int, default=0, help="frame the previews are drawn on")

    s = sub.add_parser("masks", help="SAM 3.1 instance masks, objects matched across cameras")
    s.add_argument("--capture", required=True)
    s.add_argument("--prompts", nargs="+", required=True, help='text prompts, e.g. person ball "red box"')
    s.add_argument("--rest-frame", type=int, default=0, help="a frame where the objects are apart")

    s = sub.add_parser("measure", help="occlusion-aware visual hulls + Depth Anything 3 points, per object")
    s.add_argument("--capture", required=True)
    s.add_argument("--resolution", type=int, default=128)

    s = sub.add_parser("static", help="floor and still objects of the area (depth carving, no prompts)")
    s.add_argument("--capture", required=True)
    s.add_argument("--frames", type=int, default=8, help="frames used, spread over the take")
    s.add_argument("--voxel", type=float, default=0.02, help="voxel size (m)")

    s = sub.add_parser("template", help="one template per object (type from objects.json)")
    per_object(s)
    s.add_argument("--smplx-models", default="models")

    s = sub.add_parser("tracks2d", help="CoTracker3 point tracks per object")
    per_object(s)
    s.add_argument("--points", type=int, default=400)

    s = sub.add_parser("track", help="4D tracking of every object's template")
    per_object(s)
    s.add_argument("--quiet", action="store_true")

    s = sub.add_parser("appearance", help="texture (and optional mesh-bound Gaussians) per object")
    per_object(s)
    s.add_argument("--size", type=int, default=1024)
    s.add_argument("--gaussians", action="store_true", help="train mesh-bound Gaussians (gsplat)")

    s = sub.add_parser("export", help="smoothing, one animated GLB with all objects, PLY frames, viewer")
    s.add_argument("--capture", required=True)
    s.add_argument("--smooth", type=int, default=5, help="temporal smoothing window (frames), 0 = off")

    s = sub.add_parser("eval", help="metrics per object, tables and plots")
    s.add_argument("--capture", required=True)
    s.add_argument("--loo", action="store_true", help="leave-one-camera-out (slow: tracks 4 more times)")

    s = sub.add_parser("all", help="measure -> static -> template -> tracks2d -> track -> appearance -> export -> eval")
    s.add_argument("--capture", required=True)

    a = ap.parse_args(argv)
    if a.cmd == "synth":
        cap = P.stage_synth(a.out, a.scene, a.frames, with_calib=not a.no_calib)
        print(f"wrote {cap.root}")
        return
    if a.cmd == "import-behave":
        _print(P.stage_import_behave(a.videos, a.seq, a.calibs, a.out, a.fps, a.start, a.duration or None,
                                     a.width or None))
        print(f"wrote {a.out}: next, python -m cli.mv4d masks --capture {a.out} --prompts person <object>")
        return
    if a.cmd == "board":
        print(f"wrote {P.stage_board(a.paper, a.out)}")
        return
    cap = Capture(a.capture)
    only = getattr(a, "objects", None)
    if a.cmd == "sync":
        _print(P.stage_sync(cap, a.fps, a.skip, a.duration, a.width))
    elif a.cmd == "calib":
        _print(P.stage_calib(cap, a.board))
    elif a.cmd == "area":
        _print(P.stage_area(cap, a.margin, a.height, a.frame))
    elif a.cmd == "static":
        _print(P.stage_static(cap, a.frames, a.voxel))
    elif a.cmd == "masks":
        _print(P.stage_masks(cap, a.prompts, a.rest_frame))
        print(f"now check the contact sheets in masks/ and set each object's template in {cap.objects_path}")
    elif a.cmd == "measure":
        rep = P.stage_measure(cap, a.resolution)
        print(f"measured {len(rep['frames'])} frames")
    elif a.cmd == "template":
        _print(P.stage_template(cap, only, a.smplx_models))
    elif a.cmd == "tracks2d":
        _print(P.stage_tracks2d(cap, only, a.points))
    elif a.cmd == "track":
        for k, rep in P.stage_track(cap, only, verbose=not a.quiet).items():
            print(f"object {k}: mean IoU {rep['mean_iou']:.3f}, min {rep['min_iou']:.3f}, {rep['seconds']:.0f} s")
    elif a.cmd == "appearance":
        _print(P.stage_appearance(cap, only, a.size, a.gaussians))
    elif a.cmd == "export":
        _print(P.stage_export(cap, a.smooth))
    elif a.cmd == "eval":
        _print(P.stage_eval(cap, a.loo))
        print((cap.eval_dir / "metrics.md").read_text())
    elif a.cmd == "all":
        if not cap.objects_path.exists():
            raise SystemExit("run the masks stage first, then set each object's template in objects.json")
        P.stage_measure(cap)
        P.stage_static(cap)
        P.stage_template(cap)
        P.stage_tracks2d(cap)
        P.stage_track(cap)
        P.stage_appearance(cap)
        P.stage_export(cap)
        P.stage_eval(cap)
        print((cap.eval_dir / "metrics.md").read_text())


if __name__ == "__main__":
    main()
