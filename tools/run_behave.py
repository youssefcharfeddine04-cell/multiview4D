"""
The whole pipeline on one BEHAVE recording, in one command (called by run.sh):

    python tools/run_behave.py --accept-licence                  (first sequence of day 01)
    python tools/run_behave.py --accept-licence --seq boxsmall   (a sequence whose name contains "boxsmall")

1. checks: GPU, the GPU models, ffmpeg (all reported at once). SAM 3.1's weights come from
   the mirror AEmotionStudio/sam3.1 unless MV4D_SAM_CHECKPOINT / MV4D_SAM_REPO say otherwise
2. downloads calibs + one sequence (tools/get_behave_sample.py), unless already there
3. import-behave -> captures/<sequence>
4. masks with the prompts "person" and the object of the sequence (from its name)
5. every object's template set to "rigid" (no TRELLIS / EasyMocap needed)
6. measure, static, template, tracks2d, track, appearance, export, eval

Run it again after a failure: finished steps are skipped (captures/<seq>/progress.json).
Everything printed also goes to captures/<seq>/run_log.txt. At the end (or at a failure),
captures/<seq>_results.zip holds what to send back: logs, reports, previews, metrics, viewer.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import traceback
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

STAGES = ["import", "masks", "templates_rigid", "measure", "static", "template", "tracks2d", "track",
          "appearance", "export", "eval"]

# BEHAVE object names (data/const.py of the BEHAVE repository) -> words SAM 3.1 understands
PROMPTS = {"backpack": "backpack", "basketball": "basketball", "boxlarge": "box", "boxlong": "box",
           "boxmedium": "box", "boxsmall": "box", "boxtiny": "box", "chairblack": "chair", "chairwood": "chair",
           "keyboard": "keyboard", "monitor": "monitor", "plasticcontainer": "plastic container",
           "stool": "stool", "suitcase": "suitcase", "tablesmall": "table", "tablesquare": "table",
           "toolbox": "toolbox", "trashbin": "trash bin", "yogaball": "yoga ball", "yogamat": "yoga mat"}


class Tee:
    def __init__(self, path, stream):
        self.f, self.stream = open(path, "a", encoding="utf-8"), stream

    def write(self, s):
        self.stream.write(s)
        self.f.write(s)
        self.f.flush()

    def flush(self):
        self.stream.flush()


def check_environment() -> list[str]:
    """Everything the GPU run needs; returns the problems found (empty = ready)."""
    problems = []
    try:
        import torch
        if not torch.cuda.is_available():
            problems.append("PyTorch does not see a CUDA GPU (torch.cuda.is_available() is False)")
    except ImportError:
        problems.append("PyTorch is not installed")
    for mod, what in (("sam3", "SAM 3 (github.com/facebookresearch/sam3)"),
                      ("depth_anything_3", "Depth Anything 3 (github.com/ByteDance-Seed/Depth-Anything-3)")):
        try:
            __import__(mod)
        except Exception as e:                                   # noqa: BLE001
            problems.append(f"{what} cannot be imported: {e}")
    if shutil.which("ffmpeg") is None:
        problems.append("ffmpeg is not on the PATH")
    import os
    if os.environ.get("MV4D_SAM_CHECKPOINT"):
        if not Path(os.environ["MV4D_SAM_CHECKPOINT"]).exists():
            problems.append(f"MV4D_SAM_CHECKPOINT={os.environ['MV4D_SAM_CHECKPOINT']} does not exist")
    elif os.environ.get("MV4D_SAM_REPO", "").startswith("facebook/"):
        try:
            from huggingface_hub import get_token
            if not get_token():
                problems.append("MV4D_SAM_REPO is Meta's gated repository: run  huggingface-cli login  first")
        except ImportError:
            problems.append("huggingface_hub is not installed")
    return problems


def prompts_for(seq: str) -> list[str]:
    obj = seq.split("_")[2] if seq.count("_") >= 2 else ""
    return ["person", PROMPTS.get(obj, obj or "object")]


def results_zip(cap_root: Path) -> Path:
    """Small zip to send back: logs, reports, previews, metrics, the viewer (no frames, no masks)."""
    out = cap_root.parent / f"{cap_root.name}_results.zip"
    keep = ("run_log.txt", "progress.json", "import_report.json", "objects.json", "area.json", "sync.json")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in cap_root.rglob("*"):
            r = p.relative_to(cap_root)
            if not p.is_file() or r.parts[0] in ("frames", "masks_raw"):
                continue
            small_image = p.suffix in (".jpg", ".png") and p.stat().st_size < 3 * 2**20 and (
                r.parts[0] in ("area", "eval") or p.name.startswith("contact"))
            if p.name in keep or p.name == "report.json" or r.parts[0] in ("eval", "export") or small_image:
                if p.stat().st_size < 200 * 2**20:
                    z.write(p, str(r))
    return out


def run(cap_root: Path, seq: str | None, prompts: list[str], hooks: dict | None = None, import_args=None) -> bool:
    """Run the steps not yet done. hooks (tests only): stand-ins for the GPU models."""
    from mv4d import pipeline as P
    from mv4d.io import Capture
    hooks = hooks or {}
    cap_root.mkdir(parents=True, exist_ok=True)
    prog_path = cap_root / "progress.json"
    done = json.loads(prog_path.read_text())["done"] if prog_path.exists() else []
    log = Tee(cap_root / "run_log.txt", sys.stdout)
    old = sys.stdout
    sys.stdout = log
    ok = True
    try:
        for step in STAGES:
            if step in done:
                print(f"[skip] {step} (already done)")
                continue
            if step == "import" and import_args is None:
                done.append(step)
                continue
            t0 = time.time()
            print(f"\n===== {step} =====", flush=True)
            if step == "import":
                P.stage_import_behave(**import_args, out=str(cap_root))
            else:
                cap = Capture(cap_root)
                if step == "masks":
                    P.stage_masks(cap, prompts, instance_fn=hooks.get("instance_fn"))
                elif step == "templates_rigid":
                    objs = cap.objects()
                    for o in objs:
                        o["template"] = "rigid"
                    extra = {k: v for k, v in json.loads(cap.objects_path.read_text()).items() if k != "objects"}
                    cap.save_objects(objs, **extra)
                    print(f"{len(objs)} objects: " + ", ".join(f"{o['id']}={o.get('prompt')}" for o in objs))
                elif step == "measure":
                    P.stage_measure(cap, depth_fn=hooks.get("depth_fn"))
                elif step == "static":
                    P.stage_static(cap, depth_fn=hooks.get("depth_fn"))
                elif step == "template":
                    print(P.stage_template(cap))
                elif step == "tracks2d":
                    if "track_fn_for" in hooks:
                        for o in cap.objects():
                            P.stage_tracks2d(cap, [o["id"]], track_fn=hooks["track_fn_for"](o["id"]))
                    else:
                        P.stage_tracks2d(cap)
                elif step == "track":
                    for k, r in P.stage_track(cap, **hooks.get("track_cfg", {})).items():
                        print(f"object {k}: mean IoU {r['mean_iou']:.3f}, min {r['min_iou']:.3f}")
                elif step == "appearance":
                    P.stage_appearance(cap, **hooks.get("appearance_cfg", {}))
                elif step == "export":
                    P.stage_export(cap)
                elif step == "eval":
                    P.stage_eval(cap)
                    print((cap.eval_dir / "metrics.md").read_text())
            done.append(step)
            prog_path.write_text(json.dumps({"sequence": seq, "prompts": prompts, "done": done}, indent=2))
            print(f"[done] {step} in {time.time() - t0:.0f} s", flush=True)
    except Exception:                                            # noqa: BLE001
        ok = False
        print(f"\n!!!!! FAILED at step: {step}\n" + traceback.format_exc())
        print("Fix it (or send captures/*_results.zip), then run the same command again: "
              "finished steps are skipped.")
    finally:
        z = results_zip(cap_root)
        print(f"\nresults to send back: {z}")
        sys.stdout = old
    if ok:
        print(f"\nALL DONE. Open {cap_root / 'export' / 'viewer.html'} in a browser; "
              f"numbers in {cap_root / 'eval' / 'metrics.md'}")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--accept-licence", action="store_true",
                    help="you have read and accept https://virtualhumans.mpi-inf.mpg.de/behave/license.html")
    ap.add_argument("--seq", default="", help="part of a sequence name (e.g. boxsmall); default: first of the day")
    ap.add_argument("--date", default="01", help="recording day 01..07")
    ap.add_argument("--fps", type=float, default=15)
    ap.add_argument("--duration", type=float, default=10, help="seconds of the sequence to reconstruct")
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--skip-checks", action="store_true")
    a = ap.parse_args()

    if not a.skip_checks:
        problems = check_environment()
        if problems:
            print("Not ready yet:\n  - " + "\n  - ".join(problems) + "\nSee RUN.md.")
            sys.exit(1)
    from tools.get_behave_sample import fetch
    seq = fetch(a.date, a.seq, str(ROOT / "data" / "behave"), a.accept_licence)
    if not seq:
        sys.exit(1)
    cap_root = ROOT / "captures" / seq
    import_args = dict(videos=str(ROOT / "data/behave/video"), seq=seq, calibs=str(ROOT / "data/behave/calibs"),
                       fps=a.fps, start=1.0, duration=a.duration, width=a.width)
    sys.exit(0 if run(cap_root, seq, prompts_for(seq), import_args=import_args) else 1)


if __name__ == "__main__":
    main()
