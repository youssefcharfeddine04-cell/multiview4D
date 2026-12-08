"""
Run Hunyuan3D-2mv in its own Python environment (called by mv4d/external/hunyuan3d.py when
`hy3dgen` is not installed next to the pipeline).

    python tools/hy3d_generate.py --front f.png --left l.png --back b.png --right r.png --out mesh.glb

Each image is an RGBA png whose alpha is the object. At least 2 views.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    ap = argparse.ArgumentParser()
    for v in ("front", "left", "back", "right"):
        ap.add_argument(f"--{v}")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    views = {v: getattr(a, v) for v in ("front", "left", "back", "right") if getattr(a, v)}
    from mv4d.external.hunyuan3d import generate_in_process
    print(generate_in_process(views, a.out, a.seed))


if __name__ == "__main__":
    main()
