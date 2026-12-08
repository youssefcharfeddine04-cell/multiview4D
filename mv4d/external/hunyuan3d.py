"""
Hunyuan3D-2mv (Tencent): a 3D shape generated from 2-4 views of an object (GPU, ~6 GB).

Used by the "ai" template: from crops of one object seen by the 4 cameras (front, left,
back, right: the cameras are about 90 degrees apart), it generates a complete mesh,
including the parts no camera sees well. Only the shape model is used; the texture
comes from our own appearance stage.

Repository: https://github.com/Tencent-Hunyuan/Hunyuan3D-2 (package `hy3dgen`), weights
tencent/Hunyuan3D-2mv on Hugging Face, downloaded on first use. Licence: Tencent Hunyuan
3D 2.0 Community License (it does NOT apply in the EU, the UK and South Korea).

Where it runs: in this Python if `hy3dgen` can be imported; otherwise in the Python
named by MV4D_HY3D_PYTHON (a separate environment, see run.sh), through
tools/hy3d_generate.py.

Written against the repository's examples/shape_gen_multiview.py; it could not be run in
the CPU build environment.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

MODEL, SUBFOLDER = "tencent/Hunyuan3D-2mv", "hunyuan3d-dit-v2-mv"
VIEWS = ("front", "left", "back", "right")
_PIPE = {}


def generate_in_process(views: dict[str, str], out: str, seed: int = 0, steps: int = 50,
                        max_faces: int = 10000) -> str:
    """views: {"front" | "left" | "back" | "right": path of an RGBA png (alpha = the object)}."""
    import torch
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
    if "pipe" not in _PIPE:
        _PIPE["pipe"] = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(MODEL, subfolder=SUBFOLDER, variant="fp16")
    from PIL import Image
    images = {k: Image.open(v).convert("RGBA") for k, v in views.items()}
    mesh = _PIPE["pipe"](image=images, num_inference_steps=steps, octree_resolution=380, num_chunks=20000,
                         generator=torch.manual_seed(seed), output_type="trimesh")[0]
    # Hunyuan's raw mesh has ~440k faces: aligning it (72 orientations x 4 CPU renders) and
    # tracking it take hours. ~10k faces is the scale of the hull templates.
    if len(mesh.faces) > max_faces:
        try:
            mesh = mesh.simplify_quadric_decimation(face_count=max_faces)
        except Exception as e:                                   # noqa: BLE001 (needs fast_simplification)
            print(f"warning: mesh not simplified ({e}); pip install fast_simplification", flush=True)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    mesh.export(out)
    return out


def generate_mesh(views: dict[str, Path], out: Path, seed: int = 0) -> Path:
    """Generate a mesh from the views, here or in the separate environment. Returns its path."""
    views = {k: str(v) for k, v in views.items()}
    try:
        import hy3dgen  # noqa: F401
        return Path(generate_in_process(views, str(out), seed))
    except ImportError:
        pass
    python = os.environ.get("MV4D_HY3D_PYTHON")
    if not python:
        raise ImportError("Hunyuan3D-2 is not installed here and MV4D_HY3D_PYTHON is not set (see run.sh)")
    script = Path(__file__).resolve().parents[2] / "tools" / "hy3d_generate.py"
    cmd = [python, str(script), "--out", str(out), "--seed", str(seed)]
    for k, v in views.items():
        cmd += [f"--{k}", v]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not Path(out).exists():
        sys.stderr.write(r.stdout[-2000:] + r.stderr[-4000:])
        raise RuntimeError("Hunyuan3D-2 generation failed (see the error above)")
    return Path(out)
