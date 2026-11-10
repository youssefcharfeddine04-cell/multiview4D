"""
Adapters for Meta's Segment Anything video models (GPU). NOT tested in the CPU
build environment: check each repository's README for the current API before
the first run, and adjust only this file if names changed.

SAM 3 / 3.1 : text prompt ("person", "teddy bear") -> masks tracked through the video.
              https://github.com/facebookresearch/sam3 (weights gated on Hugging Face:
              request access to facebook/sam3.1). Needs Python >= 3.12, PyTorch >= 2.7, CUDA >= 12.6.
SAM 2       : click prompts on the first frame -> masks propagated through the video.
              https://github.com/facebookresearch/sam2 (Apache 2.0).

Both expect a folder of JPEG frames named by number, so we write a temporary copy.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np


def _jpeg_folder(frame_paths: list[Path], tmp: Path) -> Path:
    for i, p in enumerate(frame_paths):
        cv2.imwrite(str(tmp / f"{i:05d}.jpg"), cv2.imread(str(p)), [cv2.IMWRITE_JPEG_QUALITY, 95])
    return tmp


def sam2_video(frame_paths: list[Path], points: list[list[float]], labels: list[int],
               checkpoint: str, model_cfg: str, device: str = "cuda") -> list[np.ndarray]:
    """SAM 2: clicks on frame 0 (label 1 = object, 0 = background) -> one mask per frame."""
    from sam2.build_sam import build_sam2_video_predictor      # pip install from the sam2 repo
    import torch
    predictor = build_sam2_video_predictor(model_cfg, checkpoint, device=device)
    masks: dict[int, np.ndarray] = {}
    with tempfile.TemporaryDirectory() as td, torch.inference_mode():
        state = predictor.init_state(video_path=str(_jpeg_folder(frame_paths, Path(td))))
        predictor.add_new_points_or_box(state, frame_idx=0, obj_id=1,
                                        points=np.asarray(points, np.float32),
                                        labels=np.asarray(labels, np.int32))
        for idx, _obj_ids, logits in predictor.propagate_in_video(state):
            masks[idx] = (logits[0] > 0.0).cpu().numpy().squeeze()
    return [masks[i] for i in range(len(frame_paths))]


def sam3_video(frame_paths: list[Path], prompt: str, device: str = "cuda") -> list[np.ndarray]:
    """SAM 3 / 3.1: text prompt -> one mask per frame (union of all matching instances).

    The SAM 3 video API was new at the time of writing. Follow the video example in
    the sam3 README; the expected flow is:
      1. build the video predictor,
      2. start a session on the JPEG folder,
      3. add a text prompt on frame 0,
      4. propagate through the video and collect the masks of every object id.
    """
    try:
        from sam3.model_builder import build_sam3_video_predictor   # name per the README
    except ImportError as e:
        raise ImportError("SAM 3 is not installed. Install it from github.com/facebookresearch/sam3, "
                          "or use --method sam2 / background.") from e
    predictor = build_sam3_video_predictor()
    out: dict[int, np.ndarray] = {}
    with tempfile.TemporaryDirectory() as td:
        folder = _jpeg_folder(frame_paths, Path(td))
        resp = predictor.handle_request(dict(type="start_session", resource_path=str(folder)))
        sid = resp["session_id"]
        predictor.handle_request(dict(type="add_prompt", session_id=sid, frame_index=0, text=prompt))
        for r in predictor.handle_stream_request(dict(type="propagate_in_video", session_id=sid)):
            idx = r["frame_index"]
            m = np.asarray(r["outputs"]["out_binary_masks"])     # (n_objects, H, W)
            out[idx] = m.any(0) if m.ndim == 3 and len(m) else np.zeros(m.shape[-2:], bool)
        predictor.handle_request(dict(type="close_session", session_id=sid))
    return [out[i] for i in range(len(frame_paths))]
