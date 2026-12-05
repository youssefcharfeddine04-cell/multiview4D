"""
Adapter for Meta's SAM 3 / 3.1 video model (GPU).

SAM 3 takes a short text prompt ("person", "ball") and returns a mask for EVERY
instance of that concept in every frame, each with an identity that is kept
through the video (the same person keeps the same id). It works on ONE camera's
video at a time: identities are per camera; mv4d.masks.associate matches them
across the 4 cameras afterwards.

Repository: https://github.com/facebookresearch/sam3 (weights gated on Hugging Face:
request access to facebook/sam3.1). Needs Python >= 3.12, PyTorch >= 2.7, CUDA >= 12.6.

Written against the video API documented in the SAM 3 README; it could not be run
in the CPU build environment. If names differ in the version you install, adjust
only this file: the rest of the pipeline only needs `sam3_instances`.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np


def _jpeg_folder(frame_paths: list[Path], tmp: Path) -> Path:
    """SAM's video loader expects a folder of numbered JPEG frames."""
    for i, p in enumerate(frame_paths):
        cv2.imwrite(str(tmp / f"{i:05d}.jpg"), cv2.imread(str(p)), [cv2.IMWRITE_JPEG_QUALITY, 95])
    return tmp


_PREDICTOR = None


def _predictor():
    global _PREDICTOR
    if _PREDICTOR is None:
        try:
            from sam3.model_builder import build_sam3_video_predictor   # name per the README
        except ImportError as e:
            raise ImportError("SAM 3 is not installed: see github.com/facebookresearch/sam3") from e
        _PREDICTOR = build_sam3_video_predictor()
    return _PREDICTOR


def sam3_instances(frame_paths: list[Path], prompt: str) -> list[dict[int, np.ndarray]]:
    """Instance masks of every object matching `prompt`, for every frame of one camera.

    Returns one dict per frame: {instance id: boolean mask (H, W)}. Ids are stable
    over time within this video (SAM 3's tracker keeps them).
    """
    predictor = _predictor()
    out: dict[int, dict[int, np.ndarray]] = {}
    with tempfile.TemporaryDirectory() as td:
        folder = _jpeg_folder(frame_paths, Path(td))
        sid = predictor.handle_request(dict(type="start_session", resource_path=str(folder)))["session_id"]
        predictor.handle_request(dict(type="add_prompt", session_id=sid, frame_index=0, text=prompt))
        for r in predictor.handle_stream_request(dict(type="propagate_in_video", session_id=sid)):
            o = r["outputs"]
            masks = np.asarray(o["out_binary_masks"]).astype(bool)        # (n, H, W)
            ids = np.asarray(o["out_obj_ids"]).astype(int)                # (n,)
            out[r["frame_index"]] = {int(i): m for i, m in zip(ids, masks)}
        predictor.handle_request(dict(type="close_session", session_id=sid))
    return [out.get(i, {}) for i in range(len(frame_paths))]
