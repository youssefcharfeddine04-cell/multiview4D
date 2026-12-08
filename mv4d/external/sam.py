"""
Adapter for Meta's SAM 3 / 3.1 video model (GPU).

SAM 3 takes a short text prompt ("person", "ball") and returns a mask for EVERY
instance of that concept in every frame, each with an identity that is kept
through the video (the same person keeps the same id). It works on ONE camera's
video at a time: identities are per camera; mv4d.masks.associate matches them
across the 4 cameras afterwards.

Repository: https://github.com/facebookresearch/sam3. Needs Python >= 3.12, PyTorch >= 2.7,
CUDA >= 12.6. SAM 3.1 is built with build_sam3_multiplex_video_predictor (as in the
repository's sam3.1_video_predictor_example notebook), with a checkpoint file:

    MV4D_SAM_CHECKPOINT=/path/sam3.1_multiplex.pt   use this local file, or else
    MV4D_SAM_REPO=<hugging face repo>               download sam3.1_multiplex.pt from it
                                                    (default: the mirror AEmotionStudio/sam3.1;
                                                    facebook/sam3.1 is the official, gated one)

The weights are under Meta's SAM License whichever copy is used.
FlashAttention 3 is turned off (it needs a Hopper GPU such as an H100).

Written against the repository's code; it could not be run in the CPU build environment.
If names differ in the version you install, adjust only this file: the rest of the
pipeline only needs `sam3_instances`.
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
DEFAULT_REPO = "AEmotionStudio/sam3.1"          # open mirror of facebook/sam3.1
CKPT_NAME = "sam3.1_multiplex.pt"


def sam_checkpoint() -> str:
    """Path of the SAM 3.1 checkpoint: MV4D_SAM_CHECKPOINT, or downloaded from MV4D_SAM_REPO (cached)."""
    import os
    local = os.environ.get("MV4D_SAM_CHECKPOINT")
    if local:
        if not Path(local).exists():
            raise FileNotFoundError(f"MV4D_SAM_CHECKPOINT={local} does not exist")
        return local
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo_id=os.environ.get("MV4D_SAM_REPO", DEFAULT_REPO), filename=CKPT_NAME)


def _predictor():
    global _PREDICTOR
    if _PREDICTOR is None:
        try:
            from sam3.model_builder import build_sam3_multiplex_video_predictor
        except ImportError as e:
            raise ImportError("SAM 3 is not installed: see github.com/facebookresearch/sam3") from e
        _PREDICTOR = build_sam3_multiplex_video_predictor(checkpoint_path=sam_checkpoint(), use_fa3=False)
        _drop_unsupported_init_kwargs(_PREDICTOR.model)
        # the detector runs 16 frames at once by default: peak 21.5 GB, more than a 16 GB GPU
        # (the driver then spills into system RAM, ~10x slower). 4 frames: peak 8.8 GB.
        if hasattr(_PREDICTOR.model, "batched_grounding_batch_size"):
            _PREDICTOR.model.batched_grounding_batch_size = 4
    return _PREDICTOR


def _drop_unsupported_init_kwargs(model) -> None:
    """SAM 3's start_session passes offload_state_to_cpu (and maybe other options) to
    model.init_state, but the SAM 3.1 multiplex model's init_state does not accept it
    (TypeError in the current sam3 repository). Keep only the arguments it accepts."""
    import functools
    import inspect
    init = model.init_state
    params = inspect.signature(init).parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return

    @functools.wraps(init)
    def init_state(*args, **kwargs):
        return init(*args, **{k: v for k, v in kwargs.items() if k in params})

    model.init_state = init_state


def sam3_instances(frame_paths: list[Path], prompt: str) -> list[dict[int, np.ndarray]]:
    """Instance masks of every object matching `prompt`, for every frame of one camera.

    Returns one dict per frame: {instance id: boolean mask (H, W)}. Ids are stable
    over time within this video (SAM 3's tracker keeps them).
    """
    predictor = _predictor()
    out: dict[int, dict[int, np.ndarray]] = {}
    with tempfile.TemporaryDirectory() as td:
        folder = _jpeg_folder(frame_paths, Path(td))
        # frames stay in CPU memory: on a 16 GB GPU, keeping them on the GPU filled it up
        sid = predictor.handle_request(dict(type="start_session", resource_path=str(folder),
                                            offload_video_to_cpu=True))["session_id"]
        predictor.handle_request(dict(type="add_prompt", session_id=sid, frame_index=0, text=prompt))
        # forward only (the prompt is on frame 0); drop each frame's cached output once read,
        # otherwise GPU memory grows with every frame and a 16 GB GPU slows to a crawl
        for r in predictor.handle_stream_request(dict(type="propagate_in_video", session_id=sid,
                                                      propagation_direction="forward",
                                                      evict_cached_frame_outputs=True)):
            o = r["outputs"]
            masks = np.asarray(o["out_binary_masks"]).astype(bool)        # (n, H, W)
            ids = np.asarray(o["out_obj_ids"]).astype(int)                # (n,)
            out[r["frame_index"]] = {int(i): m for i, m in zip(ids, masks)}
        predictor.handle_request(dict(type="close_session", session_id=sid))
        import torch
        torch.cuda.empty_cache()
    return [out.get(i, {}) for i in range(len(frame_paths))]
