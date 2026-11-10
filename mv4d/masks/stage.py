"""
M4 stage: produce masks/cam_XX/frame_NNNNN.png for every camera and frame.

Methods
-------
background : empty-scene subtraction (CPU). Needs empty/ clips (or --bg-frames).
sam3       : SAM 3.1 text prompt (GPU).
sam2       : SAM 2 with click prompts from a JSON file (GPU):
             {"cam_00": {"points": [[x, y], ...], "labels": [1, ...]}, ...}
gt         : copy ground-truth masks (synthetic scenes only, for debugging later stages).
"""
from __future__ import annotations

import json
import shutil

import numpy as np

from ..io import Capture, read_rgb, write_mask, write_rgb
from ..sync import clip_frames
from . import background as bgsub
from .refine import clean, contact_sheet, mask_stats, temporal_median


def run_masks(capture: Capture, method: str = "background", prompt: str = "person",
              clicks: str | None = None, n_objects: int = 1, bg_frames: tuple[int, int] | None = None,
              sam2_checkpoint: str = "", sam2_cfg: str = "") -> dict:
    cams = capture.camera_names()
    T = capture.num_frames()
    report = {"method": method, "cameras": {}}
    if method == "gt":
        shutil.rmtree(capture.masks_dir, ignore_errors=True)
        shutil.copytree(capture.path("gt", "masks"), capture.masks_dir)
    for cam in cams:
        paths = [capture.frame_path(cam, i) for i in range(T)]
        if method == "gt":
            masks = [capture.read_mask(cam, i) for i in range(T)]
        elif method == "background":
            if bg_frames:
                bg_imgs = [read_rgb(paths[i]) for i in range(*bg_frames)]
            else:
                bg_imgs = [read_rgb(p) for p in clip_frames(capture.empty_dir, cam)]
            if not bg_imgs:
                raise FileNotFoundError(f"no empty-scene frames for {cam} (record empty/ or pass bg_frames)")
            bg = bgsub.background_image(bg_imgs)
            masks = [bgsub.foreground_mask(read_rgb(p), bg) for p in paths]
        elif method == "sam3":
            from ..external.sam import sam3_video
            masks = sam3_video(paths, prompt)
        elif method == "sam2":
            from ..external.sam import sam2_video
            c = json.loads(open(clicks).read())[cam]
            masks = sam2_video(paths, c["points"], c["labels"], sam2_checkpoint, sam2_cfg)
        else:
            raise ValueError(method)
        if method != "gt":
            masks = temporal_median([clean(m, n_objects) for m in masks])
            for i, m in enumerate(masks):
                write_mask(capture.mask_path(cam, i), m)
        report["cameras"][cam] = mask_stats(masks)
        sheet = contact_sheet([read_rgb(p) for p in paths], masks, every=max(1, T // 18))
        write_rgb(capture.masks_dir / f"contact_{cam}.jpg", sheet)
    capture.write_report(capture.masks_dir, report)
    return report


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union else 1.0
