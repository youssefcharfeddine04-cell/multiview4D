"""
M4 stage: label masks for every camera and frame, one id per object.

1. SAM 3.1, once per camera and per text prompt -> instance masks with ids that
   are stable over time within that camera  (masks_raw/cam_XX/frame_NNNNN.png).
2. Matching across cameras (masks/associate.py) -> one global id per object.
3. Cleaning (specks, holes, 3-frame label vote)  -> masks/cam_XX/frame_NNNNN.png.
4. objects.json: one entry per object, with its prompt and the template to build
   ("person" for the prompt "person", otherwise "ai"; edit it to "rigid" for objects
   that do not bend).
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from ..area import CaptureArea, write_previews
from ..io import Capture, read_rgb, write_labels, write_rgb
from .associate import apply_mapping, associate
from .refine import clean_labels, contact_sheet, label_stats

# instance_fn(frame paths, prompt) -> [ {instance id: mask} per frame ]
InstanceFn = Callable[[list, str], list]


def default_template(prompt: str) -> str:
    return "person" if prompt.strip().lower() in ("person", "people", "man", "woman", "child") else "ai"


def run_masks(capture: Capture, prompts: list[str], rest_frame: int = 0,
              instance_fn: InstanceFn | None = None) -> dict:
    """instance_fn: the segmentation model (SAM 3.1 by default). Tests pass ground truth here."""
    if instance_fn is None:
        from ..external.sam import sam3_instances
        instance_fn = sam3_instances
    cams = capture.cameras()
    names = [c.name for c in cams]
    T = capture.num_frames()

    # 1. instance masks per camera; ids made unique across prompts (prompt index * 1000 + SAM id)
    raw_seq, prompt_of = {}, {}
    for cam in names:
        paths = [capture.frame_path(cam, i) for i in range(T)]
        raw = [np.zeros(read_rgb(paths[0]).shape[:2], np.int32) for _ in range(T)]
        for p_idx, prompt in enumerate(prompts):
            for i, inst in enumerate(instance_fn(paths, prompt)):
                for sid, m in inst.items():
                    rid = p_idx * 1000 + int(sid) + 1
                    raw[i][m & (raw[i] == 0)] = rid        # first prompt wins where masks overlap
                    prompt_of[rid] = prompt
        raw_seq[cam] = raw
        for i, r in enumerate(raw):                          # keep the raw result for inspection
            write_labels(capture.path("masks_raw", cam, f"frame_{i:05d}.png"), np.minimum(r % 1000, 254))

    # 2. match objects across cameras, with voxel counts summed over ~30 frames spread over the take
    candidates = sorted({rest_frame, *range(0, T, max(1, T // 30))})
    area = CaptureArea.of(capture)                # only objects inside the square between the cameras
    write_previews(capture, area, rest_frame)
    assoc = associate(cams, raw_seq, candidates, area=area)

    # 3. global labels, cleaned per frame (SAM's video memory already keeps them stable over time)
    report = {"prompts": prompts, "matching_frames": assoc["frames"], "reference_camera": assoc["reference_camera"],
              "matching_warnings": assoc["warnings"], "n_objects": assoc["n_objects"],
              "mapping": {c: {str(k): v for k, v in m.items()} for c, m in assoc["mapping"].items()}}
    ids = list(range(1, assoc["n_objects"] + 1))
    report["objects"] = {}
    for cam in names:
        seq = [clean_labels(apply_mapping(r, assoc["mapping"][cam])) for r in raw_seq[cam]]
        for i, lab in enumerate(seq):
            write_labels(capture.mask_path(cam, i), lab)
        report["objects"][cam] = label_stats(seq, ids)
        paths = [capture.frame_path(cam, i) for i in range(T)]
        write_rgb(capture.masks_dir / f"contact_{cam}.jpg",
                  contact_sheet([read_rgb(p) for p in paths], seq, every=max(1, T // 18)))

    # 4. objects.json (prompt of each object = the prompt of its instance in the reference camera)
    inv0 = {g: r for r, g in assoc["mapping"][assoc["reference_camera"]].items()}
    objects = [{"id": k, "prompt": prompt_of[inv0[k]], "template": default_template(prompt_of[inv0[k]])}
               for k in ids]
    capture.save_objects(objects, rest_frame=rest_frame)
    report["objects_json"] = objects
    capture.write_report(capture.masks_dir, report)
    return report


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union else 1.0
