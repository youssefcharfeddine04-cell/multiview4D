# CLAUDE.md: notes for an AI coding assistant running this project

You are helping a friend of the author (Adam Bouzid, ENIS computer vision course project) run
MultiView4D on a machine with an NVIDIA GPU. The person in front of you is not the author and
may not know the code: do the work, explain briefly, and keep what you send back to Adam small.

## Goal

Run the whole pipeline once on one BEHAVE recording and produce
`captures/<sequence>_results.zip` (log, reports, previews, metrics, `export/viewer.html`).

```bash
bash run.sh --accept-licence        # only after the person has read the BEHAVE licence (START_HERE.md, step 2)
```

`run.sh` installs system tools with apt (Python 3.12, git, ffmpeg), creates `.venv`
(PyTorch, requirements, SAM 3, Depth Anything 3, Hunyuan3D-2; Hunyuan3D-2 goes to
`.venv-hy3d` if its packages conflict), downloads SAM 3.1 weights from the mirror
`AEmotionStudio/sam3.1`, runs the CPU tests, then `tools/run_behave.py`: download one BEHAVE
sequence, import, masks, templates, every stage. Re-running skips finished steps
(`captures/<seq>/progress.json`); the log is `captures/<seq>/run_log.txt`.

## What has never been run (expect the first failures here)

The code was developed on a CPU-only machine. Everything around the GPU models is tested
(`python -m pytest -q tests/`, 23 tests, with ground-truth stand-ins in `tests/fakes.py`),
but these adapters were written from each project's code and docs and have NOT been run:

| Model | Adapter | Notes |
|---|---|---|
| SAM 3.1 | `mv4d/external/sam.py` (`sam3_instances`, `_predictor`) | `build_sam3_multiplex_video_predictor(checkpoint_path=..., use_fa3=False)`; session API `start_session` / `add_prompt` / `propagate_in_video`; outputs `out_obj_ids`, `out_binary_masks` |
| Depth Anything 3 | `mv4d/measure/depth.py` (`predict_depth_da3`) | model `depth-anything/DA3-BASE`; extrinsics (N,4,4) world->camera, intrinsics (N,3,3); depth resized back to the image |
| CoTracker3 | `mv4d/track/tracks2d.py` (`cotracker_video`) | `torch.hub` `facebookresearch/co-tracker`, `cotracker3_offline`; queries (1,N,3) = (t, x, y) |
| Hunyuan3D-2mv | `mv4d/external/hunyuan3d.py`, `tools/hy3d_generate.py` | `tencent/Hunyuan3D-2mv`, subfolder `hunyuan3d-dit-v2-mv`; views dict front/left/back/right of RGBA images |
| BEHAVE files | `mv4d/importers/behave.py`, `tools/get_behave_sample.py` | tested only on a synthetic recording in BEHAVE's documented formats: real file names, JSON keys or archive layout may differ |

When one fails: read the installed package's actual code (`third_party/...` or site-packages),
fix ONLY that adapter function, keep its inputs/outputs unchanged (the rest of the pipeline
depends on them), re-run `bash run.sh --accept-licence`.

## Rules

- Do not change the pipeline's design or the stages' outputs; fix adapters, installation and
  data-format issues only. If something deeper looks wrong, write it down for Adam instead.
- Keep `python -m pytest -q tests/test_core.py tests/test_behave_import.py` passing after a fix.
- Licences: BEHAVE data must not be redistributed (do not commit `data/` or `captures/`, do not
  upload frames); faces must be blurred in anything published. SAM 3.1 weights: Meta's SAM
  License. Hunyuan3D-2: Tencent Hunyuan 3D 2.0 Community License (not valid in the EU, UK,
  South Korea).
- GPU memory: if a model runs out of memory, lower `--width` (e.g. `--width 640`) or
  `--duration` in the command rather than changing model code: `bash run.sh --accept-licence --width 640`.
- If you commit fixes, use a branch named `fixes-<date>` and tell the person to send Adam the
  diff (`git diff master > fixes.patch`) or push it if they have access.

## Layout (for orientation)

`cli/mv4d.py` (one command per stage), `mv4d/pipeline.py` (stage functions),
`mv4d/masks/` (ids across cameras), `mv4d/measure/` (hulls, depth), `mv4d/static/` (floor and
still objects), `mv4d/template/`, `mv4d/track/` (4D tracking), `mv4d/appearance/`,
`mv4d/export/`, `mv4d/eval/`. Design and results: `README.md`, `PLAN.md`; manual run: `RUN.md`.

## What to give back

`captures/<sequence>_results.zip`, plus a short note: what failed, what you changed (file +
one line each), and anything you could not fix.
