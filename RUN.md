# Running MultiView4D on a GPU machine

Step-by-step guide to run the pipeline on one BEHAVE recording (4 cameras, a person handling
an object). Every step writes into a capture folder. If a step fails, stop there and send the
error (section 8).

**Needs:** an NVIDIA GPU (12 GB of memory or more is safer), Linux or Windows with WSL2
(SAM 3 and some GPU libraries are made for Linux), ~10 GB of free disk, a Hugging Face account.

## 1. Get the code

```bash
git clone -b multi-object https://github.com/adamB2501/multiview4D
cd multiview4D
```

## 2. Python environment

```bash
conda create -n mv4d python=3.12 -y
conda activate mv4d
# PyTorch with CUDA: take the command for your CUDA version from https://pytorch.org (PyTorch 2.7 or newer)
pip install -r requirements.txt
# ffmpeg must be on the PATH (Ubuntu: sudo apt install ffmpeg)
```

Check that everything is installed (CPU only, no GPU model needed, about 5 minutes):

```bash
python -m pytest -q tests/test_core.py tests/test_behave_import.py
```

All tests must pass before going on.

## 3. GPU models

| Model | Used by | Install |
|---|---|---|
| SAM 3.1 | `masks` | `git clone https://github.com/facebookresearch/sam3` then `pip install -e .` in it; `huggingface-cli login`; the weights `facebook/sam3.1` need approved access on Hugging Face |
| Depth Anything 3 | `measure`, `static` | see https://github.com/ByteDance-Seed/Depth-Anything-3 (`pip install` as its README says) |
| CoTracker3 | `tracks2d` | nothing: downloaded by `torch.hub` on first use |

Check each one imports:

```bash
python -c "import sam3; print('sam3 ok')"
python -c "import depth_anything_3; print('da3 ok')"
```

## 4. Download one BEHAVE recording

Read the BEHAVE licence first: https://virtualhumans.mpi-inf.mpg.de/behave/license.html
(research only, do not pass the data on, blur faces in anything shown publicly).

```bash
python tools/get_behave_sample.py --list                     # sequences of day 01
python tools/get_behave_sample.py --accept-licence --seq boxsmall
```

It downloads the calibration files and the 4 colour videos of one sequence (it reads the
day's video archive only until that sequence has gone by). At the end it prints the next command.

## 5. Import it

```bash
python -m cli.mv4d import-behave --videos data/behave/video --calibs data/behave/calibs \
    --seq <name printed in step 4> --out captures/behave01 --fps 15 --duration 10 --width 960
```

Check `captures/behave01/import_report.json`: `camera_heights_m` should be between about 0.5
and 2.5, and `floor.inlier_rms_mm` below about 20.

## 6. Masks, then choose the templates

```bash
python -m cli.mv4d masks --capture captures/behave01 --prompts person "<the object, e.g. box>"
```

Look at `captures/behave01/area/preview_cam_XX.jpg` (the box drawn must contain the person and
the object) and `captures/behave01/masks/contact_cam_XX.jpg` (each object in one colour, the
same colour in all 4 cameras).

Then open `captures/behave01/objects.json` and, **for this first run, set every object's
`"template"` to `"rigid"`**. (`person` needs EasyMocap + SMPL-X and `ai` needs TRELLIS: later.)

## 7. The rest of the pipeline

```bash
python -m cli.mv4d all --capture captures/behave01
```

This runs measure, static, template, tracks2d, track, appearance, export and eval. To run them
one by one instead (easier to find which one fails): replace `all` with each of those names in
that order.

Results: open `captures/behave01/export/viewer.html` in a browser; numbers in
`captures/behave01/eval/metrics.md`.

## 8. If something fails

Send back:
1. the exact command,
2. the whole error text (everything from `Traceback` to the end),
3. `captures/behave01/import_report.json` and the `report.json` of the last stage that worked.

The code that calls the GPU models (`mv4d/external/sam.py`, `mv4d/measure/depth.py`
`predict_depth_da3`, `mv4d/track/tracks2d.py` `cotracker_video`) was written from their
documentation and has not been run on a GPU yet: errors there are expected on the first run and
are quick to fix.

To try the pipeline without BEHAVE, a synthetic scene with known ground truth:

```bash
python -m cli.mv4d synth --out captures/synth_multi
python -m cli.mv4d masks --capture captures/synth_multi --prompts box cylinder
# set both templates to "rigid" in captures/synth_multi/objects.json
python -m cli.mv4d all --capture captures/synth_multi
```
