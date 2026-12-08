# MultiView4D

**Template-based 4D reconstruction of moving objects from 4 synchronized phone videos.**
Computer vision project, ENIS.

Four phones around a scene, about 90° apart, film one or several objects moving
(they may pass in front of each other). The pipeline rebuilds **the capture
area**, the square between the phones, the only part all four see from
different sides:

* **moving objects** (named with prompts): for each one, **one complete 3D model**
  (a template) moved frame by frame so that, seen from each phone, it matches what
  the phone filmed. One animated mesh per object, the same triangles in every
  frame, a texture that sticks to the surface;
* **the still part** (no names needed): the floor of the area, textured, and every
  object inside it that never moves, found from depth.

Everything outside the area (walls, the tripods, people standing around) is left
out. The result is one GLB file Blender can open and a viewer you can look
through each phone's eyes with.

```
capture -> sync (clap) -> calibrate (ChArUco) -> capture area (square between the cameras)
        -> masks (SAM 3.1, objects matched across cameras)
        -> measure (occlusion-aware hulls + Depth Anything 3) -> still part (depth carving: floor + still objects)
        -> template per moving object (person | ai | rigid) -> CoTracker3 tracks
        -> 4D tracking per object (occlusion-aware) -> texture -> export -> evaluation
```

The full design, milestones and acceptance tests are in [PLAN.md](PLAN.md).

---

## 1. Install (machine with an NVIDIA GPU)

```bash
# Python 3.10+ and ffmpeg (Windows: winget install ffmpeg)
python -m venv .venv
.venv\Scripts\activate          # Windows   (Linux: source .venv/bin/activate)
pip install -r requirements.txt  # install torch with CUDA first (pytorch.org)
python -m pytest -q tests/test_core.py        # fast tests, a few seconds
```

Then install the GPU models listed in `requirements-gpu.txt` (SAM 3.1, Depth
Anything 3, CoTracker3; TRELLIS or Hunyuan3D-2 for "ai" templates; EasyMocap +
SMPL-X for people; gsplat optional).

## 2. Try it on a synthetic scene (no phones needed)

`synth` renders a scene with ground truth (`gt/`): by default two moving
objects, a bending cylinder and a box that crosses in front of it (so
occlusions happen), a still stool inside the area and a pillar outside it.

```bash
python -m cli.mv4d synth   --out captures/synth_multi
python -m cli.mv4d masks   --capture captures/synth_multi --prompts box cylinder
#   -> set "template" of both objects to "rigid" (box) / "ai" (cylinder) in captures/synth_multi/objects.json
python -m cli.mv4d all     --capture captures/synth_multi
```

Open `captures/synth_multi/export/viewer.html` in a browser, and read
`captures/synth_multi/eval/metrics.md`. Other scenes: `rigid`, `articulated`, `soft` (one object).

## 3. A public dataset: BEHAVE

BEHAVE (Bhatnagar et al., CVPR 2022) has people handling objects filmed by 4 calibrated,
synchronised cameras around them. `import-behave` turns one recording into a capture folder
(it replaces `sync` and `calib`: timestamp sync, undistortion, camera conversion, floor at
y = 0 fitted with RANSAC on the empty-scene depth). One command does everything on a GPU machine (`bash run.sh --accept-licence`): see [RUN.md](RUN.md).

```bash
python tools/get_behave_sample.py --accept-licence --seq boxsmall      # one sequence, not the whole dataset
python -m cli.mv4d import-behave --videos data/behave/video --calibs data/behave/calibs \
    --seq <sequence> --out captures/behave01
```

BEHAVE licence: research only, no redistribution, faces blurred in published images, cite the paper.

## 3b. Real capture

1. **Print the board**: `python -m cli.mv4d board --paper a4 --out board_a4.pdf`.
   Print at 100 % ("actual size") and check one square with a ruler (50 mm on A4).
2. **Film** (details in PLAN.md section 6): 4 phones on tripods, about 90° apart,
   1-2 m away, **looking down 25-45°**; 60 fps, locked focus/exposure/white
   balance, stabilisation off. Without moving the phones record:
   `lens/` (board waved in front of each phone, 20-30 s), `board/` (3 s, board
   flat where the objects will be), then the take: clap, **rest pose 2-3 s**
   (best with every object visible to every camera; objects may touch), motion
   5-10 s, clap. Every object should be in the area for the whole take.
3. Put the videos in a capture folder:

```
captures/take01/
  raw/   cam_00.mp4 cam_01.mp4 cam_02.mp4 cam_03.mp4
  lens/  cam_00.mp4 ...        board/ cam_00.mp4 ...
```

4. Run:

```bash
python -m cli.mv4d sync   --capture captures/take01 --fps 30 --width 1280
python -m cli.mv4d calib  --capture captures/take01 --board a4
#   check area/preview_cam_XX.jpg (the box that will be rebuilt); resize it with
#   python -m cli.mv4d area --capture captures/take01 --margin 0.4 --height 2.0
python -m cli.mv4d masks  --capture captures/take01 --prompts person ball
#   check masks/contact_cam_XX.jpg, then edit objects.json (section 5)
python -m cli.mv4d all    --capture captures/take01
```

or stage by stage (`measure`, `static`, `template`, `tracks2d`, `track`,
`appearance`, `export`, `eval`; per-object stages accept `--objects 1 2`). Every stage writes a
`report.json`; per-object results go in `obj_01/`, `obj_02/`, ... sub-folders.

## 4. The capture area and the still part

**The area** (`area.json`, made at calibration) is a box standing on the floor:
the camera positions projected on the floor, moved `--margin` metres inwards
(to leave the tripods out), up to `--height` metres. Only what is inside is
rebuilt: SAM instances outside it are ignored, hulls are carved inside it,
depth is aligned on the area's floor only (a pixel outside may see a wall).

**The still part** needs no prompts (`static` stage, `mv4d/static/`):
1. depth (Depth Anything 3) on ~8 frames spread over the take, in metres;
2. **depth carving**: every small cube of the area is "empty" for a camera if it
   lies in front of the surface that camera measured. A cube that (almost) no
   camera, at any of the frames, sees through is filled. Tracked objects'
   pixels do not vote. Over time, anything that moves is carved away; what
   stays is what never moves. Near the surface the signed distances of all views
   are averaged (like TSDF fusion) so objects are not made fat by the tolerance;
3. each connected piece is one still object (marching cubes, colours from the
   cameras that see it, median over frames);
4. the area's floor is one textured polygon (5 mm per texel, median over frames
   and cameras; spots nobody sees, under a still object, are filled in).

A prompt can also catch a still object (SAM 3.1 would find the stool for "box"
in the synthetic scene): it is then tracked like the others and simply stays
put. Limits: something half inside the area is cut at its edge; places no camera
sees (under a table top) stay filled, as with any hull.

## 5. Several moving objects: objects.json and templates

The masks stage finds every instance of every prompt with SAM 3.1 in each
camera, then gives each object ONE id in all cameras. At ~30 frames spread over
the take, the union visual hull of everything is carved and every camera
"paints" its voxels with its own ids (front layer seen by each pixel, the rest
filled from the nearest painted voxel). The voxels shared by a reference
camera's id and another camera's id are counted and summed over the frames, and
a Hungarian assignment pairs the ids. It works when objects touch for the whole
take (a person holding a box) and when an object is hidden from a camera at some
moments. Label masks store the id of each pixel (0 background, 1..254 objects).
It writes `objects.json`:

```json
{"objects": [{"id": 1, "prompt": "person", "template": "person", "easymocap": "path/to/output"},
             {"id": 2, "prompt": "ball",   "template": "rigid"}],
 "rest_frame": 0}
```

| `template` | Use for | How the template is made | Motion |
|---|---|---|---|
| `person` | people | SMPL-X fitted with EasyMocap; set `"easymocap"` to its output folder (without it, `ai` is used) | SMPL-X pose |
| `ai` | objects that bend, people without EasyMocap (default) | mesh generated automatically by Hunyuan3D-2mv from the 4 views (front / left / back / right), aligned to the masks; or `"mesh"`: a file of your own | deformation graph |
| `rigid` | objects that do not bend | one hull carved from ALL frames (shape-from-silhouette across time) | rotation + translation |
| `hull` | fallback | the object's smoothed visual hull at the rest frame | deformation graph |

For `ai`, the template stage cuts the object out of each camera at the rest frame, names the
views by their angle around the object, runs Hunyuan3D-2mv and aligns the result (it retries
with left and right swapped if the alignment is poor). If Hunyuan3D-2 is not installed or
fails, the object's visual hull is used as template instead (`hull`, also selectable), and the
template report says why.

**Occlusions.** When one object hides another, the hidden object's pixels are
not "background": nothing there says it is absent. So every step treats pixels
of another object as *unknown* for this one:
* hulls: only background pixels carve; voxels are then given to the object that
  is seen in front (z-buffer per pixel);
* rigid fusion across time: pixels of other objects do not vote;
* tracking: the outline term only uses outline pixels next to background, the
  photometric term only pixels that show this object, IoU ignores occluder pixels;
* point tracks only count while their pixel shows the object.

## 6. What is in the code

| Folder | Milestone | Contents |
|---|---|---|
| `synthetic/` | M1 | test scenes with ground truth, rendered on CPU |
| `mv4d/sync.py` | M2 | clap sync, drift check, frame export |
| `mv4d/calib/` | M3 | ChArUco board + PDF, lens and pose calibration, exports to COLMAP / nerfstudio / EasyMocap / Blender |
| `mv4d/external/sam.py`, `mv4d/masks/` | M4 | SAM 3.1 instances, cross-camera matching (`associate.py`), cleaning, contact sheets |
| `mv4d/area.py` | | the capture area (square between the cameras), previews |
| `mv4d/measure/` | M5 | occlusion-aware visual hulls (voxel carving + labelling), Depth Anything 3 + metric alignment, point fusion |
| `mv4d/static/` | M5c | still part: depth carving, still-object meshes and colours, floor texture |
| `mv4d/template/` | M6 | template adapters (SMPL-X person, AI mesh, rigid fusion) |
| `mv4d/track/` | M7 | motion models, energy terms, the tracker, CoTracker3 point tracks |
| `mv4d/appearance/` | M8 | UV texture baking; mesh-bound Gaussians (gsplat) |
| `mv4d/export/` | M9 | smoothing, one animated GLB for all objects, PLY frames, HTML viewer |
| `mv4d/eval/` | M10 | per-object metrics, Route A baseline, leave-one-camera-out, tables and plots |
| `mv4d/cameras.py`, `render_cpu.py`, `geometry.py`, `io.py` | | camera model, rasterizer, Kabsch / ICP / triangulation, capture folder and label masks |
| `mv4d/importers/behave.py`, `tools/get_behave_sample.py` | | BEHAVE recording -> capture folder; download of one sequence |
| `cli/mv4d.py`, `mv4d/pipeline.py` | | command line, one function per stage |
| `synthetic/`, `tests/` | | test scenes with ground truth; tests (GPU models replaced by ground-truth stand-ins in `tests/fakes.py`) |

### The tracker in one paragraph

Each object is tracked on its own. For every frame, starting from the rest
frame, its motion parameters are optimised with Adam (coarse to fine) to minimise

`E = E_sil + E_out + E_photo + E_trk + E_pts + E_reg + E_temp`

* **E_sil / E_out**: a 2D Chamfer distance between the mask and the projected
  surface in every camera (every outline pixel covered; every surface point inside).
* **E_photo**: each surface point keeps its rest-frame colour; in cameras that
  see it head-on (and where the pixel shows this object) the image colour must
  match. This sees motion *inside* the outline (spinning, sliding).
* **E_trk**: CoTracker3 point tracks, each attached to a template vertex.
* **E_pts**: the object's fused Depth Anything 3 points must lie on the surface.
* **E_reg**: as-rigid-as-possible (deformation graph), **E_temp**: smooth motion.

Frames start from a constant-velocity prediction; a frame whose silhouette IoU
drops below 0.85 is re-initialised by ICP on its visual hull; a final sweep
re-optimises every frame with both neighbours.

## 7. Results on the synthetic scenes (CPU, 30 frames, 960x720)

The GPU models were replaced by ground-truth stand-ins (`tests/fakes.py`): SAM
by the true masks with ids shuffled per camera, Depth Anything 3 by the true
depth with a wrong scale and shift per camera. So these numbers test everything
AROUND the models, not the models themselves.

**Two objects with occlusions** (`synth --scene multi`: a box crossing in front of a bending cylinder,
a still stool inside the area, a pillar outside it)

| Step | Result |
|---|---|
| Matching objects across cameras | 99.9 % of object pixels get the right id in every camera; 99.98 % with the box pressed against the cylinder in every frame (`synth --scene contact`) |
| Visual hull of the hidden object, at the most occluded frame | naive per-object hull keeps 29 % of the true surface, occlusion-aware hull **99 %** |
| Depth alignment (per camera) | wrong scale/shift recovered exactly; fused points ~1 mm from the true surface |
| Box (rigid fusion, 1 round), tracked | IoU 0.91 (min 0.87), **Chamfer 14.6 mm** (per-frame hull: 23.1 mm, worst frame 39 mm, IoU down to 0.38) |
| Cylinder (hull template, deformation graph), tracked | IoU 0.97 (min 0.93), **Chamfer 4.4 mm** (per-frame hull: 7.8 mm) |
| Whole scene re-rendered (textured) | PSNR 23.2 dB, SSIM 0.88 (in-sample) |
| Still stool inside the area (depth carving, no prompt) | found as the only still object, **Chamfer 9.3 mm** (2 cm voxels) |
| Pillar outside the area | left out, as it should be |
| Floor of the area | 99 % of it seen by some camera; the rest (under the stool) filled in |

**One object** (earlier runs, same tracker)

| Scene / setting | Silhouette IoU | Surface error (Chamfer) | Other |
|---|---|---|---|
| Calibration (lens clips) | | | rotation error 0.04-0.35°, camera position < 1 cm |
| Visual hull | | contains 99.3-99.8 % of the true surface | |
| **Rigid** box, rigid-fusion template | 0.94 (min 0.92) | **9.2 mm** (per-frame hull: 18.0 mm) | rotation error 1.3° mean, position 2.2 mm |
| **Articulated** (bends + spins 70°), accurate template (AI-template path) | 0.965 | **4.9 mm** (hull: 6.9 mm) | spin recovered **67° of 70°**; drift **9.7 mm** |

What this shows (useful for the report):

* Tracking a template beats the per-frame visual hull and gives one consistent
  mesh per object over time. With occlusions the gap grows: the per-frame hull of
  a hidden object breaks down, the tracked template does not.
* The box floats 14 cm above the floor (like a carried object) and turns only
  about the vertical axis, so **no camera ever sees its underside**: its hull,
  and so the rigid-fusion template, extend about 12 cm too far down (template
  0.34 m tall instead of 0.22 m). That is most of its 14.6 mm Chamfer error. An
  object resting on the floor does not have this problem (the floor bounds it);
  for carried objects an "ai" template (complete shape) avoids it.
* Occlusion handling has to be explicit: if another object's pixels counted as
  "not this object", the hidden object would be carved away.
* **The template is what limits Route C.** With 4 cameras 90° apart, the hull of
  a round object has a roughly square cross-section; spinning a square changes its
  outline, so the silhouette terms resist the true spin. With an accurate template
  (rigid fusion, AI template, SMPL-X) the photometric term recovers the motion.
* Known limitation: frame-to-frame jitter of the deformation graph (mean vertex
  acceleration several mm/frame² vs ~1 for the true motion) is reduced by the
  export smoothing; a stronger temporal model is a good next step.

## 8. Tests

```bash
python -m pytest -q tests/test_core.py        # unit tests, seconds
python -m pytest -q tests/test_pipeline.py    # calibration + two-object scene end to end, ~4 min on CPU
```

The pipeline tests replace SAM 3.1, Depth Anything 3 and CoTracker3 with
ground-truth stand-ins (`tests/fakes.py`), passed through the same hooks
(`instance_fn`, `depth_fn`, `track_fn`) the models use.

## 9. What was not tested here

The GPU adapters were written against each project's documented API but could
not be run in the CPU build environment: SAM 3.1 (`mv4d/external/sam.py`; checked against the repository's SAM 3.1 builder and example: multiplex predictor, local or mirrored checkpoint, FlashAttention 3 off),
Depth Anything 3 (`mv4d/measure/depth.py: predict_depth_da3`; checked against its code: 4x4 extrinsics,
depth resized back to the image), CoTracker3
(`mv4d/track/tracks2d.py: cotracker_video`), Hunyuan3D-2mv (`mv4d/external/hunyuan3d.py`, written against its multi-view example), gsplat Gaussians
(`mv4d/appearance/gaussians.py`), SMPL-X / EasyMocap (`mv4d/template/smplx_person.py`).
Check them against the current READMEs on the GPU machine before the first run;
each is isolated in one function so a fix stays local.

## 10. Licences of optional tools

SMPL-X and SMAL: research licence. Depth Anything 3 LARGE/GIANT: CC BY-NC 4.0
(SMALL/BASE/METRIC/MONO: Apache 2.0). SAM 3: Meta SAM licence. nvdiffrast:
NVIDIA non-commercial. All fine for a student project; list them in the report.
