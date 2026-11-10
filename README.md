# MultiView4D

**Template-based 4D reconstruction of a moving object from 4 synchronized phone videos.**
Computer vision project, ENIS.

Four phones around an object, about 90° apart, film it moving. The pipeline
builds **one complete 3D model of the object** (a template) and moves it frame by
frame so that, seen from each phone, it matches what the phone filmed. The
result is an animated mesh with the same triangles in every frame: a stable
animation, a texture that sticks to the surface, a file Blender can open, and a
viewer you can look through each phone's eyes with.

```
capture -> sync -> calibrate (ChArUco) -> masks -> measure (hull + depth)
        -> template (generic | rigid | AI | person) -> 4D tracking
        -> texture -> export (GLB, viewer) -> evaluation
```

The full design, milestones and acceptance tests are in [PLAN.md](PLAN.md).

---

## 1. Install

```bash
# Python 3.10+ and ffmpeg (Windows: winget install ffmpeg; macOS: brew install ffmpeg)
python -m venv .venv
.venv\Scripts\activate          # Windows   (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
python -m pytest -q tests/test_core.py        # 13 fast tests, a few seconds
```

Everything up to and including tracking runs on a laptop CPU. GPU tools
(SAM 3, Depth Anything 3, CoTracker3, gsplat, TRELLIS, EasyMocap) are optional
and listed in `requirements-gpu.txt`.

## 2. Try it on a synthetic scene (no phones needed)

```bash
python -m cli.mv4d synth  --out captures/synth_rigid --scene rigid      # ~40 s
python -m cli.mv4d calib  --capture captures/synth_rigid --board synthetic
python -m cli.mv4d masks  --capture captures/synth_rigid
python -m cli.mv4d measure --capture captures/synth_rigid --resolution 96
python -m cli.mv4d template --capture captures/synth_rigid --object rigid   # ~2-4 min
python -m cli.mv4d track  --capture captures/synth_rigid                   # ~2 min
python -m cli.mv4d appearance --capture captures/synth_rigid
python -m cli.mv4d export --capture captures/synth_rigid
python -m cli.mv4d eval   --capture captures/synth_rigid
```

Open `captures/synth_rigid/export/viewer.html` in a browser, and read
`captures/synth_rigid/eval/metrics.md`. Scenes: `rigid`, `articulated`, `soft`.
Synthetic scenes include the ground truth (`gt/`), so every stage is measured.

## 3. Real capture

1. **Print the board**: `python -m cli.mv4d board --paper a4 --out board_a4.pdf`.
   Print at 100 % ("actual size") and check one square with a ruler (50 mm on A4).
2. **Film** (details in PLAN.md section 6): 4 phones on tripods, about 90° apart,
   1-2 m away, **looking down 25-45°**; 60 fps, locked focus/exposure/white
   balance, stabilisation off. Without moving the phones record:
   `board/` (3 s, board flat where the object will be), `empty/` (3 s, empty
   scene), optionally `lens/` (board waved in front of each phone, 20-30 s),
   then the take: clap, rest pose 2-3 s, motion 5-10 s, clap.
3. Put the videos in a capture folder:

```
captures/take01/
  raw/   cam_00.mp4 cam_01.mp4 cam_02.mp4 cam_03.mp4
  board/ cam_00.mp4 ...        empty/ cam_00.mp4 ...        lens/ cam_00.mp4 ...  (optional)
```

4. Run:

```bash
python -m cli.mv4d sync  --capture captures/take01 --fps 30 --width 1280
python -m cli.mv4d all   --capture captures/take01 --object generic --board a4
```

or stage by stage as in section 2. Every stage writes a `report.json` in its
folder; masks also write contact sheets (`masks/contact_cam_XX.jpg`) to check by eye.

## 4. Which template?

| `--object` | Use for | How the template is made | Motion |
|---|---|---|---|
| `generic` | anything (default, always works) | smoothed visual hull of the rest frame | deformation graph |
| `rigid` | objects that do not bend | one hull carved from ALL frames (shape-from-silhouette across time) | rotation + translation |
| `ai` | any object, best shape | TRELLIS / Hunyuan3D-2 mesh (GPU), aligned automatically | deformation graph |
| `person` | people | SMPL-X fitted with EasyMocap (GPU, external) | SMPL-X pose |

For `ai`: run `template --object ai` once without `--mesh`; it writes masked
crops to `template/ai_inputs/`. Generate a mesh from them with TRELLIS or
Hunyuan3D-2 on a GPU, then run `template --object ai --mesh generated.glb`.

## 5. What is in the code

| Folder | Milestone | Contents |
|---|---|---|
| `synthetic/` | M1 | test scenes with ground truth, rendered on CPU |
| `mv4d/sync.py` | M2 | clap / flash sync, drift check, frame export |
| `mv4d/calib/` | M3 | ChArUco board + PDF, lens and pose calibration, exports to COLMAP / nerfstudio / EasyMocap / Blender |
| `mv4d/masks/` | M4 | empty-scene subtraction (CPU), SAM 3 / SAM 2 adapters (GPU), cleaning |
| `mv4d/measure/` | M5 | visual hull (voxel carving), Depth Anything 3 + metric alignment, point fusion |
| `mv4d/template/` | M6 | template adapters (generic, rigid fusion, AI, SMPL-X) |
| `mv4d/track/` | M7 | motion models, energy terms, the tracker, 2D point tracks |
| `mv4d/appearance/` | M8 | UV texture baking; mesh-bound Gaussians (GPU) |
| `mv4d/export/` | M9 | smoothing, animated GLB, PLY frames, HTML viewer |
| `mv4d/eval/` | M10 | metrics, leave-one-camera-out, tables and plots |
| `mv4d/cameras.py`, `render_cpu.py`, `geometry.py`, `io.py` | | camera model, CPU rasterizer, Kabsch / ICP / triangulation, capture folder |
| `cli/mv4d.py` | | command line |
| `learning/` | | week-1 exercises (triangulation, checkerboard) |

### The tracker in one paragraph

For every frame, starting from the rest frame, the motion parameters are
optimised with Adam (coarse to fine) to minimise

`E = E_sil + E_out + E_photo + E_trk + E_pts + E_reg + E_temp`

* **E_sil / E_out**: a 2D Chamfer distance between the mask and the projected
  surface in every camera (every outline pixel covered; every surface point inside).
* **E_photo**: each surface point keeps its rest-frame colour; in cameras that
  see it head-on the image colour must match. This sees motion *inside* the
  outline (spinning, sliding).
* **E_trk**: optional optical-flow tracks (`tracks2d`) attached to vertices.
* **E_pts**: optional fused depth points.
* **E_reg**: as-rigid-as-possible (deformation graph), **E_temp**: smooth motion.

Frames start from a constant-velocity prediction; a frame whose silhouette IoU
drops below 0.85 is re-initialised by ICP on its visual hull; a final sweep
re-optimises every frame with both neighbours.

## 6. Results on the synthetic scenes (CPU, 30 frames, 960x720)

| Scene / setting | Silhouette IoU | Surface error (Chamfer) | Other |
|---|---|---|---|
| Calibration (lens clips) | | | rotation error 0.04-0.35°, camera position < 1 cm |
| Calibration (floor board only, shared focal) | | | rotation < 0.12°, position ~3 cm (focal 1 % off) |
| Masks (empty-scene subtraction) | 0.982 vs ground truth | | |
| Visual hull | | contains 99.3-99.8 % of the true surface | |
| **Rigid** box, rigid-fusion template | 0.94 (min 0.92) | **9.2 mm** (per-frame hull: 18.0 mm) | rotation error 1.3° mean, position 2.2 mm |
| **Articulated** (bends + spins 70°), generic hull template | 0.94-0.96 | 6.7-7.1 mm (hull: 6.9 mm) | spin recovered 19° of 70°; surface drift 23 mm |
| **Articulated**, accurate template (AI-template path) | 0.965 | **4.9 mm** | spin recovered **67° of 70°**; drift **9.7 mm** |
| **Soft** ball (squash and stretch), generic hull template | 0.98 (min 0.97) | 9.7 mm (hull: 10.6 mm) | surface drift 12.3 mm |

What this shows (useful for the report):

* Tracking a template beats the per-frame visual hull when the template is good
  (rigid: half the surface error) and gives one consistent mesh over time.
* **The template is what limits Route C.** With 4 cameras 90° apart, the hull of
  a round object has a roughly square cross-section; spinning a square changes its
  outline, so the silhouette terms resist the true spin. With an accurate template
  (rigid fusion, AI template, SMPL-X) the photometric term recovers the motion.
* Known limitation: frame-to-frame jitter of the deformation graph (mean vertex
  acceleration ~5-7 mm/frame² vs ~1 for the true motion) is reduced to ~2 by the
  export smoothing; a stronger temporal model is a good next step.

## 7. Tests

```bash
python -m pytest -q tests/test_core.py        # unit tests, seconds
python -m pytest -q tests/test_pipeline.py    # calibration + end-to-end on small scenes, ~8 min on CPU
```

## 8. What was not tested here

The GPU adapters were written against each project's documented API but could
not be run in the CPU build environment: SAM 3 / SAM 2 (`mv4d/external/sam.py`),
Depth Anything 3 (`mv4d/measure/depth.py: predict_depth_da3`), CoTracker3
(`mv4d/track/tracks2d.py: cotracker_video`), gsplat Gaussians
(`mv4d/appearance/gaussians.py`), SMPL-X / EasyMocap (`mv4d/template/smplx_person.py`).
Check them against the current READMEs on the GPU machine before the first run;
each is isolated in one function so a fix stays local.

## 9. Licences of optional tools

SMPL-X and SMAL: research licence. Depth Anything 3 LARGE/GIANT: CC BY-NC 4.0
(SMALL/BASE/METRIC/MONO: Apache 2.0). SAM 3: Meta SAM licence. nvdiffrast:
NVIDIA non-commercial. All fine for a student project; list them in the report.
