# MultiView4D — Route C build plan

Template-based 4D reconstruction of a moving object of any type from 4 synchronized phone videos.

This file is the implementation plan for Claude Code. Read it fully before writing code, then build it milestone by milestone, in order.

---

## Update: several objects, capture area, main pipeline only

The code now follows only the main (GPU) pipeline and handles several objects
that may hide each other. The CPU alternatives were removed (empty-scene masks,
SAM 2, the no-depth mode, optical-flow tracks, the generic hull template, flash
sync, floor-only lens calibration, `learning/`). Changes:

* **Masks (M4)**: SAM 3.1 instances for each prompt; one id per object in all
  cameras (each camera paints the union hull's voxels with its ids, shared voxels
  summed over ~30 frames, Hungarian matching; works when objects touch);
  label masks (0 background, k object k); `objects.json` at the capture root.
* **Measure (M5)**: occlusion-aware hulls: only background carves the union hull,
  then each voxel goes to the object seen in front (z-buffer per pixel); depth
  fused per object. Outputs in `measure/obj_kk/`.
* **Template (M6)**: one per object, type from `objects.json` (person | ai | rigid);
  rigid fusion lets pixels of other objects abstain.
* **Tracks (M7)**: CoTracker3 per object, queries on visible template vertices.
* **Tracking (M7)**: per object; outline term only next to background, photometric
  term only on this object's pixels, IoU ignores occluder pixels.
* **Appearance, export, eval (M8-M10)**: per object; one GLB with all objects;
  per-object metrics matched to the ground truth; Route A per object.
* **Tests**: a two-object synthetic scene with occlusions (`synth --scene multi`);
  GPU models replaced by ground-truth stand-ins in `tests/fakes.py`.

* **Capture area** (`mv4d/area.py`): only the square between the cameras is
  rebuilt (box on the floor, camera positions moved inwards by a margin, up to a
  height). Object matching, hulls and depth alignment work inside it.
* **Still part (M5c, `mv4d/static/`)**: floor and objects that never move, found
  without prompts by depth carving over cameras and time; textured floor polygon,
  coloured still-object meshes; exported in the same GLB.

The milestone sections below describe the first (single-object) implementation;
the README describes the current commands.

## Status (first implementation)

| Milestone | Status | Measured on synthetic scenes |
|---|---|---|
| M1 synthetic scenes | done | 3 scenes, GT cameras / meshes / masks, lens clips |
| M2 sync | done | offsets within 2 ms, drift 0 |
| M3 ChArUco calibration + exports | done | lens clips: rot <= 0.35°, position <= 1 cm; COLMAP round-trip exact |
| M4 masks | done (CPU); SAM 3 / SAM 2 adapters untested | IoU 0.982 vs GT |
| M5 hull + depth + fusion | done (CPU); Depth Anything 3 adapter untested | hull contains 99.3-99.8 % of the surface; fused points 0.9 mm (GT-depth path) |
| M6 templates | generic, rigid fusion, AI alignment done; SMPL-X untested; SMAL not started | rigid fusion: 8 mm from true shape; AI alignment IoU 0.96, 4.4 mm |
| M7 tracker | done (+ photometric term, optical-flow tracks); CoTracker3 adapter untested | see README section 6 |
| M8 appearance | UV texture done; Gaussians untested (GPU) | PSNR 22.7 / SSIM 0.83 in-sample (rigid) |
| M9 export + viewer | done | GLB with morph targets, viewer checked in a headless browser |
| M10 evaluation | done (LOO implemented, not run on the full scenes) | |

Next steps: reduce deformation-graph jitter (stronger temporal model or a global
optimisation over all frames), run the GPU adapters, first real capture.

---

## 0. Instructions for Claude Code

- **Work one milestone at a time.** A milestone is done only when its acceptance tests pass. Don't start the next one before that.
- **Test on synthetic data first.** Milestone 1 builds a synthetic data generator with ground truth. Every later milestone is tested on it before any real capture is used.
- **Everything must run on Windows and Linux.** Python CLIs only, `pathlib` for paths, no bash-only scripts. The user's laptop is Windows x64. GPU work runs on a lab machine or Colab.
- **CPU path for every stage up to tracking.** GPU-only tools (SAM, Depth Anything 3, gsplat, TRELLIS) must be optional, behind a flag, with a CPU fallback or a clear error message.
- **Check external APIs before using them.** For every third-party library (SAM 3.1/SAM 2, Depth Anything 3, CoTracker3, EasyMocap, PyTorch3D/nvdiffrast, gsplat, TRELLIS/Hunyuan3D-2), read its current README and use the documented API. Don't rely on remembered function names. Wrap each one in a thin adapter in `mv4d/external/` so the rest of the code doesn't depend on its API.
- **Pin versions.** Keep `requirements.txt` (core, CPU) and `requirements-gpu.txt` (optional). Note any tool that needs its own environment.
- **Keep it simple.** Prefer NumPy/PyTorch code the students can read over clever abstractions. Comment the geometry (projection, coordinate frames) clearly; the team is new to computer vision.
- **Log and save intermediate results** (images, PLY files, JSON reports) in each stage's output folder, so failures can be inspected visually.

### Existing code (from the starter kit)

| File | Keep / change |
|---|---|
| `scripts/sync_videos.py` | Keep the logic (audio clap / flash, drift check). Move into `mv4d/sync.py` and adapt to the new data layout |
| `scripts/triangulate_demo.py`, `scripts/checkerboard_calib.py` | Keep as learning scripts in `learning/` |
| `scripts/calibrate_colmap.sh` | Replace with ChArUco calibration (milestone 3). Keep COLMAP only as an optional fallback |

---

## 1. The idea in one paragraph

Four cameras around the object, about 90° apart, can't measure every point of a moving object from two views. Route C solves this with **one detailed template mesh** of the object, built once, which is then **deformed frame by frame** so that, seen from each of the 4 cameras, it matches the masks, the measured depth and the tracked points. The output is one mesh with the **same triangles in every frame**, giving stable animation, a texture that sticks to the surface, export to Blender, and **Gaussians attached to the mesh** for photo-realistic rendering.

### Architecture: one generic path, optional adapters

```
                    ┌──────────────── shared phases ────────────────┐
capture → sync → calibrate (ChArUco) → masks → measure (hull + depth)
                                                     │
                     ┌──────── template adapter ─────┴──────┐
                     │ generic: smoothed hull (always works)│
                     │ rigid:   fused hull across time      │
                     │ person:  SMPL-X (EasyMocap)          │
                     │ any:     AI template (TRELLIS/Hy3D-2)│
                     │ animal:  SMAL (stretch goal)         │
                     └─────────────────┬────────────────────┘
                                       │
          4D tracking (one optimiser; motion model chosen by adapter)
                                       │
          appearance (UV texture + mesh-bound Gaussians)
                                       │
          cleanup → export (GLB, splats, viewer) → evaluation
```

**The generic path must work end to end first** (smoothed-hull template + deformation-graph motion). Every adapter is an improvement plugged into the same interfaces. If an adapter fails or isn't built yet, the generic path still produces a result.

---

## 2. Repository layout

```
multiview4d/
  PLAN.md
  README.md
  requirements.txt            # core, CPU
  requirements-gpu.txt        # optional GPU tools
  mv4d/
    __init__.py
    io.py                     # load/save frames, masks, cameras.json, meshes, npz
    cameras.py                # Camera class, projection, conversions between conventions
    sync.py                   # milestone 2
    calib/
      board.py                # ChArUco board definition + printable PDF
      intrinsics.py           # milestone 3
      extrinsics.py
      export.py               # cameras.json → COLMAP / nerfstudio / EasyMocap / Blender
    masks/
      sam.py                  # SAM 3.1 or SAM 2 adapter (GPU)
      background.py           # empty-scene subtraction (CPU fallback)
      refine.py               # morphology, temporal smoothing, checks
    measure/
      hull.py                 # voxel carving + marching cubes
      depth.py                # Depth Anything 3 adapter + scale alignment
      fuse.py                 # depth points ∩ hull, outlier removal
    template/
      base.py                 # TemplateAdapter interface
      generic_hull.py         # smoothed hull of the rest frame
      rigid_fusion.py         # shape-from-silhouette across time
      ai_template.py          # TRELLIS / Hunyuan3D-2 + alignment
      smplx_person.py         # EasyMocap SMPL-X fit
      smal_animal.py          # stretch goal
    track/
      render.py               # differentiable silhouette (and depth) renderer
      motion.py               # motion models: rigid, deformation graph, SMPL-X pose
      energy.py               # E_sil, E_pts, E_trk, E_reg (ARAP), E_temp
      tracks2d.py             # CoTracker3 adapter + triangulation of tracks
      tracker.py              # per-frame optimisation loop + global temporal pass
    appearance/
      uv.py                   # xatlas unwrap + multi-view texture blending
      gaussians.py            # mesh-bound Gaussians trained with gsplat
    export/
      smooth.py               # temporal filtering, floor cut
      glb.py                  # animated GLB (morph targets) and per-frame PLY
      viewer/                 # three.js page: mesh animation + camera overlay
    eval/
      metrics.py              # IoU, PSNR, SSIM, LPIPS, Chamfer, temporal stability
      loo.py                  # leave-one-camera-out runner
      report.py               # tables (CSV/Markdown) and plots
    external/                 # thin wrappers around third-party APIs
  synthetic/
    make_scene.py             # milestone 1
    assets/                   # a few test meshes (rigid, person-like, deforming)
  cli/
    mv4d.py                   # one entry point: `python -m cli.mv4d <stage> --capture ...`
  tests/
  learning/                   # starter-kit learning scripts
  captures/                   # data (git-ignored)
```

---

## 3. Data conventions

### 3.1 Capture folder

```
captures/<name>/
  raw/        cam_00.mp4 … cam_03.mp4          # the take, in camera order
  board/      cam_00.mp4 … cam_03.mp4          # 3 s, board flat on the floor
  lens/       cam_00.mp4 … cam_03.mp4          # optional, board waved in front of each camera
  empty/      cam_00.mp4 … cam_03.mp4          # 3 s, empty scene
  frames/     cam_00/frame_00000.png …         # synced frames (milestone 2)
  sync.json
  calib/      cameras.json                     # milestone 3
  masks/      cam_00/frame_00000.png …         # milestone 4 (white = object)
  depth/      cam_00/frame_00000.npy …         # milestone 5 (metres)
  measure/    hull_00000.ply, points_00000.ply …
  template/   template.ply (+ adapter files, e.g. smplx_params.npz)
  track/      verts.npy (T × V × 3), faces.npy, params.npz, report.json
  appearance/ texture.png, uv.npz, gaussians.ply
  export/     animation.glb, frames/*.ply, viewer.html, renders/*.mp4
  eval/       metrics.csv, plots/
```

Frame numbering is identical across cameras: `frame_00042.png` is the same instant in every `cam_XX` folder.

### 3.2 cameras.json

- **World frame:** right-handed, metres, origin at the board centre, **Y up**, camera 0 roughly on +Z.
- **Camera frame:** OpenCV (x right, y down, z forward).
- **Projection:** `x_cam = R @ X_world + t`, `pixel = K @ x_cam / z`. Camera centre `C = -R.T @ t`.

```json
{
  "convention": "x_cam = R @ X_world + t; pixel = K @ x_cam / z; world Y up; metres",
  "cameras": [
    {"name": "cam_00", "width": 1920, "height": 1080,
     "K": [[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
     "dist": [k1, k2, p1, p2, k3],
     "R": [[...], [...], [...]], "t": [tx, ty, tz],
     "center": [X, Y, Z],
     "reproj_error_px": 0.4}
  ]
}
```

Undistort frames and masks once in milestone 3 (save undistorted frames, set `dist` to zeros in a `cameras_undistorted.json`), so later stages use a pure pinhole model.

### 3.3 Tracking output

- `faces.npy`: (F, 3) int, the template's triangles, same for every frame.
- `verts.npy`: (T, V, 3) float32, vertex positions in world coordinates per frame.
- `params.npz`: motion-model parameters per frame (rigid pose, graph node transforms, or SMPL-X pose).
- `report.json`: per-frame silhouette IoU per camera, energies, iterations, failures and re-initialisations.

---

## 4. Milestones

Each milestone lists what to build, then **acceptance tests**. Tests on synthetic data have numeric thresholds and go in `tests/`.

### M1. Synthetic scenes with ground truth (CPU)

Build `synthetic/make_scene.py`: render 4 cameras around an animated mesh, on CPU.

- Scenes: (a) **rigid** object rotating and translating, (b) **articulated** shape (e.g. a simple two-link "arm" or a skinned cylinder bending), (c) **soft** deformation (a sphere squashing). Textured with a procedural pattern so photometric terms work.
- Cameras: 4 on a circle, 90° apart, 1.5–2.5 m, looking down 25–45°, 640×480 by default. Option to perturb camera poses slightly (to test calibration errors).
- Outputs, in the capture-folder layout above: RGB frames, ground-truth masks, ground-truth depth, `cameras.json`, ground-truth mesh per frame (`gt/verts.npy`, `gt/faces.npy`), a rendered **ChArUco board** frame per camera (for M3), an empty-scene frame.
- Implementation: CPU rendering with `trimesh` ray casting or `pyrender` offscreen. Choose whichever installs reliably on Windows; document it.

**Acceptance:** the generator runs on Windows CPU in under 2 minutes for 30 frames; projecting GT vertices with `cameras.json` lands inside the GT masks (≥ 99 % of visible vertices).

### M2. Synchronisation and frame export

Port `scripts/sync_videos.py` into `mv4d/sync.py`:
- Audio clap onset (default) or light flash; end-event drift check; constant-fps frame export with identical numbering; optional downscale.
- Also apply the same offsets to the `board/` and `empty/` clips when they're recorded in the same session as the take.
- Synthetic test: generate 4 videos from M1 frames with known offsets and a clap sound (ffmpeg), then recover the offsets.

**Acceptance:** recovered offsets within half a frame on the synthetic test; `sync.json` contains offsets, fps, drift; frame counts identical across cameras.

### M3. Calibration with a ChArUco board

- `calib/board.py`: define the board (OpenCV ChArUco, e.g. 5×7 squares, DICT_5X5) and generate a **printable PDF** at exact scale (A4 and A3 options), with the square size printed on it.
- `calib/intrinsics.py`: from each camera's `lens/` clip, pick 15–30 sharp frames with good corner coverage, detect ChArUco corners (OpenCV ≥ 4.7 `cv2.aruco.CharucoDetector` API), run `calibrateCamera`, save K + distortion. If there's no lens clip, estimate focal length from the floor board frame and EXIF, without distortion, and warn.
- `calib/extrinsics.py`: from the `board/` clip, detect the board in each camera, `solvePnP` (then refine) for each camera's pose relative to the board. Build the world frame (origin board centre, Y up, metres). Report reprojection error and each camera's azimuth and height.
- Undistort all frames (and later masks) once; write `cameras_undistorted.json`.
- `calib/export.py`: write COLMAP text format (`cameras.txt`, `images.txt`), nerfstudio `transforms.json` (camera-to-world, OpenGL axes), EasyMocap `intri.yml`/`extri.yml`, and a Blender import script.
- Fallback (optional): COLMAP on the empty-scene frames plus a walk-around video, scaled with the board if visible.

**Acceptance (synthetic):** rotation error < 0.5°, camera centre error < 1 cm, reprojection error < 0.5 px; exported COLMAP files load back to the same cameras (round-trip test).

### M4. Masks

- `masks/sam.py` (GPU): **SAM 3.1** with a text prompt for the object (e.g. `"person"`, `"teddy bear"`), propagated through each camera's video. If SAM 3.1 isn't available (gated weights, CUDA version), fall back to **SAM 2** with click prompts given in a small JSON file (points per camera on frame 0).
- `masks/background.py` (CPU fallback): empty-scene subtraction in a colour space robust to shadows (e.g. chroma + brightness ratio), plus morphology.
- `masks/refine.py`: fill holes, keep the largest connected component (option to keep several), temporal median over 3 frames, report mask area per frame (flicker check).

**Acceptance (synthetic, CPU fallback):** mean IoU with GT masks > 0.95. On real data: a contact-sheet image per camera (every 10th frame with mask overlay) for visual check.

### M5. Measurement: visual hull + depth

- `measure/hull.py`: voxel carving (vectorised NumPy, optional PyTorch GPU) in a bounding box computed from the cameras' view frusta intersection above the floor; marching cubes (`skimage.measure.marching_cubes`) → `hull_t.ply`. Tolerance option: a voxel may fall outside at most `k` masks (default 0), to survive a bad mask.
- `measure/depth.py` (GPU): **Depth Anything 3** in multi-view mode with the known camera poses as input, if supported; else per-view monocular depth. Align each depth map to metres with a robust scale (and shift, if the model outputs relative depth) fitted to: the floor plane known from calibration (y = 0), and hull surface points visible in that view. Save per-frame `.npy` depth in metres.
- `measure/fuse.py`: back-project masked depth pixels to 3D, keep points inside the hull (with a small margin), statistical outlier removal and voxel down-sampling (Open3D), estimate normals → `points_t.ply`.
- CPU fallback without depth: `points_t.ply` = points sampled on the hull surface.

**Acceptance (synthetic):** hull contains ≥ 99 % of GT surface points; Chamfer distance hull→GT reported; with GT depth injected (to test the code path), fused points are within 1 cm of the GT surface; ≥ 95 % of fused points project inside all masks where visible.

### M6. Template adapters

Interface in `template/base.py`:

```python
class TemplateAdapter:
    name: str
    def build(self, capture, rest_frame: int) -> Template: ...
        # Template = vertices, faces, plus adapter data (e.g. SMPL-X params, skinning)
    def motion_model(self, template) -> MotionModel: ...
        # which parameters the tracker optimises (see M7)
```

Build in this order. Each one must save `template.ply` and pass the same check.

1. **generic_hull** (always available): rest-frame hull (from the rest pose recorded in the capture) → Taubin smoothing → remesh to 10–30k triangles with good triangle quality. Motion model: **deformation graph**.
2. **rigid_fusion**: for rigid objects that turn during the take. Estimate per-frame rigid motion (ICP between fused point clouds, initialised from hull centroids), express all frames' cameras in the object's frame, carve **one** hull from all frames' masks together (shape-from-silhouette across time), Poisson surface. Motion model: **rigid** (6 DoF per frame).
3. **ai_template**: crop the masked rest-frame views, generate a mesh with **TRELLIS** (or Hunyuan3D-2), then align it to the rest-frame hull: scale/rotation/translation search maximising silhouette IoU in the 4 cameras, then ICP. Remesh. Motion model: **deformation graph**.
4. **smplx_person**: run **EasyMocap** multi-view SMPL-X fitting on the rest frame (2D keypoints from its supported detector) using the exported `intri.yml`/`extri.yml`. Then fit per-vertex offsets to the hull and fused points (clothes, hair), regularised by a Laplacian term. Motion model: **SMPL-X pose** per frame (shape and offsets fixed), with an optional small deformation-graph residual.
5. **smal_animal** (stretch goal): same pattern as SMPL-X with SMAL.

Selection: CLI flag `--object {generic,rigid,ai,person,animal}`, with `generic` as default.

**Acceptance:** rest-frame silhouette IoU of the template projected into each camera > 0.90 on synthetic data (generic, rigid, ai if GPU), and on one real capture per adapter that's built.

### M7. 4D tracking (the core)

`track/render.py`: differentiable soft silhouette renderer for a triangle mesh and a pinhole camera. Use **PyTorch3D** (`SoftSilhouetteShader`) or **nvdiffrast**; on CPU, PyTorch3D works at low resolution. Also render depth for the points term (optional).

`track/motion.py`, three motion models sharing one interface (`params → vertices`):
- **rigid**: axis-angle + translation.
- **deformation graph** (embedded deformation): 200–800 nodes sampled on the template (farthest point sampling), each with a rotation (6D representation) and a translation; each vertex is skinned to its k = 4 nearest nodes with normalised weights.
- **SMPL-X pose**: body, hand and face pose + global orientation and translation, through the `smplx` package's forward function, plus fixed offsets.

`track/energy.py`, per frame t:

```
E(t) = w_sil·E_sil + w_pts·E_pts + w_trk·E_trk + w_reg·E_reg + w_temp·E_temp
```

| Term | Definition | Start weight |
|---|---|---|
| E_sil | Mean over cameras of (1 − soft IoU) between rendered silhouette and mask, at the current pyramid level | 1.0 |
| E_pts | One-sided Chamfer from fused points of frame t to the mesh surface (robust, Huber) | 0.5 |
| E_trk | Reprojection error (pixels, Huber) of 3D track points attached to the mesh vs their 2D tracks in each camera | 0.1 |
| E_reg | ARAP over the deformation graph (or SMPL-X pose prior) | 10 |
| E_temp | Acceleration penalty on parameters (frames t−2, t−1, t) | 1.0 |

`track/tracks2d.py`: **CoTracker3** on a grid of points inside the mask, per camera. Triangulate points seen by ≥ 2 cameras at the same frame (from the learning script's method), attach each 3D track to the nearest template vertex at the start frame (barycentric on the closest face).

`track/tracker.py`, procedure:
1. Frame 0 = rest frame, template already aligned (M6).
2. Each next frame starts from the previous parameters (warm start), with a constant-velocity prediction.
3. Coarse to fine: masks at 128 → 256 → full working resolution.
4. Adam, 100–300 iterations per frame (configurable), early stop on energy plateau.
5. Failure check: if silhouette IoU < 0.85 in any camera, re-initialise that frame (rigid ICP to that frame's hull, then optimise again) and log it.
6. After all frames: one **global pass** over all frames jointly with E_temp, to remove jitter.
7. Tracking can run forward from the rest frame and backward to earlier frames.

**Acceptance (synthetic):** rigid scene: rotation error < 1°, translation error < 1 cm per frame. Articulated and soft scenes with the generic template: mean silhouette IoU > 0.92 per camera; mean vertex error vs GT reported; temporal stability (mean vertex acceleration) lower than the per-frame hull baseline. A video of the tracked mesh overlaid on each camera.

### M8. Appearance

- `appearance/uv.py`: unwrap the template once with **xatlas** (2048² atlas). For each texel: find its 3D point at frame t, project into the 4 cameras, test visibility with a z-buffer, weight by viewing angle (cosine to the normal) and distance to the mask edge, blend. Per-camera colour gain correction (fit on overlapping texels). Fill texels no camera sees from their neighbours (inpainting). Output: one static texture (median over frames) and optionally per-frame textures.
- `appearance/gaussians.py` (GPU): **mesh-bound Gaussians** with **gsplat**. Attach 1–3 Gaussians per triangle, parametrised in the triangle's local frame (barycentric position, offset along the normal, rotation and scale relative to the triangle), so they move with the tracked mesh. Train on all frames of 3 cameras, hold out the 4th. Loss: L1 + 0.2·D-SSIM on masked images + alpha loss on masks. Densify on high-error triangles. Export one splat `.ply` per frame (positions computed from the mesh).

**Acceptance:** textured mesh renders recognisably in each camera; held-out-camera PSNR for the Gaussians reported on synthetic and one real capture.

### M9. Cleanup, export, viewer

- `export/smooth.py`: Savitzky–Golay or One-Euro filter on parameters or vertices; cut at the floor (y = 0); report how much the filter moved the vertices.
- `export/glb.py`: animated **GLB with morph targets** (or one keyframe per frame) via `trimesh`/`pygltflib`, with the UV texture; per-frame PLY sequence; MP4 turntable and camera-path renders.
- `export/viewer/`: a single offline HTML page (three.js) that plays the animated GLB, shows the 4 cameras as frusta, and can overlay a camera's input frame when looking through it.
- Blender: a short script that imports the GLB and the cameras.

**Acceptance:** the GLB opens in Blender and in the viewer and plays at the capture's fps; the camera overlay matches the input frame.

### M10. Evaluation

- `eval/metrics.py`: silhouette IoU per camera and frame; PSNR/SSIM/LPIPS (masked and full); Chamfer distance (mm) against GT on synthetic data; temporal stability (mean vertex acceleration, frame-to-frame image difference); runtime and peak GPU memory.
- `eval/loo.py`: leave-one-camera-out. Run the whole route with 3 cameras, render the 4th, repeat for each camera.
- **Baselines** to run on the same data:
  - **Route A**: per-frame visual hull (from M5), vertex-coloured.
  - **Route B** (optional, GPU): 4C4D on the same frames and cameras, through the COLMAP export of M3.
- `eval/report.py`: one table per metric (Markdown and CSV), IoU-over-time plots, a figure grid (4 input views + renders from a 45° viewpoint per method).
- Experiment grid: object types × methods × {4 cameras, 3 cameras (LOO)}, plus the generic template vs each specialised adapter.

**Acceptance:** `python -m cli.mv4d eval --capture <name>` produces the full table and figures for a synthetic scene and one real capture.

---

## 5. CLI

One entry point, one sub-command per stage, all reading and writing the capture folder:

```
python -m cli.mv4d synth     --out captures/synth_rigid --scene rigid
python -m cli.mv4d sync      --capture captures/take01
python -m cli.mv4d board     --paper a4                     # printable PDF
python -m cli.mv4d calib     --capture captures/take01
python -m cli.mv4d masks     --capture captures/take01 --method sam --prompt "person"
python -m cli.mv4d measure   --capture captures/take01 [--no-depth]
python -m cli.mv4d template  --capture captures/take01 --object generic --rest-frame 0
python -m cli.mv4d track     --capture captures/take01
python -m cli.mv4d appearance --capture captures/take01 [--gaussians]
python -m cli.mv4d export    --capture captures/take01
python -m cli.mv4d eval      --capture captures/take01 [--loo] [--baselines A,B]
python -m cli.mv4d all       --capture captures/take01 --object generic
```

Every stage writes a `report.json` in its folder, and skips work whose outputs already exist unless `--force`.

---

## 6. Capture protocol (for the students, summarised)

1. 4 phones on tripods, about 90° apart, 1–2 m from the object, **looking down 25–45°**, landscape, same model if possible.
2. Settings: 1080p, **60 fps**, shutter 1/250 s or faster, **locked** focus, exposure and white balance, stabilisation **off**, HDR/filters off, 1× lens.
3. Record, without moving the phones: **board clip** (3 s, board flat on the floor where the object will be), **empty clip** (3 s), optional **lens clip** per phone (board waved in front, 20–30 s).
4. Start all phones, **clap once**, bring the object in, hold a **rest pose 2–3 s**, perform the motion (5–10 s), clap again, stop.
5. If any phone moved, record the board clip again.
6. Plain background with contrast against the object, soft even light, textured floor not required (the board gives the calibration).

---

## 7. Order of work and timeline (12 weeks)

| Weeks | Milestones | Result |
|---|---|---|
| 1 | M1 synthetic, M2 sync | Synthetic scenes + synced frames |
| 2 | M3 calibration, first real capture | Calibrated rig, `cameras.json` |
| 3 | M4 masks, M5 hull (CPU) | Route A baseline on synthetic and real data |
| 4 | M5 depth + fusion (GPU), M6 generic_hull | First template |
| 5–6 | **M7 tracking with the generic template** | **End-to-end Route C on all synthetic scenes** |
| 7 | M6 rigid_fusion + rigid motion model | Rigid objects |
| 8 | M6 smplx_person | People |
| 9 | M6 ai_template; M8 UV texture | Any object; textured meshes |
| 10 | M8 mesh-bound Gaussians, M9 export + viewer | Realistic renders, GLB, viewer |
| 11 | M10 evaluation, Route B baseline if time | Tables and figures |
| 12 | Report, demo video | Final deliverables |

**Priority if time runs short:** generic path end to end (M1–M7 generic, M9, M10) > rigid > person > UV texture > AI template > Gaussians > animal. The generic path alone is a complete project.

---

## 8. Risks

| Risk | Mitigation |
|---|---|
| Tracking diverges on fast motion | 60 fps, warm start with constant-velocity prediction, coarse-to-fine, IoU-triggered re-initialisation, stronger E_temp |
| Bad masks (shadows, low contrast) | Plain background, soft light, SAM text prompt, hull tolerance `k`, mask contact sheets |
| Hidden regions (underside, hollows) | Come from the template; state it in the report; cameras looking down |
| Topology changes (opening, splitting) | Out of scope; fall back to per-frame hull for those frames and flag them |
| GPU tools hard to install | Each in its own environment if needed; CPU fallbacks; Colab notebooks for SAM, Depth Anything 3, TRELLIS, gsplat |
| Licences | SMPL-X/SMAL (research licence), Depth Anything 3 Large/Giant (CC BY-NC), SAM licence, nvdiffrast (NVIDIA non-commercial): fine for a student project; list them in the README |

---

## 9. References

- Visual hull: Laurentini 1994. Shape-from-silhouette across time: Cheung, Baker, Kanade.
- Embedded deformation: Sumner, Schmid, Pauly 2007. ARAP: Sorkine, Alexa 2007.
- 3D Gaussian Splatting: Kerbl et al. 2023. Mesh-bound Gaussians: GauSTAR (CVPR 2025), MaGS.
- SMPL-X: Pavlakos et al. 2019. EasyMocap (ZJU). SMAL: Zuffi et al. 2017.
- SAM 2 (2024), SAM 3 / 3.1 (Meta, 2025–2026). Depth Anything 3 (ByteDance, 2025). CoTracker3 (Meta).
- Closest work with 4 cameras: MonoFusion (ICCV 2025), 4C4D (CVPR 2026).
