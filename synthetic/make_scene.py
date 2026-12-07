"""
M1 - Synthetic test scenes with ground truth (CPU only).

Renders an animated object seen by 4 cameras placed 90 degrees apart, exactly
like the real rig, and writes everything in the capture-folder layout so the
real pipeline can run on it unchanged. Because we know the true cameras and the
true mesh at every frame, every later stage can be tested with numbers.

Scenes
------
rigid       : a textured box that moves and turns (motion = rotation + translation)
articulated : a standing cylinder that bends at a "joint" while turning
soft        : a ball that squashes and stretches
multi       : TWO objects - the bending cylinder, and a box that slides past it and hides
              it from some cameras (tests the multi-object / occlusion pipeline) - plus
              two things that never move: a stool INSIDE the square between the cameras
              (must be rebuilt by the static stage) and a pillar OUTSIDE it (must be ignored)
contact     : the bending cylinder and a box pressed against it in EVERY frame (objects never apart)

Output (captures/<name>/)
-------------------------
frames/cam_XX/frame_NNNNN.png   synced RGB frames (as if sync were already done)
empty/cam_XX/frame_00000.png    empty scene (board on the floor, no object)
board/cam_XX/frame_00000.png    board clip (same as empty here)
lens/cam_XX/frame_NNNNN.png     lens-calibration views (board held in front of each camera)
gt/cameras.json                 true cameras
gt/objects.json                 the objects: id, kind, a SAM 3 prompt that describes it
gt/obj_XX/verts.npy, faces.npy  true mesh of object XX per frame (T, V, 3) and (F, 3)
gt/obj_XX/colors.npy            its true vertex colours
gt/masks/cam_XX/...             true LABEL masks (0 background, k = object k)
gt/static/<name>/verts.npy ...  still things (multi scene), listed in gt/static.json

Usage: python -m synthetic.make_scene --out captures/synth_rigid --scene rigid
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import trimesh

from mv4d.calib.board import PRESETS, board_image
from mv4d.cameras import Camera, rotation_y, rodrigues, save_cameras
from mv4d.io import write_labels, write_rgb
from mv4d.render_cpu import rasterize, shade_uv_texture, shade_vertex_colors

BACKGROUND = (175, 182, 190)          # "wall" colour behind the floor


# ====================================================================== objects
def _dense(mesh: trimesh.Trimesh, max_edge: float) -> tuple[np.ndarray, np.ndarray]:
    v, f = trimesh.remesh.subdivide_to_size(mesh.vertices, mesh.faces, max_edge=max_edge)
    return np.asarray(v, float), np.asarray(f, np.int64)


def _surface_colors(p: np.ndarray, seed: int = 0) -> np.ndarray:
    """A colourful pattern attached to the surface (computed from rest positions)."""
    rng = np.random.default_rng(seed)
    f = rng.uniform(12, 30, (3, 3))
    a = np.sin(p @ f[0]) * np.sin(p @ f[1] + 1.0)
    b = np.sin(p @ f[2] + 2.0)
    base = np.array([200, 60, 50.0])           # red
    alt = np.array([40, 70, 200.0])            # blue
    yellow = np.array([230, 200, 40.0])
    w = (a > 0)[:, None]
    c = np.where(w, base, alt)
    c = np.where((b > 0.6)[:, None], yellow, c)
    return c


class Scene:
    """Rest mesh + a function giving the vertices at time s in [0, 1].

    offset: where the object stands (added to every frame), so several objects can share a scene.
    """

    PROMPTS = {"rigid": "box", "articulated": "cylinder", "soft": "ball", "crossing": "box", "leaning": "box"}

    def __init__(self, kind: str, offset=(0.0, 0.0, 0.0), seed: int = 1):
        self.kind = kind
        self.offset = np.asarray(offset, float)
        if kind in ("rigid", "crossing", "leaning"):
            v, f = _dense(trimesh.creation.box((0.34, 0.22, 0.18)), 0.03)
        elif kind == "articulated":
            v, f = _dense(trimesh.creation.capsule(height=0.46, radius=0.075, count=[24, 24]), 0.03)
            v[:, [1, 2]] = v[:, [2, 1]]                      # capsule axis Z -> Y
            f = f[:, ::-1]                                   # keep outward normals after the swap
            v[:, 1] += 0.08 + 0.23 + 0.075                   # stand on the floor
        elif kind == "soft":
            m = trimesh.creation.icosphere(subdivisions=4, radius=0.22)
            v, f = np.asarray(m.vertices, float), np.asarray(m.faces, np.int64)
            v[:, 1] += 0.32
        else:
            raise ValueError(kind)
        self.rest, self.faces = v, f
        self.colors = _surface_colors(v, seed=seed)

    def verts(self, s: float) -> np.ndarray:
        return self._verts(s) + self.offset

    def _verts(self, s: float) -> np.ndarray:
        v = self.rest.copy()
        if self.kind == "crossing":
            # slides from x = +0.55 to x = -0.55 in front of the scene centre (towards cam_00), turning
            c0 = v.mean(0)
            centre = np.array([0.55 - 1.1 * s, 0.25, 0.0])
            return (v - c0) @ rotation_y(90 * s).T + centre
        if self.kind == "leaning":
            # stands on the floor pressed against the cylinder's side, sliding a little sideways
            c0 = v.mean(0)
            centre = np.array([-0.05 + 0.10 * np.sin(2 * np.pi * s), 0.11, 0.06])
            return (v - c0) @ rotation_y(10 * np.sin(2 * np.pi * s)).T + centre
        if self.kind == "rigid":
            c0 = v.mean(0)
            R = rotation_y(120 * s) @ rodrigues(np.array([np.radians(20) * np.sin(2 * np.pi * s), 0, 0]))
            centre = np.array([0.12 * np.sin(2 * np.pi * s), 0.32 + 0.05 * np.sin(4 * np.pi * s),
                               0.10 * (1 - np.cos(2 * np.pi * s))])
            return (v - c0) @ R.T + centre
        if self.kind == "articulated":
            joint = np.array([0.0, 0.40, 0.0])
            theta = np.radians(55) * np.sin(np.pi * s)       # bend and come back
            Rb = rodrigues(np.array([theta, 0, 0]))
            w = np.clip((v[:, 1] - (joint[1] - 0.06)) / 0.12, 0, 1)
            w = w * w * (3 - 2 * w)                          # smooth blend around the joint
            bent = (v - joint) @ Rb.T + joint
            v = (1 - w)[:, None] * v + w[:, None] * bent
            return v @ rotation_y(70 * s).T
        if self.kind == "soft":
            c = np.array([0.08 * np.sin(2 * np.pi * s), 0.32, 0.0])
            q = 0.28 * np.sin(2 * np.pi * s) ** 2            # squash amount
            d = v - np.array([0, 0.32, 0])
            d *= np.array([1 + 0.45 * q, 1 - q, 1 + 0.45 * q])
            return d + c
        raise ValueError(self.kind)


# ====================================================================== rig and floor
def make_cameras(width=960, height=720, focal=750.0, radius=2.0, height_m=1.8,
                 target=(0, 0.3, 0), perturb_deg=0.0, seed=0) -> list[Camera]:
    """4 cameras, 90 degrees apart, cam_00 on +Z, all looking down at the object."""
    rng = np.random.default_rng(seed)
    cams = []
    for i in range(4):
        a = np.radians(90 * i)
        eye = np.array([radius * np.sin(a), height_m, radius * np.cos(a)])
        tgt = np.asarray(target, float) + rng.normal(0, np.tan(np.radians(perturb_deg)) * radius, 3) * (perturb_deg > 0)
        cams.append(Camera.look_at(f"cam_{i:02d}", eye, tgt, width, height, focal))
    return cams


class Floor:
    """A 3 m x 3 m textured floor with the calibration board in the centre."""

    def __init__(self, size=3.0, px_per_m=600, board="synthetic", seed=3):
        self.size = size
        n = int(size * px_per_m)
        rng = np.random.default_rng(seed)
        noise = cv2.resize(rng.uniform(90, 160, (n // 24, n // 24)), (n, n), interpolation=cv2.INTER_CUBIC)
        tex = np.repeat(noise[..., None], 3, -1) * np.array([1.0, 0.95, 0.85])
        spec = PRESETS[board]
        b = board_image(spec, px_per_m)
        bh, bw = b.shape
        r0 = int(round((size / 2 - spec.size_m[1] / 2) * px_per_m))
        c0 = int(round((size / 2 - spec.size_m[0] / 2) * px_per_m))
        tex[r0:r0 + bh, c0:c0 + bw] = b[..., None]
        self.texture = np.clip(tex, 0, 255).astype(np.uint8)
        h = size / 2
        # world X -> texture column, world Z -> texture row (matches mv4d.calib.board)
        self.verts = np.array([[-h, 0, -h], [h, 0, -h], [h, 0, h], [-h, 0, h]], float)
        self.faces = np.array([[0, 2, 1], [0, 3, 2]])
        corner_uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
        self.face_uvs = corner_uv[self.faces]


_FLOOR_CACHE: dict = {}


def static_props(seed: int = 7) -> list[dict]:
    """Things that never move in the multi scene: a stool inside the capture area,
    a pillar outside it (behind the line between cam_00 and cam_01)."""
    out = []
    for name, size, centre, inside in (("stool", (0.36, 0.42, 0.30), (0.62, 0.21, -0.62), True),
                                       ("pillar", (0.25, 1.2, 0.25), (1.30, 0.60, 1.30), False)):
        v, f = _dense(trimesh.creation.box(size), 0.03)
        v = v + np.asarray(centre)
        rng = np.random.default_rng(seed + len(out))
        wood = np.array([150, 105, 60.0]) if inside else np.array([90, 140, 90.0])
        stripes = 0.75 + 0.25 * np.sin(v @ rng.uniform(15, 40, 3))
        out.append(dict(name=name, verts=v, faces=f, colors=wood * stripes[:, None], inside=inside))
    return out


def render_view(cam: Camera, floor: Floor, verts=None, faces=None, colors=None, ss: int = 2,
                face_obj=None):
    """RGB image and label mask for one camera (supersampled by `ss` for smooth edges).

    face_obj: object id of every triangle (several objects merged into one mesh); the label
              of a pixel is the id of the NEAREST object there, so occlusions are exact.
    """
    c = cam.scaled(ss)
    key = (id(floor), cam.name, ss)
    if key not in _FLOOR_CACHE:                     # the floor never moves: render it once
        rf = rasterize(c, floor.verts, floor.faces)
        _FLOOR_CACHE[key] = (rf.depth, shade_uv_texture(rf, floor.face_uvs, floor.texture, BACKGROUND))
    floor_depth, floor_img = _FLOOR_CACHE[key]
    img = floor_img.copy()
    labels = np.zeros(img.shape[:2], np.uint8)
    if verts is not None:
        ro = rasterize(c, verts, faces)
        front = ro.mask & (ro.depth < floor_depth)
        obj = shade_vertex_colors(ro, faces, colors)
        img[front] = obj[front]
        fo = np.ones(len(faces), np.uint8) if face_obj is None else np.asarray(face_obj, np.uint8)
        labels[front] = fo[ro.face_id[front]]
    img = cv2.resize(img, (cam.width, cam.height), interpolation=cv2.INTER_AREA)
    # majority label per output pixel: render each label as a coverage map, keep the best (>= 50 %)
    small = np.zeros((cam.height, cam.width), np.uint8)
    best = np.full((cam.height, cam.width), 0.5, np.float32)
    for k in np.unique(labels[labels > 0]):
        cov = cv2.resize((labels == k).astype(np.float32), (cam.width, cam.height), interpolation=cv2.INTER_AREA)
        take = cov >= best
        small[take], best[take] = k, cov[take]
    return img, small


def render_lens_clip(cam: Camera, n: int = 15, seed: int = 0, ss: int = 2) -> list[np.ndarray]:
    """Images of the board held in front of the camera at various angles (like a lens clip)."""
    spec = PRESETS["synthetic"]
    ppm = 600
    tex = np.repeat(board_image(spec, ppm)[..., None], 3, -1)
    tex = cv2.copyMakeBorder(tex, 30, 30, 30, 30, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    w, h = spec.size_m[0] + 60 / ppm, spec.size_m[1] + 60 / ppm
    rng = np.random.default_rng(seed)
    c = cam.scaled(ss)
    imgs = []
    for _ in range(n):
        # board centre somewhere in the view at 1.0-1.6 m, tilted up to 40 degrees
        z = rng.uniform(1.0, 1.6)
        u = rng.uniform(0.25, 0.75) * cam.width
        v = rng.uniform(0.25, 0.75) * cam.height
        centre_cam = np.linalg.inv(cam.K) @ np.array([u, v, 1.0]) * z
        R_tilt = rodrigues(rng.uniform(-0.7, 0.7, 3) * np.array([1, 1, 0.3]))
        corners = np.array([[-w / 2, -h / 2, 0], [w / 2, -h / 2, 0], [w / 2, h / 2, 0], [-w / 2, h / 2, 0]])
        pts_cam = corners @ R_tilt.T + centre_cam
        pts_world = (pts_cam - cam.t) @ cam.R
        faces = np.array([[0, 1, 2], [0, 2, 3]])
        uvs = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)[faces]
        r = rasterize(c, pts_world, faces)
        img = shade_uv_texture(r, uvs, tex, BACKGROUND)
        imgs.append(cv2.resize(img, (cam.width, cam.height), interpolation=cv2.INTER_AREA))
    return imgs


# ====================================================================== main
def make_scene(out: Path, scene: str = "multi", frames: int = 30, width: int = 960, height: int = 720,
               perturb_deg: float = 0.0, ss: int = 2, with_calib: bool = False, lens: bool = True) -> Path:
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    if scene == "contact":
        # the two objects touch in EVERY frame (tests matching objects across cameras without gaps)
        objects = [Scene("articulated", offset=(-0.05, 0.0, -0.10), seed=1), Scene("leaning", seed=5)]
        props = []
    elif scene == "multi":
        objects = [Scene("articulated", offset=(-0.05, 0.0, -0.10), seed=1), Scene("crossing", offset=(0, 0, 0.25), seed=5)]
        props = static_props()
    else:
        objects, props = [Scene(scene)], []
    # merge all objects into one mesh for rendering, remembering which triangle belongs to which
    # object (still props: label 0, they are part of the background for the masks)
    face_obj = np.concatenate([np.full(len(o.faces), k + 1) for k, o in enumerate(objects)]
                              + [np.zeros(len(p["faces"]), int) for p in props])
    starts = np.cumsum([0] + [len(o.rest) for o in objects] + [len(p["verts"]) for p in props])
    faces_all = np.concatenate([o.faces + starts[k] for k, o in enumerate(objects)]
                               + [p["faces"] + starts[len(objects) + j] for j, p in enumerate(props)])
    colors_all = np.concatenate([o.colors for o in objects] + [p["colors"] for p in props])
    prop_verts = [p["verts"] for p in props]
    cams = make_cameras(width, height, focal=750.0 * width / 960, perturb_deg=perturb_deg)
    floor = Floor()
    save_cameras(out / "gt" / "cameras.json", cams)
    if with_calib:
        save_cameras(out / "calib" / "cameras.json", cams)

    for cam in cams:
        img, _ = render_view(cam, floor, ss=ss)
        write_rgb(out / "empty" / cam.name / "frame_00000.png", img)
        write_rgb(out / "board" / cam.name / "frame_00000.png", img)
        if lens:
            for i, im in enumerate(render_lens_clip(cam, seed=int(cam.name[-2:]))):
                write_rgb(out / "lens" / cam.name / f"frame_{i:05d}.png", im)

    all_verts = [[] for _ in objects]
    for t in range(frames):
        s = t / max(frames - 1, 1)
        vs = [o.verts(s) for o in objects]
        for k, v in enumerate(vs):
            all_verts[k].append(v)
        for cam in cams:
            img, labels = render_view(cam, floor, np.concatenate(vs + prop_verts), faces_all, colors_all, ss=ss,
                                      face_obj=face_obj)
            write_rgb(out / "frames" / cam.name / f"frame_{t:05d}.png", img)
            write_labels(out / "gt" / "masks" / cam.name / f"frame_{t:05d}.png", labels)

    info = []
    for k, o in enumerate(objects):
        d = out / "gt" / f"obj_{k + 1:02d}"
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "verts.npy", np.asarray(all_verts[k], np.float32))
        np.save(d / "faces.npy", o.faces)
        np.save(d / "colors.npy", o.colors.astype(np.uint8))
        info.append({"id": k + 1, "kind": o.kind, "prompt": Scene.PROMPTS[o.kind]})
    import json
    (out / "gt" / "objects.json").write_text(json.dumps({"scene": scene, "frames": frames, "objects": info}, indent=2))
    for p in props:
        d = out / "gt" / "static" / p["name"]
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "verts.npy", p["verts"].astype(np.float32))
        np.save(d / "faces.npy", p["faces"])
        np.save(d / "colors.npy", np.clip(p["colors"], 0, 255).astype(np.uint8))
    if props:
        (out / "gt" / "static.json").write_text(json.dumps(
            [{"name": p["name"], "inside_area": p["inside"]} for p in props], indent=2))
    return out


def make_raw_videos(capture: Path, offsets_s=(0.0, 0.43, 0.21, 0.67), fps: int = 30,
                    lead_s: float = 1.0, tail_s: float = 1.0) -> list[float]:
    """Turn synthetic frames into 4 'phone videos' that start at different times.

    Each video k starts offsets_s[k] seconds BEFORE camera 0 relative to the clap, i.e.
    the clap happens at (lead_s + offset) in video k. A clap (short click) is added at the
    start and at the end, so mv4d.sync can recover the offsets. Requires ffmpeg.
    """
    import wave
    capture = Path(capture)
    sr = 16000
    for k, cam_dir in enumerate(sorted((capture / "frames").glob("cam_*"))):
        frames = sorted(cam_dir.glob("frame_*.png"))
        lead = lead_s + offsets_s[k]
        n_lead = int(round(lead * fps))
        dur = (n_lead + len(frames)) / fps + tail_s
        tmp = capture / "raw" / f"_{cam_dir.name}"
        tmp.mkdir(parents=True, exist_ok=True)
        first = cv2.imread(str(frames[0]))
        seq = [first] * n_lead + [cv2.imread(str(f)) for f in frames]
        seq += [cv2.imread(str(frames[-1]))] * int(tail_s * fps)
        for i, im in enumerate(seq):
            cv2.imwrite(str(tmp / f"{i:05d}.png"), im)
        # audio: quiet noise + two claps (start at `lead`, end 0.5 s before the end)
        rng = np.random.default_rng(k)
        a = rng.normal(0, 0.003, int(dur * sr))
        for tc in (lead, dur - 0.5):
            i0 = int(tc * sr)
            n = int(0.03 * sr)
            a[i0:i0 + n] += 0.8 * np.sin(2 * np.pi * 1500 * np.arange(n) / sr) * np.exp(-np.arange(n) / (0.008 * sr))
        wav = tmp / "audio.wav"
        with wave.open(str(wav), "w") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
            w.writeframes((np.clip(a, -1, 1) * 32767).astype(np.int16).tobytes())
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-framerate", str(fps), "-i", str(tmp / "%05d.png"),
                        "-i", str(wav), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                        "-shortest", str(capture / "raw" / f"{cam_dir.name}.mp4")], check=True)
        shutil.rmtree(tmp)
    return list(offsets_s)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--scene", choices=["rigid", "articulated", "soft", "multi"], default="multi")
    p.add_argument("--frames", type=int, default=30)
    p.add_argument("--width", type=int, default=960)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--perturb-deg", type=float, default=0.0, help="random error in camera aim")
    p.add_argument("--with-calib", action="store_true", help="also write the true cameras to calib/")
    a = p.parse_args()
    out = make_scene(Path(a.out), a.scene, a.frames, a.width, a.height, a.perturb_deg, with_calib=a.with_calib)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
