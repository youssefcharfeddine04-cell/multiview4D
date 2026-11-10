"""
M9c - A single offline HTML page to look at the result.

* plays the animated GLB (orbit with the mouse),
* shows the 4 cameras as small pyramids,
* "look through camera k" puts the virtual camera exactly where phone k was and
  overlays its real photo (adjustable opacity): a direct visual check of the
  tracking and the calibration.

Everything (model and photos) is embedded in the file, so it works offline by
double-clicking it. three.js is loaded from unpkg (needs internet the first time).
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

import cv2
import numpy as np

from ..cameras import Camera

THREE = "https://unpkg.com/three@0.160.0"

TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>MultiView4D Viewer</title>
<style>
  :root { --bg:#f2f4f7; --panel:#ffffff; --fg:#1b2430; --muted:#5b6676; --accent:#2a62d4; --line:#d5dbe3; }
  @media (prefers-color-scheme: dark) { :root { --bg:#12161c; --panel:#1b2129; --fg:#e7ecf2; --muted:#9aa6b5; --accent:#7ea2ff; --line:#2d3643; } }
  html, body { margin:0; height:100%; background:var(--bg); color:var(--fg); font:14px system-ui, sans-serif; }
  #wrap { position:relative; height:calc(100% - 52px); display:flex; align-items:center; justify-content:center; }
  #stage { position:relative; width:100%; height:100%; }
  #stage canvas { display:block; width:100%; height:100%; }
  #overlay { position:absolute; inset:0; width:100%; height:100%; object-fit:fill; pointer-events:none; opacity:0; }
  #bar { height:52px; display:flex; gap:8px; align-items:center; padding:0 12px; background:var(--panel); border-top:1px solid var(--line); flex-wrap:wrap; }
  button { background:transparent; color:var(--fg); border:1px solid var(--line); border-radius:6px; padding:5px 10px; cursor:pointer; }
  button.on { border-color:var(--accent); color:var(--accent); }
  label { color:var(--muted); display:flex; gap:6px; align-items:center; }
</style>
<script type="importmap">{"imports":{"three":"__THREE__/build/three.module.js","three/addons/":"__THREE__/examples/jsm/"}}</script>
</head><body>
<div id="wrap"><div id="stage"><img id="overlay" alt=""></div></div>
<div id="bar">
  <button id="play" class="on">Pause</button>
  <button id="free" class="on">Free view</button>
  <span id="cambtns"></span>
  <label>Rest-frame photo <input id="op" type="range" min="0" max="1" step="0.05" value="0.5"></label>
  <label>Frame <span id="fr">0</span></label>
</div>
<script type="module">
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
const DATA = __DATA__;
const stage = document.getElementById("stage"), overlay = document.getElementById("overlay");
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setPixelRatio(window.devicePixelRatio);
stage.prepend(renderer.domElement);
const scene = new THREE.Scene();
scene.add(new THREE.HemisphereLight(0xffffff, 0x666666, 2.2));
const sun = new THREE.DirectionalLight(0xffffff, 1.2); sun.position.set(2, 4, 3); scene.add(sun);
scene.add(new THREE.GridHelper(3, 30, 0x888888, 0x888888));
const free = new THREE.PerspectiveCamera(45, 1, 0.01, 50);
free.position.set(2.2, 1.8, 2.2);
const controls = new OrbitControls(free, renderer.domElement);
controls.target.set(...DATA.target); controls.update();
let active = free, activeCam = -1, mixer = null, playing = true, clipDur = 1;

// phone cameras: OpenCV (x right, y down, z forward) -> three.js (x right, y up, z backward)
const phones = DATA.cameras.map((c, i) => {
  const cam = new THREE.PerspectiveCamera(2 * Math.atan(c.height / 2 / c.fy) * 180 / Math.PI, c.width / c.height, 0.01, 50);
  const R = c.R, m = new THREE.Matrix4();
  m.set(R[0][0], -R[1][0], -R[2][0], c.center[0],
        R[0][1], -R[1][1], -R[2][1], c.center[1],
        R[0][2], -R[1][2], -R[2][2], c.center[2], 0, 0, 0, 1);
  cam.matrixAutoUpdate = false; cam.matrix.copy(m); cam.matrixWorld.copy(m); cam.matrixWorldInverse.copy(m).invert();
  const helper = new THREE.CameraHelper(new THREE.PerspectiveCamera(cam.fov, cam.aspect, 0.05, 0.25));
  helper.camera.matrixAutoUpdate = false; helper.camera.matrix.copy(m); helper.camera.matrixWorld.copy(m);
  helper.camera.updateProjectionMatrix(); helper.update(); scene.add(helper);
  const b = document.createElement("button"); b.textContent = c.name; b.onclick = () => look(i);
  document.getElementById("cambtns").appendChild(b);
  return { cam, button: b, data: c };
});
function look(i) {
  activeCam = i; active = i < 0 ? free : phones[i].cam;
  document.getElementById("free").classList.toggle("on", i < 0);
  phones.forEach((p, k) => p.button.classList.toggle("on", k === i));
  overlay.style.opacity = i < 0 ? 0 : document.getElementById("op").value;
  if (i >= 0) overlay.src = "data:image/jpeg;base64," + phones[i].data.photo;
  resize();
}
document.getElementById("free").onclick = () => look(-1);
document.getElementById("op").oninput = e => { if (activeCam >= 0) overlay.style.opacity = e.target.value; };
document.getElementById("play").onclick = e => { playing = !playing; e.target.textContent = playing ? "Pause" : "Play"; e.target.classList.toggle("on", playing); };

function resize() {
  const W = document.getElementById("wrap").clientWidth, H = document.getElementById("wrap").clientHeight;
  let w = W, h = H;
  if (activeCam >= 0) { const a = phones[activeCam].cam.aspect; if (W / H > a) w = H * a; else h = W / a; }
  stage.style.width = w + "px"; stage.style.height = h + "px";
  renderer.setSize(w, h); free.aspect = w / h; free.updateProjectionMatrix();
}
window.addEventListener("resize", resize); resize();

const bytes = Uint8Array.from(atob(DATA.glb), c => c.charCodeAt(0));
new GLTFLoader().parse(bytes.buffer, "", gltf => {
  gltf.scene.traverse(o => { if (o.isMesh && !o.material.map) { o.material.vertexColors = !!o.geometry.attributes.color; } });
  scene.add(gltf.scene);
  if (gltf.animations.length) { mixer = new THREE.AnimationMixer(gltf.scene); const a = mixer.clipAction(gltf.animations[0]); a.play(); clipDur = gltf.animations[0].duration; }
});
const clock = new THREE.Clock();
renderer.setAnimationLoop(() => {
  const dt = clock.getDelta();
  if (mixer && playing) mixer.update(dt);
  if (mixer) document.getElementById("fr").textContent = Math.round((mixer.time % (clipDur + 1e-6)) * DATA.fps);
  renderer.render(scene, active);
});
</script></body></html>
"""


def write_viewer(path: Path, glb_path: Path, cams: list[Camera], photos: list[np.ndarray], fps: float,
                 target=(0, 0.3, 0), photo_width: int = 960) -> Path:
    cam_data = []
    for c, img in zip(cams, photos):
        s = photo_width / img.shape[1]
        small = cv2.resize(img, (photo_width, int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
        ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
        cam_data.append(dict(name=c.name, width=c.width, height=c.height, fy=float(c.K[1, 1]),
                             R=c.R.tolist(), center=c.center.tolist(),
                             photo=base64.b64encode(jpg.tobytes()).decode()))
    data = dict(glb=base64.b64encode(Path(glb_path).read_bytes()).decode(), cameras=cam_data, fps=fps,
                target=list(map(float, target)))
    html = TEMPLATE.replace("__THREE__", THREE).replace("__DATA__", json.dumps(data))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return path
