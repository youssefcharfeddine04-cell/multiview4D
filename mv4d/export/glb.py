"""
M9b - Animated GLB export (opens in Blender, three.js, Unity, Unreal, Windows 3D Viewer).

The tracked mesh keeps the same triangles in every frame, so the animation is
stored as MORPH TARGETS: the base mesh (frame 0) plus, for every frame, how far
each vertex moved. An animation channel turns frame i's morph target fully on
at time i / fps. Optionally the UV texture is embedded.
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np


def _pad4(b: bytes) -> bytes:
    return b + b"\x00" * ((4 - len(b) % 4) % 4)


def write_animated_glb(path: Path, verts_seq: np.ndarray, faces: np.ndarray, fps: float = 30.0,
                       uvs: np.ndarray | None = None, vmap: np.ndarray | None = None,
                       uv_faces: np.ndarray | None = None, texture: np.ndarray | None = None,
                       vertex_colors: np.ndarray | None = None) -> Path:
    import pygltflib as g
    from PIL import Image

    if texture is not None:                      # textured: duplicated seam vertices from the UV unwrap
        seq = verts_seq[:, vmap]
        tri = uv_faces
        tex_uv = np.c_[uvs[:, 0], 1 - uvs[:, 1]].astype(np.float32)   # glTF: v = 0 at the top of the image
        colors = None
    else:
        seq, tri, tex_uv = verts_seq, faces, None
        colors = None if vertex_colors is None else (vertex_colors[:, :3] / 255.0).astype(np.float32)
    seq = seq.astype(np.float32)
    base = seq[0]
    T = len(seq)

    blob = bytearray()
    views, accessors = [], []

    def add(data: np.ndarray, comp, typ, target=None, minmax=False) -> int:
        b = _pad4(np.ascontiguousarray(data).tobytes())
        views.append(g.BufferView(buffer=0, byteOffset=len(blob), byteLength=len(data.tobytes()), target=target))
        blob.extend(b)
        acc = g.Accessor(bufferView=len(views) - 1, componentType=comp, count=len(data), type=typ)
        if minmax:
            acc.min, acc.max = data.min(0).tolist(), data.max(0).tolist()
        accessors.append(acc)
        return len(accessors) - 1

    FLOAT, UINT = g.FLOAT, g.UNSIGNED_INT
    i_idx = add(tri.astype(np.uint32).ravel(), UINT, g.SCALAR, g.ELEMENT_ARRAY_BUFFER)
    i_pos = add(base, FLOAT, g.VEC3, g.ARRAY_BUFFER, minmax=True)
    attrs = g.Attributes(POSITION=i_pos)
    if tex_uv is not None:
        attrs.TEXCOORD_0 = add(tex_uv, FLOAT, g.VEC2, g.ARRAY_BUFFER)
    if colors is not None:
        attrs.COLOR_0 = add(colors, FLOAT, g.VEC3, g.ARRAY_BUFFER)
    targets = []
    for t in range(T):
        d = seq[t] - base
        targets.append({"POSITION": add(d, FLOAT, g.VEC3, g.ARRAY_BUFFER, minmax=True)})

    materials, textures, images, samplers = [], [], [], []
    if texture is not None:
        buf = io.BytesIO()
        Image.fromarray(texture).save(buf, "PNG")
        png = buf.getvalue()
        views.append(g.BufferView(buffer=0, byteOffset=len(blob), byteLength=len(png)))
        blob.extend(_pad4(png))
        images.append(g.Image(bufferView=len(views) - 1, mimeType="image/png"))
        samplers.append(g.Sampler())
        textures.append(g.Texture(source=0, sampler=0))
        materials.append(g.Material(pbrMetallicRoughness=g.PbrMetallicRoughness(
            baseColorTexture=g.TextureInfo(index=0), metallicFactor=0.0, roughnessFactor=1.0), doubleSided=True))
    else:
        materials.append(g.Material(pbrMetallicRoughness=g.PbrMetallicRoughness(
            metallicFactor=0.0, roughnessFactor=1.0), doubleSided=True))

    prim = g.Primitive(attributes=attrs, indices=i_idx, material=0, targets=targets)
    mesh = g.Mesh(primitives=[prim], weights=[1.0] + [0.0] * (T - 1))
    # animation: at time i/fps only morph target i is on (linear blend between frames)
    times = (np.arange(T) / fps).astype(np.float32)
    weights = np.eye(T, dtype=np.float32).ravel()
    i_t = add(times, FLOAT, g.SCALAR)
    accessors[i_t].min, accessors[i_t].max = [float(times[0])], [float(times[-1])]
    i_w = add(weights, FLOAT, g.SCALAR)
    anim = g.Animation(samplers=[g.AnimationSampler(input=i_t, output=i_w, interpolation="LINEAR")],
                       channels=[g.AnimationChannel(sampler=0, target=g.AnimationChannelTarget(node=0, path="weights"))])
    gltf = g.GLTF2(scene=0, scenes=[g.Scene(nodes=[0])], nodes=[g.Node(mesh=0, name="tracked_object")],
                   meshes=[mesh], accessors=accessors, bufferViews=views, buffers=[g.Buffer(byteLength=len(blob))],
                   materials=materials, textures=textures, images=images, samplers=samplers, animations=[anim])
    gltf.set_binary_blob(bytes(blob))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    gltf.save_binary(str(path))
    return path


def write_ply_sequence(folder: Path, verts_seq: np.ndarray, faces: np.ndarray, colors=None) -> None:
    from ..io import save_mesh
    folder = Path(folder)
    for t, v in enumerate(verts_seq):
        save_mesh(folder / f"frame_{t:05d}.ply", v, faces, colors)
