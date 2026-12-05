"""
M9b - Animated GLB export (opens in Blender, three.js, Unity, Unreal, Windows 3D Viewer).

Each tracked object keeps the same triangles in every frame, so its animation is
stored as MORPH TARGETS: the base mesh (frame 0) plus, for every frame, how far
each vertex moved. An animation channel turns frame i's morph target fully on at
time i / fps. Still things (the floor of the capture area, still objects) are
plain meshes without morph targets. Everything goes into ONE file: one mesh,
material (with its texture or vertex colours) and node per object, one
animation driving the moving ones.
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np


def _pad4(b: bytes) -> bytes:
    return b + b"\x00" * ((4 - len(b) % 4) % 4)


def write_scene_glb(path: Path, objects: list[dict], fps: float = 30.0) -> Path:
    """objects: [{"name", "verts" (T, V, 3) moving or (V, 3) still, "faces" (F, 3), "appearance": dict or None}, ...]

    appearance (from appearance.npz): "texture", "uvs", "vmap", "uv_faces" for a textured mesh,
    else "vertex_colors", else plain grey.
    """
    import pygltflib as g
    from PIL import Image

    blob = bytearray()
    views, accessors = [], []
    meshes, nodes, materials, textures, images, samplers, channels, anim_samplers = [], [], [], [], [], [], [], []

    def add(data: np.ndarray, comp, typ, target=None, minmax=False) -> int:
        views.append(g.BufferView(buffer=0, byteOffset=len(blob), byteLength=len(data.tobytes()), target=target))
        blob.extend(_pad4(np.ascontiguousarray(data).tobytes()))
        acc = g.Accessor(bufferView=len(views) - 1, componentType=comp, count=len(data), type=typ)
        if minmax:
            acc.min, acc.max = data.min(0).tolist(), data.max(0).tolist()
        accessors.append(acc)
        return len(accessors) - 1

    FLOAT, UINT = g.FLOAT, g.UNSIGNED_INT
    moving = [o for o in objects if np.ndim(o["verts"]) == 3]
    T = len(moving[0]["verts"]) if moving else 1
    times = (np.arange(T) / fps).astype(np.float32)
    i_t = add(times, FLOAT, g.SCALAR)
    accessors[i_t].min, accessors[i_t].max = [float(times[0])], [float(times[-1])]
    i_w = add(np.eye(T, dtype=np.float32).ravel(), FLOAT, g.SCALAR)     # frame i -> only target i is on

    for obj in objects:
        app = obj.get("appearance")
        textured = app is not None and "texture" in app
        still = np.ndim(obj["verts"]) == 2
        verts = obj["verts"][None] if still else obj["verts"]
        if textured:                              # duplicated seam vertices from the UV unwrap
            seq, tri = verts[:, app["vmap"]], app["uv_faces"]
        else:
            seq, tri = verts, obj["faces"]
        seq = seq.astype(np.float32)
        base = seq[0]
        attrs = g.Attributes(POSITION=add(base, FLOAT, g.VEC3, g.ARRAY_BUFFER, minmax=True))
        if textured:
            uv = np.c_[app["uvs"][:, 0], 1 - app["uvs"][:, 1]].astype(np.float32)   # glTF: v = 0 at the top
            attrs.TEXCOORD_0 = add(uv, FLOAT, g.VEC2, g.ARRAY_BUFFER)
            buf = io.BytesIO()
            Image.fromarray(app["texture"]).save(buf, "PNG")
            png = buf.getvalue()
            views.append(g.BufferView(buffer=0, byteOffset=len(blob), byteLength=len(png)))
            blob.extend(_pad4(png))
            images.append(g.Image(bufferView=len(views) - 1, mimeType="image/png"))
            if not samplers:
                samplers.append(g.Sampler())
            textures.append(g.Texture(source=len(images) - 1, sampler=0))
            pbr = g.PbrMetallicRoughness(baseColorTexture=g.TextureInfo(index=len(textures) - 1),
                                         metallicFactor=0.0, roughnessFactor=1.0)
        else:
            if app is not None and "vertex_colors" in app:
                attrs.COLOR_0 = add((app["vertex_colors"][:, :3] / 255.0).astype(np.float32), FLOAT, g.VEC3, g.ARRAY_BUFFER)
            pbr = g.PbrMetallicRoughness(metallicFactor=0.0, roughnessFactor=1.0)
        materials.append(g.Material(pbrMetallicRoughness=pbr, doubleSided=True))
        i_idx = add(tri.astype(np.uint32).ravel(), UINT, g.SCALAR, g.ELEMENT_ARRAY_BUFFER)
        if still:
            prim = g.Primitive(attributes=attrs, indices=i_idx, material=len(materials) - 1)
            meshes.append(g.Mesh(primitives=[prim], name=obj["name"]))
            nodes.append(g.Node(mesh=len(meshes) - 1, name=obj["name"]))
            continue
        targets = [{"POSITION": add(seq[t] - base, FLOAT, g.VEC3, g.ARRAY_BUFFER, minmax=True)} for t in range(T)]
        prim = g.Primitive(attributes=attrs, indices=i_idx, material=len(materials) - 1, targets=targets)
        meshes.append(g.Mesh(primitives=[prim], weights=[1.0] + [0.0] * (T - 1), name=obj["name"]))
        nodes.append(g.Node(mesh=len(meshes) - 1, name=obj["name"]))
        anim_samplers.append(g.AnimationSampler(input=i_t, output=i_w, interpolation="LINEAR"))
        channels.append(g.AnimationChannel(sampler=len(anim_samplers) - 1,
                                           target=g.AnimationChannelTarget(node=len(nodes) - 1, path="weights")))

    gltf = g.GLTF2(scene=0, scenes=[g.Scene(nodes=list(range(len(nodes))))], nodes=nodes, meshes=meshes,
                   accessors=accessors, bufferViews=views, buffers=[g.Buffer(byteLength=len(blob))],
                   materials=materials, textures=textures, images=images, samplers=samplers,
                   animations=[g.Animation(samplers=anim_samplers, channels=channels)] if channels else [])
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
