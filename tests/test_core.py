"""
Fast unit tests (a few seconds each, CPU only). Run:  python -m pytest -q tests
"""
import numpy as np
import pytest
import torch

from mv4d.cameras import Camera, load_cameras, rotation_angle_deg, rotation_y, save_cameras
from mv4d.geometry import axis_angle_to_matrix, icp, kabsch, triangulate


def make_cam(name="c", eye=(0, 1.5, 2.0)):
    return Camera.look_at(name, eye, (0, 0.3, 0), 320, 240, 250.0)


# ------------------------------------------------------------------ cameras
def test_projection_and_backprojection_roundtrip():
    cam = make_cam()
    X = np.random.default_rng(0).uniform(-0.3, 0.3, (50, 3)) + [0, 0.3, 0]
    uv, z = cam.project(X)
    assert (z > 0).all()
    assert np.allclose(cam.backproject(uv, z), X, atol=1e-9)


def test_camera_centre_and_save_load(tmp_path):
    cam = make_cam(eye=(1.0, 2.0, 3.0))
    assert np.allclose(cam.center, [1, 2, 3])
    save_cameras(tmp_path / "c.json", [cam])
    back = load_cameras(tmp_path / "c.json")[0]
    assert np.allclose(back.P, cam.P)


def test_scaled_camera_matches_resized_pixels():
    cam = make_cam()
    X = np.array([[0.1, 0.4, 0.05]])
    u1, _ = cam.project(X)
    u2, _ = cam.scaled(0.5).project(X)
    assert np.allclose((u1 + 0.5) * 0.5 - 0.5, u2, atol=1e-9)


# ------------------------------------------------------------------ geometry
def test_kabsch_and_icp_recover_rigid_motion():
    rng = np.random.default_rng(1)
    A = rng.normal(size=(400, 3))
    R = axis_angle_to_matrix(np.array([0.2, -0.3, 0.1]))
    B = A @ R.T + [0.1, 0.2, -0.3]
    R1, t1, _ = kabsch(A, B)
    assert rotation_angle_deg(R, R1) < 1e-4          # arccos near 1 is not more precise than this
    R2, t2, _ = icp(A, B, iters=50, trim=1.0)
    assert rotation_angle_deg(R, R2) < 0.5


def test_triangulation():
    cams = [make_cam("a", (0, 1.5, 2)), make_cam("b", (2, 1.5, 0))]
    X = np.array([0.05, 0.35, -0.02])
    uvs = [c.project(X[None])[0][0] for c in cams]
    assert np.allclose(triangulate([c.P for c in cams], uvs), X, atol=1e-6)


# ------------------------------------------------------------------ rendering
def test_rasterizer_depth_and_coverage():
    import trimesh
    from mv4d.render_cpu import rasterize
    cam = make_cam()
    m = trimesh.creation.icosphere(3, 0.2)
    m.vertices += [0, 0.3, 0]
    r = rasterize(cam, m.vertices, m.faces)
    uv, z = cam.project(np.array([[0, 0.3, 0]]))
    u, v = np.round(uv[0]).astype(int)
    assert abs(r.depth[v, u] - (z[0] - 0.2)) < 0.005       # front of the sphere
    area = r.mask.sum()
    expected = np.pi * (250 * 0.2 / z[0]) ** 2               # projected disc, roughly
    assert 0.85 < area / expected < 1.15


# ------------------------------------------------------------------ calibration board
def test_board_pose_to_world_frame():
    from mv4d.calib.board import PRESETS, board_pose_to_camera, world_to_board
    spec = PRESETS["a4"]
    cam = make_cam(eye=(0.3, 1.2, 1.5))
    # board pose that this camera would measure: x_cam = R_b X_board + t_b
    Xw = np.random.default_rng(2).uniform(-0.1, 0.1, (10, 3)) * [1, 0, 1]
    Xb = world_to_board(spec, Xw)
    # solve R_b, t_b from the known camera
    R_b, t_b, _ = kabsch(Xb, cam.world_to_cam(Xw))
    R, t = board_pose_to_camera(spec, R_b, t_b)
    assert np.allclose(R, cam.R, atol=1e-9) and np.allclose(t, cam.t, atol=1e-9)


# ------------------------------------------------------------------ sync
def test_clap_detection():
    from mv4d.sync import clap_time
    sr = 16000
    x = np.random.default_rng(0).normal(0, 0.003, sr * 3).astype(np.float32)
    i = int(1.234 * sr)
    x[i:i + 400] += 0.8
    assert abs(clap_time(x, sr, 0, 3) - 1.234) < 0.003


# ------------------------------------------------------------------ measurement
def test_depth_alignment_recovers_scale_and_shift():
    from mv4d.measure.depth import align_depth
    rng = np.random.default_rng(0)
    ref = rng.uniform(1.5, 3.0, (60, 80))
    pred = (ref - 0.3) / 2.5 + rng.normal(0, 0.002, ref.shape)
    pred[:5] = 10.0                                            # outliers
    a, b = align_depth(pred, ref, np.ones_like(ref), shift=True)
    assert abs(a - 2.5) < 0.05 and abs(b - 0.3) < 0.05


def test_visual_hull_contains_object():
    import trimesh
    from mv4d.measure.hull import visual_hull
    from mv4d.render_cpu import rasterize
    m = trimesh.creation.box((0.3, 0.2, 0.2))
    m.vertices += [0, 0.2, 0]
    cams = [Camera.look_at(f"c{i}", (2 * np.sin(a), 1.6, 2 * np.cos(a)), (0, 0.2, 0), 320, 240, 250.0)
            for i, a in enumerate(np.radians([0, 90, 180, 270]))]
    masks = [rasterize(c, m.vertices, m.faces).mask for c in cams]
    g = visual_hull(cams, masks, resolution=48)
    pts = m.sample(2000)
    assert g.contains(pts, margin_vox=1).mean() > 0.99


# ------------------------------------------------------------------ tracking pieces
def test_deformation_graph_identity_and_rigid_arap():
    from mv4d.track.motion import DeformationGraph
    rng = np.random.default_rng(0)
    V = rng.normal(size=(500, 3)) * 0.1
    g = DeformationGraph(V, n_nodes=40)
    p = g.init_params()
    assert torch.allclose(g.verts(p), torch.tensor(V, dtype=torch.float32), atol=1e-5)
    p["g_rot"] = torch.tensor([0.0, 0.5, 0.0])                 # a global turn costs nothing
    assert float(g.regulariser(p)) < 1e-10


def test_rigid_motion_rotation():
    from mv4d.track.motion import RigidMotion
    V = np.random.default_rng(0).normal(size=(100, 3))
    m = RigidMotion(V)
    p = m.init_params()
    p["rot"] = torch.tensor([0.0, np.pi / 2, 0.0])
    out = m.verts(p).numpy()
    R = rotation_y(90)
    c = V.mean(0)
    assert np.allclose(out, (V - c) @ R.T + c, atol=1e-5)


def test_glb_export_roundtrip(tmp_path):
    import pygltflib
    import trimesh
    from mv4d.export.glb import write_scene_glb
    m = trimesh.creation.icosphere(1, 0.1)
    seq = np.stack([m.vertices + [0, 0.01 * t, 0] for t in range(5)])
    objs = [dict(name="a", verts=seq, faces=np.asarray(m.faces)),
            dict(name="b", verts=seq + [0.5, 0, 0], faces=np.asarray(m.faces))]
    p = write_scene_glb(tmp_path / "a.glb", objs, fps=10)
    g = pygltflib.GLTF2().load(str(p))
    assert len(g.meshes) == 2 and len(g.meshes[1].primitives[0].targets) == 5
    assert [c.target.node for c in g.animations[0].channels] == [0, 1]
    assert g.animations[0].channels[0].target.path == "weights"


def test_capture_area_is_the_square_between_the_cameras():
    from mv4d.area import CaptureArea
    from synthetic.make_scene import make_cameras
    a = CaptureArea.from_cameras(make_cameras(), margin=0.4, height=2.0)
    assert np.allclose(np.sort(np.abs(a.polygon).max(1)), 1.6)          # cameras at 2 m, 0.4 m margin
    inside = a.contains(np.array([[0, 0.3, 0], [0.6, 0.2, -0.6], [1.3, 0.6, 1.3], [0, 2.5, 0], [0, -0.5, 0]]))
    assert inside.tolist() == [True, True, False, False, False]


def test_depth_carving_finds_a_still_box():
    """A box seen by 4 cameras with exact depth: carving must give the box, not a fat one."""
    import trimesh
    from mv4d.area import CaptureArea
    from mv4d.measure.depth import floor_depth
    from mv4d.render_cpu import rasterize
    from mv4d.static.carve import depth_carve, split_objects
    from synthetic.make_scene import make_cameras
    cams = make_cameras(320, 240, focal=250)
    area = CaptureArea.from_cameras(cams)
    m = trimesh.creation.box((0.4, 0.3, 0.3))
    V, F = np.asarray(m.vertices) + [0.2, 0.15, 0.1], np.asarray(m.faces)
    views = []
    for c in cams:
        d = rasterize(c, V, F).depth
        d = np.where(np.isfinite(d), d, floor_depth(c))
        views.append((c, np.where(np.isfinite(d), d, 10.0), np.zeros(d.shape, bool)))
    pieces = split_objects(depth_carve(area, views, voxel=0.02))
    assert len(pieces) == 1
    g = pieces[0]
    size = np.array(g.occ.shape) * g.voxel
    assert np.all(np.abs(size - [0.4, 0.3, 0.3]) < 0.05), size
