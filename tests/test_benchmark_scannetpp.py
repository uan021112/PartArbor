import json
import struct

import cv2
import numpy as np
import pytest

import app


def write_scannetpp_iphone_scene(
    tmp_path, *, include_aligned_pose=True, annotated_vertex=None, projected_round_boundary=False
):
    root = tmp_path / "scannetpp"
    scene = "iphone-scene"
    scene_dir = root / scene
    (scene_dir / "scans").mkdir(parents=True)
    (scene_dir / "iphone" / "rgb").mkdir(parents=True)
    (scene_dir / "iphone" / "depth").mkdir()
    mesh_path = scene_dir / "scans" / "mesh_aligned_0.05.ply"
    annotation_path = scene_dir / f"{scene}.partnext.json"
    if annotated_vertex is None:
        mesh_path.write_bytes(b"ply\n")
        annotation_path.write_text("{}", encoding="utf-8")
    else:
        mesh_path.write_bytes(
            (
                "ply\n"
                "format binary_little_endian 1.0\n"
                "element vertex 1\n"
                "property float x\n"
                "property float y\n"
                "property float z\n"
                "end_header\n"
            ).encode("ascii")
            + struct.pack("<fff", *annotated_vertex)
        )
        annotation_path.write_text(
            json.dumps(
                {
                    "geometry_type": "mesh",
                    "vertex_masks": {"0": [0]},
                    "hierarchyList": [
                        {
                            "name": "Object",
                            "nodeId": 0,
                            "children": [{"name": "part", "nodeId": 1, "maskId": 0}],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )

    rgb = np.zeros((6, 8, 3), dtype=np.uint8)
    depth = np.full((3, 4), 2000, dtype=np.uint16)
    assert cv2.imwrite(str(scene_dir / "iphone" / "rgb" / "frame_000007.jpg"), rgb)
    assert cv2.imwrite(str(scene_dir / "iphone" / "depth" / "frame_000007.png"), depth)

    entry = {
        "intrinsic": [[8.0, 0.0, 4.0], [0.0, 6.0, 3.0], [0.0, 0.0, 1.0]],
        # A deliberately unusable legacy pose proves the aligned pose is required.
        "pose": "must-not-be-used",
    }
    if include_aligned_pose:
        entry["aligned_pose"] = np.eye(4).tolist()
    metadata = {"frame_000007": entry}
    if projected_round_boundary:
        frame_eight_pose = np.eye(4)
        frame_eight_pose[0, 3] = -0.9
        metadata["frame_000008"] = {
            "intrinsic": entry["intrinsic"],
            "aligned_pose": frame_eight_pose.tolist(),
        }
        assert cv2.imwrite(str(scene_dir / "iphone" / "rgb" / "frame_000008.jpg"), rgb)
        assert cv2.imwrite(str(scene_dir / "iphone" / "depth" / "frame_000008.png"), depth)
    (scene_dir / "iphone" / "pose_intrinsic_imu.json").write_text(
        json.dumps(metadata), encoding="utf-8"
    )
    return root, scene, scene_dir


@pytest.fixture(autouse=True)
def clear_scannetpp_caches():
    yield
    for name in (
        "load_scannetpp_iphone_metadata",
        "load_scannetpp_iphone_mesh_vertices",
        "load_scannetpp_iphone_rgb_dimensions",
    ):
        helper = getattr(app, name, None)
        if helper is not None and hasattr(helper, "cache_clear"):
            helper.cache_clear()


def test_scannetpp_frame_camera_uses_aligned_pose_and_validates_its_presence(tmp_path, monkeypatch):
    root, scene, _ = write_scannetpp_iphone_scene(tmp_path)
    monkeypatch.setattr(app, "SCANNETPP_IPHONE_ROOT", root)

    intrinsics, aligned_pose = app.load_scannetpp_iphone_frame_camera(scene, 7)

    assert intrinsics == {"fx": 8.0, "fy": 6.0, "cx": 4.0, "cy": 3.0}
    assert np.array_equal(aligned_pose, np.eye(4, dtype=np.float32))

    root, scene, _ = write_scannetpp_iphone_scene(
        tmp_path / "missing-aligned", include_aligned_pose=False
    )
    monkeypatch.setattr(app, "SCANNETPP_IPHONE_ROOT", root)
    app.load_scannetpp_iphone_metadata.cache_clear()

    with pytest.raises(ValueError, match="aligned_pose"):
        app.load_scannetpp_iphone_frame_camera(scene, 7)


def test_scannetpp_rgb_to_depth_mapping_uses_actual_dimensions_and_stays_in_bounds():
    assert app.scannetpp_rgb_to_depth_pixel([0, 0], 1920, 1440, 256, 192) == (0, 0)
    assert app.scannetpp_rgb_to_depth_pixel([960, 720], 1920, 1440, 256, 192) == (128, 96)
    assert app.scannetpp_rgb_to_depth_pixel([1919, 1439], 1920, 1440, 256, 192) == (255, 191)

    with pytest.raises(ValueError, match="RGB bounds"):
        app.scannetpp_rgb_to_depth_pixel([1920, 0], 1920, 1440, 256, 192)


def test_scannetpp_depth_reader_preserves_uint16_and_converts_millimeters(tmp_path, monkeypatch):
    root, scene, _ = write_scannetpp_iphone_scene(tmp_path)
    monkeypatch.setattr(app, "SCANNETPP_IPHONE_ROOT", root)

    raw_depth, metric_depth = app.load_scannetpp_iphone_depth(scene, 7)

    assert raw_depth.dtype == np.uint16
    assert raw_depth.shape == (3, 4)
    assert metric_depth.dtype == np.float32
    assert np.all(metric_depth == np.float32(2.0))


def test_scannetpp_rgb_dimensions_reads_jpeg_header_without_full_decode(tmp_path, monkeypatch):
    root, scene, _ = write_scannetpp_iphone_scene(tmp_path)
    monkeypatch.setattr(app, "SCANNETPP_IPHONE_ROOT", root)

    def fail_full_decode(*_args, **_kwargs):
        raise AssertionError("RGB dimension lookup must not decode the image")

    monkeypatch.setattr(app.cv2, "imread", fail_full_decode)

    assert app.load_scannetpp_iphone_rgb_dimensions(scene, 7) == (8, 6)


def test_scannetpp_intrinsics_scale_with_rgb_and_depth_dimensions():
    scaled = app.scannetpp_intrinsics_for_depth(
        {"fx": 1440.0, "fy": 1080.0, "cx": 960.0, "cy": 720.0},
        1920,
        1440,
        256,
        192,
    )

    assert scaled == {"fx": 192.0, "fy": 144.0, "cx": 128.0, "cy": 96.0}


def test_scannetpp_public_query_and_auto_select_do_not_fall_back_to_legacy_pose(tmp_path, monkeypatch):
    root, scene, _ = write_scannetpp_iphone_scene(tmp_path, include_aligned_pose=False)
    monkeypatch.setattr(app, "SCANNETPP_IPHONE_ROOT", root)

    with pytest.raises(ValueError, match="aligned_pose"):
        app.resolve_query(scene, 7, [4, 3])
    with pytest.raises(ValueError, match="aligned_pose"):
        app.auto_select_frames(scene, 7, [4, 3], view_count=1)


def test_scannetpp_public_query_and_auto_select_use_rgb_depth_mapping(tmp_path, monkeypatch):
    root, scene, _ = write_scannetpp_iphone_scene(
        tmp_path,
        # RGB [4, 3] maps to depth [2, 1], whose back-projection is this vertex.
        annotated_vertex=(0.0, -1.0 / 3.0, 2.0),
    )
    monkeypatch.setattr(app, "SCANNETPP_IPHONE_ROOT", root)

    resolved = app.resolve_query(scene, 7, [4, 3])
    selected = app.auto_select_frames(scene, 7, [4, 3], view_count=1)

    assert resolved["query_point"] == [4, 3]
    assert resolved["depth_point"] == [2, 1]
    assert resolved["nearest_vertex_index"] == 0
    assert resolved["depth_metric"] == pytest.approx(2.0)
    assert resolved["node_ids"] == [0, 1]
    assert selected == {"frame_indices": [7], "candidate_count": 1, "warning": None}


def test_scannetpp_auto_select_clamps_a_rounded_projected_rgb_boundary(tmp_path, monkeypatch):
    root, scene, _ = write_scannetpp_iphone_scene(
        tmp_path,
        annotated_vertex=(0.0, -1.0 / 3.0, 2.0),
        projected_round_boundary=True,
    )
    monkeypatch.setattr(app, "SCANNETPP_IPHONE_ROOT", root)

    selected = app.auto_select_frames(scene, 7, [4, 3], view_count=2)

    # Frame 8 projects to RGB x=7.6, which rounds to 8 and must clamp to 7.
    assert selected == {"frame_indices": [7, 8], "candidate_count": 2, "warning": None}


def test_load_scene_benchmark_parses_scannetpp_underscore_frame_paths(tmp_path, monkeypatch):
    root, scene, scene_dir = write_scannetpp_iphone_scene(tmp_path)
    monkeypatch.setattr(app, "SCANNETPP_IPHONE_ROOT", root)
    (scene_dir / f"{scene}.benchmark.json").write_text(
        '{"querys":[{"images_path":["iphone/rgb/frame_000012.jpg","iphone/rgb/frame_000007.jpg"],"query_point":[4,3],"node_ids":[1]}]}',
        encoding="utf-8",
    )

    query = app.load_scene_benchmark(scene, f"{scene}.benchmark.json")["queries"][0]

    assert query["frames"] == [7, 12]
    assert query["anchor_frame"] == 12
