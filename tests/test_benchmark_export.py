import app
from app import (
    export_depth_path,
    export_extrinsic_path,
    export_images_path_for_scene,
    export_node_ids,
    get_scene_annotation,
    get_scene_summary,
    list_available_scenes,
    list_scene_benchmarks,
    load_benchmark_session,
    load_scene_benchmark,
)


def test_export_node_ids_strips_root_object_node():
    query = {
        "node_ids": [0, 15, 19, 21],
        "matched_parts": [
            {
                "path": ["Object", "cabinet", "indoor-plant", "vase#51"],
            }
        ],
    }

    assert export_node_ids(query) == [15, 19, 21]


def test_export_node_ids_keeps_node_ids_without_object_root():
    query = {
        "node_ids": [3, 8],
        "matched_parts": [
            {
                "path": ["cabinet", "drawer"],
            }
        ],
    }

    assert export_node_ids(query) == [3, 8]


def test_export_paths_use_tnt_processed_layout(tmp_path, monkeypatch):
    dataset_root = tmp_path / "TanksAndTemples"
    scene_dir = dataset_root / "Truck"
    (scene_dir / "processed" / "color").mkdir(parents=True)
    (scene_dir / "processed" / "depth").mkdir(parents=True)
    (scene_dir / "processed" / "pose").mkdir(parents=True)
    (scene_dir / "processed" / "intrinsic").mkdir(parents=True)
    (scene_dir / "processed" / "color" / "frame-000000.color.jpg").write_bytes(b"jpg")
    (scene_dir / "processed" / "depth" / "frame-000000.color.npy").write_bytes(b"npy")
    (scene_dir / "processed" / "pose" / "frame-000000.pose.txt").write_text("1 0 0 0\n0 1 0 0\n0 0 1 0\n0 0 0 1\n", encoding="utf-8")
    (scene_dir / "processed" / "intrinsic" / "intrinsic_depth.txt").write_text("1 0 0 0\n0 1 0 0\n0 0 1 0\n0 0 0 1\n", encoding="utf-8")
    (scene_dir / "processed" / "Truck.partnext.json").write_text("{}", encoding="utf-8")
    (scene_dir / "Truck.ply").write_bytes(b"ply")
    monkeypatch.setattr(app, "DATASET_ROOT", dataset_root)

    query = {"frames": [0], "anchor_frame": 0}

    assert export_images_path_for_scene("Truck", query) == ["processed/color/frame-000000.color.jpg"]
    assert export_depth_path("Truck", query) == ["processed/depth/frame-000000.color.npy"]
    assert export_extrinsic_path("Truck", query) == ["processed/pose/frame-000000.pose.txt"]


def test_get_scene_summary_marks_tnt_scene_ready(tmp_path, monkeypatch):
    dataset_root = tmp_path / "TanksAndTemples"
    scene_dir = dataset_root / "Truck"
    (scene_dir / "processed" / "color").mkdir(parents=True)
    (scene_dir / "processed" / "depth").mkdir(parents=True)
    (scene_dir / "processed" / "pose").mkdir(parents=True)
    (scene_dir / "processed" / "intrinsic").mkdir(parents=True)
    (scene_dir / "processed" / "color" / "frame-000001.color.jpg").write_bytes(b"jpg")
    (scene_dir / "processed" / "intrinsic" / "intrinsic_depth.txt").write_text("1 0 0 0\n0 1 0 0\n0 0 1 0\n0 0 0 1\n", encoding="utf-8")
    (scene_dir / "processed" / "Truck.partnext.json").write_text("{}", encoding="utf-8")
    (scene_dir / "Truck.ply").write_bytes(b"ply")
    monkeypatch.setattr(app, "DATASET_ROOT", dataset_root)

    summary = get_scene_summary("Truck")

    assert summary["dataset_type"] == "tnt"
    assert summary["is_ready"] is True
    assert summary["first_frame"] == 1
    assert summary["last_frame"] == 1


def test_list_available_scenes_includes_tnt_root(tmp_path, monkeypatch):
    replica_root = tmp_path / "Replica"
    tnt_root = tmp_path / "TanksAndTemples"

    replica_scene = replica_root / "room0"
    (replica_scene / "color").mkdir(parents=True)
    (replica_scene / "depth").mkdir(parents=True)
    (replica_scene / "extrinsic").mkdir(parents=True)
    (replica_scene / "intrinsic").mkdir(parents=True)
    (replica_scene / "color" / "frame-000000.color.jpg").write_bytes(b"jpg")
    (replica_scene / "intrinsic" / "intrinsic_depth.txt").write_text("1 0 0 0\n0 1 0 0\n0 0 1 0\n0 0 0 1\n", encoding="utf-8")
    (replica_scene / "room0_mesh.ply").write_bytes(b"ply")
    (replica_scene / "room0.partnext.json").write_text("{}", encoding="utf-8")

    tnt_scene = tnt_root / "Truck"
    (tnt_scene / "processed" / "color").mkdir(parents=True)
    (tnt_scene / "processed" / "depth").mkdir(parents=True)
    (tnt_scene / "processed" / "pose").mkdir(parents=True)
    (tnt_scene / "processed" / "intrinsic").mkdir(parents=True)
    (tnt_scene / "processed" / "color" / "frame-000001.color.jpg").write_bytes(b"jpg")
    (tnt_scene / "processed" / "intrinsic" / "intrinsic_depth.txt").write_text("1 0 0 0\n0 1 0 0\n0 0 1 0\n0 0 0 1\n", encoding="utf-8")
    (tnt_scene / "processed" / "Truck.partnext.json").write_text("{}", encoding="utf-8")
    (tnt_scene / "Truck.ply").write_bytes(b"ply")

    monkeypatch.setattr(app, "DATASET_ROOT", replica_root)
    monkeypatch.setattr(app, "TNT_DATASET_ROOT", tnt_root)

    scenes = list_available_scenes()
    scene_names = {scene["scene"] for scene in scenes}

    assert "room0" in scene_names
    assert "Truck" in scene_names


def test_get_scene_annotation_reads_point_masks_for_pointcloud(tmp_path):
    annotation_path = tmp_path / "Truck.partnext.json"
    annotation_path.write_text(
        '{"geometry_type":"pointcloud","point_masks":{"0":[1,2,3]},"hierarchyList":[{"name":"root","nodeId":0,"children":[{"name":"part","nodeId":1,"maskId":0}]}]}',
        encoding="utf-8",
    )

    geometry_type, masks, hierarchy = get_scene_annotation(annotation_path)

    assert geometry_type == "pointcloud"
    assert masks == {"0": [1, 2, 3]}
    assert hierarchy[0]["children"][0]["maskId"] == 0


def test_load_scene_benchmark_reads_legacy_frames(tmp_path, monkeypatch):
    bench_dir = tmp_path / "room0"
    bench_dir.mkdir()
    (bench_dir / "room0.benchmark.json").write_text(
        '{"querys":[{"name":"chair","frames":[37,23,51],"query_point":[532,437],"node_ids":[0,15,19,21]}]}',
        encoding="utf-8",
    )
    monkeypatch.setattr(app, "get_scene_benchmark_dir", lambda scene: bench_dir)

    loaded = load_scene_benchmark("room0", "room0.benchmark.json")

    assert loaded["name"] == "room0"
    assert loaded["filename"] == "room0.benchmark.json"
    assert loaded["queries"] == [{
        "id": loaded["queries"][0]["id"],
        "name": "chair",
        "frames": [23, 37, 51],
        "query_point": [532, 437],
        "node_ids": [0, 15, 19, 21],
        "matched_parts": [],
        "anchor_frame": 37,
        "status": "archived",
        "updated_at": loaded["queries"][0]["updated_at"],
    }]


def test_load_scene_benchmark_reads_relative_paths(tmp_path, monkeypatch):
    bench_dir = tmp_path / "room1"
    bench_dir.mkdir()
    (bench_dir / "room1.benchmark.json").write_text(
        '{"querys":[{"images_path":["color/frame-000433.color.jpg","color/frame-000394.color.jpg"],"query_point":[518,464],"node_ids":[0,1,7]}]}',
        encoding="utf-8",
    )
    monkeypatch.setattr(app, "get_scene_benchmark_dir", lambda scene: bench_dir)

    loaded = load_scene_benchmark("room1", "room1.benchmark.json")
    query = loaded["queries"][0]

    assert query["frames"] == [394, 433]
    assert query["anchor_frame"] == 433
    assert query["query_point"] == [518, 464]
    assert query["node_ids"] == [0, 1, 7]


def test_benchmark_read_endpoint_returns_queries(tmp_path, monkeypatch):
    bench_dir = tmp_path / "Truck"
    bench_dir.mkdir()
    (bench_dir / "Truck.benchmark.json").write_text(
        '{"querys":[{"frames":[0,12],"query_point":[20,40],"node_ids":[3,8]}]}',
        encoding="utf-8",
    )
    monkeypatch.setattr(app, "get_scene_benchmark_dir", lambda scene: bench_dir)

    client = app.app.test_client()
    response = client.get("/api/benchmark/scene/Truck/benchmarks/Truck.benchmark.json")

    assert response.status_code == 200
    payload = response.get_json()
    assert payload["ok"] is True
    assert payload["filename"] == "Truck.benchmark.json"
    assert payload["queries"][0]["frames"] == [0, 12]
    assert payload["queries"][0]["anchor_frame"] == 0


def test_list_scene_benchmarks_includes_legacy_scene_file(tmp_path, monkeypatch):
    scene_dir = tmp_path / "room0-scene"
    scene_dir.mkdir()
    legacy_root = tmp_path / "benchmarks"
    legacy_root.mkdir()
    (legacy_root / "room0.benchmark.json").write_text(
        '{"querys":[{"frames":[37,23,51],"query_point":[532,437],"node_ids":[0,15,19,21]}]}',
        encoding="utf-8",
    )
    monkeypatch.setattr(app, "get_scene_benchmark_dir", lambda scene: scene_dir)
    monkeypatch.setattr(app, "BENCHMARK_DIR", legacy_root)

    benchmarks = list_scene_benchmarks("room0")

    assert [item["filename"] for item in benchmarks] == ["room0.benchmark.json"]
    assert benchmarks[0]["query_count"] == 1


def test_load_scene_benchmark_reads_legacy_scene_file_from_root(tmp_path, monkeypatch):
    scene_dir = tmp_path / "room1-scene"
    scene_dir.mkdir()
    legacy_root = tmp_path / "benchmarks"
    legacy_root.mkdir()
    (legacy_root / "room1.benchmark.json").write_text(
        '{"querys":[{"images_path":["color/frame-000433.color.jpg","color/frame-000394.color.jpg"],"query_point":[518,464],"node_ids":[0,1,7]}]}',
        encoding="utf-8",
    )
    monkeypatch.setattr(app, "get_scene_benchmark_dir", lambda scene: scene_dir)
    monkeypatch.setattr(app, "BENCHMARK_DIR", legacy_root)

    loaded = load_scene_benchmark("room1", "room1.benchmark.json")

    assert loaded["filename"] == "room1.benchmark.json"
    assert loaded["queries"][0]["frames"] == [394, 433]


def test_load_benchmark_session_rewrites_duplicate_history_ids(tmp_path, monkeypatch):
    bench_root = tmp_path / "benchmarks"
    bench_root.mkdir()
    session_path = bench_root / "room0.session.json"
    session_path.write_text(
        '{"scene":"room0","drafts":[{"id":"dup","frames":[1]}],"archived_queries":[{"id":"dup","frames":[2]},{"id":"dup","frames":[3]}],"current_query":{"id":"dup","frames":[4]}}',
        encoding="utf-8",
    )
    monkeypatch.setattr(app, "BENCHMARK_DIR", bench_root)

    session = load_benchmark_session("room0")
    history_ids = [item["id"] for item in session["drafts"] + session["archived_queries"]]

    assert len(history_ids) == 3
    assert len(set(history_ids)) == 3
    assert session["current_query"]["id"] == "dup"
