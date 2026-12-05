import json
from io import BytesIO

import pytest

import app
from settings import load_settings
from tools.create_demo import generate_demo


@pytest.fixture
def scene(tmp_path, monkeypatch):
    root = tmp_path / "replica"
    scene_dir = generate_demo(root / "demo-cabinet")
    monkeypatch.setattr(app, "DATASET_ROOT", root)
    output = tmp_path / "outputs"
    output.mkdir()
    monkeypatch.setattr(app, "BENCHMARK_DIR", output)
    return scene_dir


def test_config_paths_are_relative_to_config_file(tmp_path):
    config = tmp_path / "settings.json"
    config.write_text(json.dumps({"replica_root": "datasets", "benchmark_dir": "results"}))
    settings = load_settings(config)
    assert settings["replica_root"] == tmp_path / "datasets"
    assert settings["benchmark_dir"] == tmp_path / "results"


@pytest.mark.parametrize("payload", [{"unknown": "data"}, {"replica_root": ""}, []])
def test_config_reports_mistakes(tmp_path, payload):
    config = tmp_path / "settings.json"
    config.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        load_settings(config)


def test_two_workspaces_and_model_upload(scene):
    client = app.app.test_client()
    for path in ("/", "/annotator", "/benchmark"):
        assert client.get(path).status_code == 200
    assert client.get("/buildingnet").status_code == 404
    # The release must serve its rendering dependency without a CDN request.
    assert client.get("/static/vendor/three/build/three.module.js").status_code == 200
    mesh = (scene / "demo-cabinet_mesh.ply").read_bytes()
    response = client.post("/api/upload", data={"file": (BytesIO(mesh), "cabinet.ply")})
    assert response.status_code == 200
    assert client.get(response.json["url"]).data == mesh
    assert client.post("/api/upload", data={"file": (BytesIO(b"bad"), "bad.exe")}).status_code == 400


def test_demo_query_selection_session_export_and_reload(scene):
    client = app.app.test_client()
    base = "/api/benchmark/scene/demo-cabinet"
    assert "demo-cabinet" in [item["scene"] for item in client.get("/api/benchmark/scenes").json["scenes"]]
    assert client.get(base).json["frames"] == list(range(8))
    query = {"anchor_frame": 0, "query_point": [135, 120]}
    resolved = client.post(base + "/resolve-query", json=query)
    assert resolved.status_code == 200, resolved.json
    assert resolved.json["node_ids"] == [0, 1, 3, 4]
    selected = client.post(base + "/auto-select-frames", json={**query, "view_count": 4})
    assert selected.status_code == 200, selected.json
    frames = selected.json["frame_indices"]
    assert len(frames) == 4 and 0 in frames
    archive = {**query, **resolved.json, "frames": frames, "name": "left door", "status": "archived"}
    assert client.post(base + "/session", json={"archived_queries": [archive]}).status_code == 200
    exported = client.post(base + "/export", json={"name": "demo-test"})
    assert exported.status_code == 200, exported.json
    output = exported.json["benchmark"]
    assert exported.json["query_count"] == 1
    item = output["querys"][0]
    assert item["query_point"] == query["query_point"]
    assert item["node_ids"] == [1, 3, 4]
    assert item["images_path"][0] == "color/frame-000000.color.jpg"
    for key in ("images_path", "depth_path", "extrinsic_path"):
        assert all((scene / relative).is_file() for relative in item[key])
    assert not list(scene.glob("*.benchmark.json"))
    saved = app.BENCHMARK_DIR / scene.name / "demo-test.benchmark.json"
    assert json.loads(saved.read_text()) == output
    loaded = client.get(base + "/benchmarks/demo-test.benchmark.json")
    assert loaded.status_code == 200
    assert loaded.json["queries"][0]["anchor_frame"] == 0


def test_demo_background_depth_is_rejected(scene):
    response = app.app.test_client().post("/api/benchmark/scene/demo-cabinet/resolve-query", json={"anchor_frame": 0, "query_point": [0, 0]})
    assert response.status_code == 400
    assert "invalid depth" in response.json["error"]


@pytest.mark.parametrize("name", ["../escape", "/tmp/escape", "..\\escape"])
def test_export_cannot_escape_output_directory(scene, name):
    response = app.app.test_client().post("/api/benchmark/scene/demo-cabinet/export", json={"name": name})
    assert response.status_code == 400


def test_aligned_tnt_paths_match_the_assets_used_for_querying(tmp_path, monkeypatch):
    root = tmp_path / "tnt"
    for directory in ("depth_aligned", "pose_aligned"):
        (root / "Truck" / "processed" / directory).mkdir(parents=True)
    monkeypatch.setattr(app, "TNT_DATASET_ROOT", root)
    query = {"frames": [0], "anchor_frame": 0}
    assert app.export_depth_path("Truck", query) == ["processed/depth_aligned/frame-000000.color.npy"]
    assert app.export_extrinsic_path("Truck", query) == ["processed/pose_aligned/frame-000000.pose.txt"]


def test_original_scene_benchmark_can_still_be_loaded(scene):
    payload = {"querys": [{"frames": [0], "query_point": [135, 120], "node_ids": [1, 3, 4]}]}
    (scene / "original.benchmark.json").write_text(json.dumps(payload))
    assert app.list_scene_benchmarks(scene.name)[0]["name"] == "original"
    assert app.load_scene_benchmark(scene.name, "original.benchmark.json")["queries"][0]["node_ids"] == [1, 3, 4]
