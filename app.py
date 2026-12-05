from __future__ import annotations

import ast
import json
import re
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, send_file, send_from_directory
from werkzeug.utils import secure_filename

from tools.replica_point_part_query import (
    build_mask_to_paths,
    collect_matching_parts,
    find_nearest_vertex,
    load_mesh_vertices,
    read_replica_depth,
    replica_depth_pixel_to_world,
)

from settings import load_settings

SETTINGS = load_settings()
UPLOAD_DIR = SETTINGS["upload_dir"]
DATASET_ROOT = SETTINGS["replica_root"]
TNT_DATASET_ROOT = SETTINGS["tnt_root"]
SCANNETPP_IPHONE_ROOT = SETTINGS["scannetpp_root"]
BUILDINGNET_BENCHMARK_DIR = SETTINGS["buildingnet_benchmark_root"]
BENCHMARK_DIR = SETTINGS["benchmark_dir"]
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {
    ".obj",
    ".stl",
    ".ply",
    ".pcd",
    ".glb",
    ".gltf",
}

app = Flask(__name__, template_folder="templates", static_folder="static")


@app.before_request
def validate_scene_parameter():
    scene = (request.view_args or {}).get("scene")
    if scene is not None and (scene in {".", ".."} or any(ch in scene for ch in '/\\') or any(ord(ch) < 32 for ch in scene)):
        return jsonify({"error": "Invalid scene name"}), 400

FRAME_PATTERN = re.compile(r"^frame-(\d{6})\.color\.jpg$")
BUILDINGNET_FRAME_PATTERN = re.compile(r"^frame-(\d{6})\.png$")
SCANNETPP_IPHONE_FRAME_PATTERN = re.compile(r"^frame_(\d{6})\.jpg$")
BENCHMARK_QUERY_FRAME_PATTERN = re.compile(r"frame[-_](\d{6})")
DEFAULT_INTRINSICS = {
    "fx": 600.0,
    "fy": 600.0,
    "cx": 599.5,
    "cy": 339.5,
    "png_depth_scale": 6553.5,
    "scene_scale": 1.0,
}
THUMB_MAX_WIDTH = 960
SCANNETPP_IPHONE_DEPTH_SCALE = 1000.0
JPEG_SOF_MARKERS = frozenset({
    0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
    0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF,
})


def get_dataset_roots() -> list[Path]:
    roots = [DATASET_ROOT, TNT_DATASET_ROOT, SCANNETPP_IPHONE_ROOT]
    deduped_roots = []
    seen = set()
    for root in roots:
        resolved = root.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        deduped_roots.append(resolved)
    return deduped_roots


def find_scene_dir(scene: str) -> Path:
    scannetpp_scene_dir = SCANNETPP_IPHONE_ROOT / scene
    if is_scannetpp_iphone_scene_dir(scannetpp_scene_dir):
        return scannetpp_scene_dir
    for root in get_dataset_roots():
        candidate = root / scene
        if candidate.is_dir():
            return candidate
    return DATASET_ROOT / scene


def get_scene_dir(scene: str) -> Path:
    return find_scene_dir(scene)


def is_tnt_scene(scene: str) -> bool:
    return (get_scene_dir(scene) / "processed").is_dir()


def is_scannetpp_iphone_scene_dir(scene_dir: Path) -> bool:
    return (
        scene_dir.is_dir()
        and (scene_dir / "scans" / "mesh_aligned_0.05.ply").is_file()
        and (scene_dir / f"{scene_dir.name}.partnext.json").is_file()
        and (scene_dir / "iphone" / "rgb").is_dir()
        and (scene_dir / "iphone" / "depth").is_dir()
        and (scene_dir / "iphone" / "pose_intrinsic_imu.json").is_file()
    )


def is_scannetpp_iphone_scene(scene: str) -> bool:
    return is_scannetpp_iphone_scene_dir(SCANNETPP_IPHONE_ROOT / scene)


def get_scene_dataset_type(scene: str) -> str:
    """Centralized dataset type dispatcher. Single source of truth."""
    if (BUILDINGNET_BENCHMARK_DIR / scene).is_dir():
        return "buildingnet"
    if is_scannetpp_iphone_scene(scene):
        return "scannetpp_iphone"
    if is_tnt_scene(scene):
        return "tnt"
    return "replica"


def is_buildingnet_scene(scene: str) -> bool:
    return get_scene_dataset_type(scene) == "buildingnet"


def get_scene_processed_dir(scene: str) -> Path:
    return get_scene_dir(scene) / "processed"


def is_allowed(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def load_benchmark_session(scene: str) -> dict:
    path = BENCHMARK_DIR / f"{scene}.session.json"
    if path.is_file():
        with path.open("r", encoding="utf-8") as f:
            return normalize_benchmark_session(scene, json.load(f))
    return normalize_benchmark_session(scene, {})


def save_benchmark_session(scene: str, payload: dict) -> None:
    path = BENCHMARK_DIR / f"{scene}.session.json"
    session = normalize_benchmark_session(scene, payload)
    with path.open("w", encoding="utf-8") as f:
        json.dump(session, f, ensure_ascii=False, indent=2)


def make_empty_query() -> dict:
    return {
        "id": uuid4().hex,
        "name": "",
        "frames": [],
        "query_point": None,
        "node_ids": [],
        "matched_parts": [],
        "anchor_frame": None,
        "status": "editing",
        "updated_at": "",
    }


def now_iso() -> str:
    return np.datetime_as_string(np.datetime64("now"), timezone="local")


# ── BuildingNet path functions ──────────────────────────────────


def get_buildingnet_color_path(model_id: str, frame_idx: int) -> Path:
    return BUILDINGNET_BENCHMARK_DIR / model_id / "color" / f"frame-{frame_idx:06d}.png"


def get_buildingnet_depth_path(model_id: str, frame_idx: int) -> Path:
    return BUILDINGNET_BENCHMARK_DIR / model_id / "depth" / f"frame-{frame_idx:06d}.npy"


def get_buildingnet_pose_path(model_id: str, frame_idx: int) -> Path:
    return BUILDINGNET_BENCHMARK_DIR / model_id / "pose" / f"frame-{frame_idx:06d}.pose.txt"


def get_buildingnet_intrinsic_path(model_id: str) -> Path:
    return BUILDINGNET_BENCHMARK_DIR / model_id / "intrinsic" / "intrinsic_depth.txt"


def get_buildingnet_annotation_path(model_id: str) -> Path:
    return BUILDINGNET_BENCHMARK_DIR / model_id / f"{model_id}.partnext.json"


def get_scene_annotation_paths(scene: str) -> tuple[Path, Path]:
    if is_buildingnet_scene(scene):
        return (
            BUILDINGNET_BENCHMARK_DIR / scene / f"{scene}.ply",
            BUILDINGNET_BENCHMARK_DIR / scene / f"{scene}.partnext.json",
        )
    scene_dir = get_scene_dir(scene)
    if is_scannetpp_iphone_scene(scene):
        mesh_candidates = [scene_dir / "scans" / "mesh_aligned_0.05.ply"]
        json_candidates = [scene_dir / f"{scene}.partnext.json"]
    elif is_tnt_scene(scene):
        mesh_candidates = sorted(scene_dir.glob("*.ply"))
        json_candidates = sorted(get_scene_processed_dir(scene).glob("*.partnext.json"))
    else:
        mesh_candidates = sorted(scene_dir.glob("*_mesh.ply"))
        json_candidates = sorted(scene_dir.glob("*.partnext.json"))
    if not mesh_candidates or not json_candidates:
        raise FileNotFoundError(f"Missing annotation assets for scene: {scene}")
    return mesh_candidates[0], json_candidates[0]


def get_scene_color_path(scene: str, frame_idx: int) -> Path:
    if is_buildingnet_scene(scene):
        return get_buildingnet_color_path(scene, frame_idx)
    if is_tnt_scene(scene):
        return get_scene_processed_dir(scene) / "color" / f"frame-{frame_idx:06d}.color.jpg"
    if is_scannetpp_iphone_scene(scene):
        return get_scene_dir(scene) / "iphone" / "rgb" / f"frame_{frame_idx:06d}.jpg"
    return get_scene_dir(scene) / "color" / f"frame-{frame_idx:06d}.color.jpg"


def get_scene_depth_path(scene: str, frame_idx: int) -> Path:
    if is_buildingnet_scene(scene):
        return get_buildingnet_depth_path(scene, frame_idx)
    if is_tnt_scene(scene):
        processed_dir = get_scene_processed_dir(scene)
        depth_dir = processed_dir / "depth_aligned"
        if not depth_dir.is_dir():
            depth_dir = processed_dir / "depth"
        return depth_dir / f"frame-{frame_idx:06d}.color.npy"
    if is_scannetpp_iphone_scene(scene):
        return get_scene_dir(scene) / "iphone" / "depth" / f"frame_{frame_idx:06d}.png"
    return get_scene_dir(scene) / "depth" / f"frame-{frame_idx:06d}.depth.png"


def get_scene_extrinsic_path(scene: str, frame_idx: int) -> Path:
    if is_buildingnet_scene(scene):
        return get_buildingnet_pose_path(scene, frame_idx)
    if is_tnt_scene(scene):
        processed_dir = get_scene_processed_dir(scene)
        pose_dir = processed_dir / "pose_aligned"
        if not pose_dir.is_dir():
            pose_dir = processed_dir / "pose"
        return pose_dir / f"frame-{frame_idx:06d}.pose.txt"
    if is_scannetpp_iphone_scene(scene):
        return get_scene_dir(scene) / "iphone" / "pose_intrinsic_imu.json"
    return get_scene_dir(scene) / "extrinsic" / f"frame-{frame_idx:06d}.txt"


def get_scene_intrinsic_path(scene: str) -> Path:
    if is_buildingnet_scene(scene):
        return get_buildingnet_intrinsic_path(scene)
    if is_tnt_scene(scene):
        return get_scene_processed_dir(scene) / "intrinsic" / "intrinsic_depth.txt"
    if is_scannetpp_iphone_scene(scene):
        return get_scene_dir(scene) / "iphone" / "pose_intrinsic_imu.json"
    return get_scene_dir(scene) / "intrinsic" / "intrinsic_depth.txt"


def get_scene_benchmark_dir(scene: str) -> Path:
    return BENCHMARK_DIR / scene


def get_source_scene_benchmark_dir(scene: str) -> Path:
    if is_buildingnet_scene(scene):
        return BUILDINGNET_BENCHMARK_DIR / scene
    if is_tnt_scene(scene):
        return get_scene_processed_dir(scene)
    return get_scene_dir(scene)


def get_legacy_scene_benchmark_path(scene: str) -> Path:
    return BENCHMARK_DIR / f"{scene}.benchmark.json"


def describe_benchmark_file(path: Path) -> dict:
    name = path.stem.replace(".benchmark", "")
    query_count = 0
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        query_count = len(data.get("querys", []))
    except Exception:
        pass
    return {
        "name": name,
        "filename": path.name,
        "query_count": query_count,
        "path": str(path),
    }


def iter_scene_benchmark_paths(scene: str, filename: str) -> list[Path]:
    safe_name = Path(filename).name
    if safe_name != filename or not safe_name.endswith(".benchmark.json"):
        raise ValueError(f"Invalid benchmark filename: {filename}")
    candidates = [get_scene_benchmark_dir(scene) / safe_name, get_source_scene_benchmark_dir(scene) / safe_name]
    legacy_default_path = get_legacy_scene_benchmark_path(scene)
    if safe_name == legacy_default_path.name and legacy_default_path not in candidates:
        candidates.append(legacy_default_path)
    return candidates


def get_scene_benchmark_export_path(scene: str, name: str = "") -> Path:
    base_name = name if name else scene
    if base_name in {".", ".."} or any(ch in base_name for ch in '/\\') or any(ord(ch) < 32 for ch in base_name):
        raise ValueError("Benchmark name must be a filename, without path separators")
    return get_scene_benchmark_dir(scene) / f"{base_name}.benchmark.json"


def get_scene_benchmark_path(scene: str, filename: str) -> Path:
    for benchmark_path in iter_scene_benchmark_paths(scene, filename):
        if benchmark_path.is_file():
            return benchmark_path
    raise FileNotFoundError(f"Benchmark not found: {filename}")


def list_scene_benchmarks(scene: str) -> list[dict]:
    benchmark_paths: dict[str, Path] = {}
    for bench_dir in [get_source_scene_benchmark_dir(scene), get_scene_benchmark_dir(scene)]:
        if bench_dir.is_dir():
            for path in sorted(bench_dir.glob("*.benchmark.json")):
                benchmark_paths[path.name] = path

    legacy_path = get_legacy_scene_benchmark_path(scene)
    if legacy_path.is_file() and legacy_path.name not in benchmark_paths:
        benchmark_paths[legacy_path.name] = legacy_path

    return [
        describe_benchmark_file(path)
        for _, path in sorted(benchmark_paths.items())
    ]


def parse_benchmark_frame_indices(paths: list[object]) -> list[int]:
    frame_indices = []
    for raw_path in paths:
        path_str = str(raw_path)
        match = BENCHMARK_QUERY_FRAME_PATTERN.search(path_str)
        if not match:
            raise ValueError(f"Cannot parse frame index from benchmark path: {path_str}")
        frame_indices.append(int(match.group(1)))
    return frame_indices


def normalize_benchmark_query_payload(payload: dict, query_index: int) -> dict:
    raw_frames = payload.get("frames")
    if isinstance(raw_frames, list) and raw_frames:
        frames = [int(v) for v in raw_frames]
    else:
        raw_images_path = payload.get("images_path")
        if not isinstance(raw_images_path, list) or not raw_images_path:
            raise ValueError(f"Benchmark query {query_index + 1} must include frames or images_path")
        frames = parse_benchmark_frame_indices(raw_images_path)
    anchor_frame = payload.get("anchor_frame")
    if anchor_frame is None and frames:
        anchor_frame = frames[0]
    return normalize_query_payload({
        "id": uuid4().hex,
        "name": str(payload.get("name") or ""),
        "frames": frames,
        "query_point": payload.get("query_point"),
        "node_ids": payload.get("node_ids", []),
        "matched_parts": payload.get("matched_parts", []),
        "anchor_frame": anchor_frame,
        "status": "archived",
        "updated_at": now_iso(),
    })


def load_scene_benchmark(scene: str, filename: str) -> dict:
    benchmark_path = get_scene_benchmark_path(scene, filename)
    try:
        payload = json.loads(benchmark_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid benchmark JSON: {benchmark_path.name}") from exc
    querys = payload.get("querys", [])
    if not isinstance(querys, list):
        raise ValueError("Benchmark 'querys' must be a list")
    queries = []
    for index, query_payload in enumerate(querys):
        if not isinstance(query_payload, dict):
            raise ValueError(f"Benchmark query {index + 1} must be an object")
        queries.append(normalize_benchmark_query_payload(query_payload, index))
    return {
        "name": benchmark_path.stem.replace(".benchmark", ""),
        "filename": benchmark_path.name,
        "queries": queries,
    }


def load_replica_pose_matrix(pose_path: Path) -> np.ndarray:
    try:
        matrix = np.loadtxt(pose_path, dtype=np.float32)
    except Exception as exc:
        raise ValueError(f"Failed to read pose matrix: {pose_path}") from exc
    if matrix.shape != (4, 4):
        raise ValueError(f"Pose matrix must be 4x4: {pose_path}")
    return matrix


def load_scene_intrinsics(scene: str) -> dict[str, float]:
    intrinsic_path = get_scene_intrinsic_path(scene)
    intrinsics = dict(DEFAULT_INTRINSICS)
    if not intrinsic_path.is_file():
        return intrinsics

    try:
        matrix = np.loadtxt(intrinsic_path, dtype=np.float32)
    except Exception as exc:
        raise ValueError(f"Failed to read intrinsic matrix: {intrinsic_path}") from exc
    if matrix.shape != (4, 4):
        raise ValueError(f"Intrinsic matrix must be 4x4: {intrinsic_path}")

    intrinsics.update({
        "fx": float(matrix[0, 0]),
        "fy": float(matrix[1, 1]),
        "cx": float(matrix[0, 2]),
        "cy": float(matrix[1, 2]),
    })
    return intrinsics


@lru_cache(maxsize=8)
def load_scannetpp_iphone_metadata(scene: str) -> dict:
    metadata_path = get_scene_intrinsic_path(scene)
    try:
        with metadata_path.open("r", encoding="utf-8") as f:
            metadata = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Failed to read ScanNet++ iPhone metadata: {metadata_path}") from exc
    if not isinstance(metadata, dict):
        raise ValueError(f"ScanNet++ iPhone metadata must be an object: {metadata_path}")
    return metadata


def load_scannetpp_iphone_frame_camera(scene: str, frame_idx: int) -> tuple[dict[str, float], np.ndarray]:
    frame_key = f"frame_{frame_idx:06d}"
    entry = load_scannetpp_iphone_metadata(scene).get(frame_key)
    if not isinstance(entry, dict):
        raise ValueError(f"Missing ScanNet++ iPhone metadata for {frame_key}")

    try:
        intrinsic = np.asarray(entry["intrinsic"], dtype=np.float32)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid ScanNet++ iPhone intrinsic for {frame_key}") from exc
    if intrinsic.shape != (3, 3) or not np.isfinite(intrinsic).all():
        raise ValueError(f"ScanNet++ iPhone intrinsic must be finite 3x3 for {frame_key}")

    try:
        aligned_pose = np.asarray(entry["aligned_pose"], dtype=np.float32)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Missing or invalid ScanNet++ aligned_pose for {frame_key}") from exc
    if aligned_pose.shape != (4, 4) or not np.isfinite(aligned_pose).all():
        raise ValueError(f"ScanNet++ aligned_pose must be finite 4x4 for {frame_key}")

    fx, fy = float(intrinsic[0, 0]), float(intrinsic[1, 1])
    if fx <= 0 or fy <= 0:
        raise ValueError(f"ScanNet++ iPhone intrinsic focal lengths must be positive for {frame_key}")
    return {
        "fx": fx,
        "fy": fy,
        "cx": float(intrinsic[0, 2]),
        "cy": float(intrinsic[1, 2]),
    }, aligned_pose


def scannetpp_rgb_to_depth_pixel(
    query_point: list[int],
    rgb_width: int,
    rgb_height: int,
    depth_width: int,
    depth_height: int,
) -> tuple[int, int]:
    if rgb_width <= 0 or rgb_height <= 0 or depth_width <= 0 or depth_height <= 0:
        raise ValueError("ScanNet++ RGB and depth dimensions must be positive")
    rgb_u, rgb_v = int(query_point[0]), int(query_point[1])
    if not (0 <= rgb_u < rgb_width and 0 <= rgb_v < rgb_height):
        raise ValueError(f"Query point ({rgb_u}, {rgb_v}) out of RGB bounds ({rgb_width}, {rgb_height})")
    return (
        min(depth_width - 1, rgb_u * depth_width // rgb_width),
        min(depth_height - 1, rgb_v * depth_height // rgb_height),
    )


def scannetpp_intrinsics_for_depth(
    intrinsics: dict[str, float],
    rgb_width: int,
    rgb_height: int,
    depth_width: int,
    depth_height: int,
) -> dict[str, float]:
    return {
        "fx": intrinsics["fx"] * depth_width / rgb_width,
        "fy": intrinsics["fy"] * depth_height / rgb_height,
        "cx": intrinsics["cx"] * depth_width / rgb_width,
        "cy": intrinsics["cy"] * depth_height / rgb_height,
    }


def load_scannetpp_iphone_depth(scene: str, frame_idx: int) -> tuple[np.ndarray, np.ndarray]:
    depth_path = get_scene_depth_path(scene, frame_idx)
    depth_raw = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    if depth_raw is None:
        raise ValueError(f"Failed to read ScanNet++ iPhone depth: {depth_path}")
    if depth_raw.ndim != 2 or depth_raw.dtype != np.uint16:
        raise ValueError(f"ScanNet++ iPhone depth must be a uint16 single-channel PNG: {depth_path}")
    return depth_raw, depth_raw.astype(np.float32) / SCANNETPP_IPHONE_DEPTH_SCALE


@lru_cache(maxsize=16384)
def load_scannetpp_iphone_rgb_dimensions(scene: str, frame_idx: int) -> tuple[int, int]:
    rgb_path = get_scene_color_path(scene, frame_idx)
    try:
        with rgb_path.open("rb") as f:
            if f.read(2) != b"\xff\xd8":
                raise ValueError("missing JPEG SOI marker")
            while True:
                marker_prefix = f.read(1)
                while marker_prefix == b"\xff":
                    marker_prefix = f.read(1)
                if not marker_prefix:
                    break
                marker = marker_prefix[0]
                if marker in {0xD8, 0xD9, 0x01, *range(0xD0, 0xD8)}:
                    continue
                segment_length_bytes = f.read(2)
                if len(segment_length_bytes) != 2:
                    break
                segment_length = int.from_bytes(segment_length_bytes, "big")
                if segment_length < 2:
                    break
                if marker in JPEG_SOF_MARKERS:
                    dimensions = f.read(5)
                    if len(dimensions) != 5:
                        break
                    height = int.from_bytes(dimensions[1:3], "big")
                    width = int.from_bytes(dimensions[3:5], "big")
                    if width > 0 and height > 0:
                        return width, height
                    break
                f.seek(segment_length - 2, 1)
    except OSError as exc:
        raise ValueError(f"Failed to read ScanNet++ iPhone RGB frame: {rgb_path}") from exc
    raise ValueError(f"Invalid ScanNet++ iPhone JPEG frame: {rgb_path}")


@lru_cache(maxsize=8)
def load_scannetpp_iphone_mesh_vertices(scene: str) -> np.ndarray:
    mesh_path, _ = get_scene_annotation_paths(scene)
    return load_mesh_vertices(mesh_path)


def load_scene_depth(scene: str, frame_idx: int, intrinsics: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    if is_scannetpp_iphone_scene(scene):
        return load_scannetpp_iphone_depth(scene, frame_idx)
    depth_path = get_scene_depth_path(scene, frame_idx)
    if depth_path.suffix == ".npy":
        try:
            depth_raw = np.load(depth_path).astype(np.float32)
        except Exception as exc:
            raise ValueError(f"Failed to read depth array: {depth_path}") from exc
        # BuildingNet: uint16 millimeters → float32 meters
        if is_buildingnet_scene(scene):
            depth_metric = depth_raw / 1000.0
        else:
            depth_metric = depth_raw  # TNT npy is already in meters
        return depth_metric, depth_metric
    return read_replica_depth(
        depth_path,
        png_depth_scale=intrinsics["png_depth_scale"],
        scene_scale=intrinsics["scene_scale"],
    )


def load_scene_annotation(annotation_path: Path) -> tuple[str, dict[str, list[int]], list[dict]]:
    with annotation_path.open("r", encoding="utf-8") as f:
        annotation = json.load(f)

    geometry_type = str(annotation.get("geometry_type", "mesh"))
    mask_field = "point_masks" if geometry_type == "pointcloud" else "vertex_masks"
    raw_masks = annotation.get(mask_field)
    if raw_masks is None:
        raise ValueError(f"Missing {mask_field} for geometry_type={geometry_type}")

    masks = ast.literal_eval(raw_masks) if isinstance(raw_masks, str) else raw_masks
    hierarchy_raw = annotation.get("hierarchyList")
    hierarchy = ast.literal_eval(hierarchy_raw) if isinstance(hierarchy_raw, str) else hierarchy_raw
    if not isinstance(masks, dict):
        raise ValueError(f"{mask_field} must be dict-like")
    if not isinstance(hierarchy, list):
        raise ValueError("hierarchyList must be list-like")
    return geometry_type, {str(k): [int(v) for v in values] for k, values in masks.items()}, hierarchy


def get_scene_annotation(annotation_path: Path) -> tuple[str, dict[str, list[int]], list[dict]]:
    """Compatibility alias for callers using the original benchmark helper name."""
    return load_scene_annotation(annotation_path)


def depth_pixel_to_world(
    u: int,
    v: int,
    metric_depth: float,
    c2w: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> np.ndarray:
    x_cam = (u - cx) / fx * metric_depth
    y_cam = (v - cy) / fy * metric_depth
    z_cam = metric_depth

    p_cam = np.array([x_cam, y_cam, z_cam, 1.0], dtype=np.float32)
    p_world = c2w @ p_cam
    return p_world[:3]


def frame_idx_to_image_path(frame_idx: int) -> str:
    return f"color/frame-{frame_idx:06d}.color.jpg"


def frame_idx_to_image_path_for_scene(scene: str, frame_idx: int) -> str:
    if is_buildingnet_scene(scene):
        return f"color/frame-{frame_idx:06d}.png"
    if is_tnt_scene(scene):
        return f"processed/color/frame-{frame_idx:06d}.color.jpg"
    if is_scannetpp_iphone_scene(scene):
        return f"iphone/rgb/frame_{frame_idx:06d}.jpg"
    return frame_idx_to_image_path(frame_idx)


def frame_idx_to_depth_path(scene: str, frame_idx: int) -> str:
    if is_buildingnet_scene(scene):
        return f"depth/frame-{frame_idx:06d}.npy"
    if is_tnt_scene(scene):
        return get_scene_depth_path(scene, frame_idx).relative_to(get_scene_dir(scene)).as_posix()
    if is_scannetpp_iphone_scene(scene):
        return f"iphone/depth/frame_{frame_idx:06d}.png"
    return f"depth/frame-{frame_idx:06d}.depth.png"


def frame_idx_to_extrinsic_path(scene: str, frame_idx: int) -> str:
    if is_buildingnet_scene(scene):
        return f"pose/frame-{frame_idx:06d}.pose.txt"
    if is_tnt_scene(scene):
        return get_scene_extrinsic_path(scene, frame_idx).relative_to(get_scene_dir(scene)).as_posix()
    if is_scannetpp_iphone_scene(scene):
        return "iphone/pose_intrinsic_imu.json"
    return f"extrinsic/frame-{frame_idx:06d}.txt"


def list_scene_frames(scene: str) -> list[int]:
    if is_buildingnet_scene(scene):
        results_dir = get_buildingnet_color_path(scene, 0).parent
        frame_indices = []
        for path in results_dir.glob("frame-*.png"):
            match = BUILDINGNET_FRAME_PATTERN.match(path.name)
            if match:
                frame_indices.append(int(match.group(1)))
        return sorted(frame_indices)
    if is_scannetpp_iphone_scene(scene):
        results_dir = get_scene_color_path(scene, 0).parent
        return sorted(
            int(match.group(1))
            for path in results_dir.glob("frame_*.jpg")
            for match in [SCANNETPP_IPHONE_FRAME_PATTERN.match(path.name)]
            if match
        )
    results_dir = get_scene_color_path(scene, 0).parent
    frame_indices = []
    for path in results_dir.glob("frame-*.color.jpg"):
        match = FRAME_PATTERN.match(path.name)
        if match:
            frame_indices.append(int(match.group(1)))
    return sorted(frame_indices)


def get_buildingnet_scene_summary(model_id: str) -> dict:
    """BuildingNet场景摘要，使用预渲染视图目录结构。"""
    benchmark_dir = BUILDINGNET_BENCHMARK_DIR / model_id
    color_dir = benchmark_dir / "color"
    intrinsic_path = benchmark_dir / "intrinsic" / "intrinsic_depth.txt"
    has_annotation = get_buildingnet_annotation_path(model_id).is_file()
    frames = sorted(
        int(m.group(1))
        for p in color_dir.glob("frame-*.png")
        for m in [BUILDINGNET_FRAME_PATTERN.match(p.name)]
        if m
    )
    return {
        "scene": model_id,
        "frame_count": len(frames),
        "first_frame": frames[0] if frames else None,
        "last_frame": frames[-1] if frames else None,
        "has_color": color_dir.is_dir(),
        "has_depth": (benchmark_dir / "depth").is_dir(),
        "has_intrinsic": intrinsic_path.is_file(),
        "has_extrinsic": (benchmark_dir / "pose").is_dir(),
        "has_annotation": has_annotation,
        "is_ready": color_dir.is_dir() and intrinsic_path.is_file() and has_annotation and len(frames) > 0,
        "dataset_type": "buildingnet",
    }


def get_scene_summary(scene: str) -> dict:
    color_dir = get_scene_color_path(scene, 0).parent
    depth_dir = get_scene_depth_path(scene, 0).parent
    intrinsic_path = get_scene_intrinsic_path(scene)
    extrinsic_dir = get_scene_extrinsic_path(scene, 0).parent
    frames = list_scene_frames(scene)
    has_annotation = False
    try:
        get_scene_annotation_paths(scene)
        has_annotation = True
    except FileNotFoundError:
        has_annotation = False
    return {
        "scene": scene,
        "frame_count": len(frames),
        "first_frame": frames[0] if frames else None,
        "last_frame": frames[-1] if frames else None,
        "has_color": color_dir.is_dir(),
        "has_depth": depth_dir.is_dir(),
        "has_intrinsic": intrinsic_path.is_file(),
        "has_extrinsic": extrinsic_dir.is_dir(),
        "has_annotation": has_annotation,
        "is_ready": color_dir.is_dir() and depth_dir.is_dir() and intrinsic_path.is_file() and extrinsic_dir.is_dir() and has_annotation and len(frames) > 0,
        "dataset_type": get_scene_dataset_type(scene),
    }


def list_available_scenes() -> list[dict]:
    scenes = []
    seen_names = set()
    for root in get_dataset_roots():
        if not root.is_dir():
            continue
        for child in sorted(root.iterdir()):
            if not child.is_dir() or child.name.startswith(".") or child.name in seen_names:
                continue
            summary = get_scene_summary(child.name)
            if summary["is_ready"]:
                scenes.append(summary)
                seen_names.add(child.name)

    # BuildingNet: iterate benchmark directory for models with rendered views
    if BUILDINGNET_BENCHMARK_DIR.is_dir():
        for child in sorted(BUILDINGNET_BENCHMARK_DIR.iterdir()):
            if not child.is_dir() or child.name.startswith(".") or child.name in seen_names:
                continue
            summary = get_buildingnet_scene_summary(child.name)
            if summary["is_ready"]:
                scenes.append(summary)
                seen_names.add(child.name)

    return scenes


def normalize_query_payload(payload: dict) -> dict:
    query = make_empty_query()
    anchor_frame = payload.get("anchor_frame")
    query.update({
        "id": str(payload.get("id") or query["id"]),
        "name": str(payload.get("name") or ""),
        "frames": sorted({int(v) for v in payload.get("frames", [])}),
        "query_point": payload.get("query_point"),
        "node_ids": [int(v) for v in payload.get("node_ids", [])],
        "matched_parts": payload.get("matched_parts", []),
        "anchor_frame": None if anchor_frame is None else int(anchor_frame),
        "status": str(payload.get("status") or "editing"),
        "updated_at": str(payload.get("updated_at") or now_iso()),
    })
    return query


def normalize_history_queries(payloads: object, seen_ids: set[str]) -> list[dict]:
    if not isinstance(payloads, list):
        return []
    queries = []
    for payload in payloads:
        if not isinstance(payload, dict):
            continue
        query = normalize_query_payload(payload)
        query_id = query["id"]
        if query_id in seen_ids:
            query["id"] = uuid4().hex
        seen_ids.add(query["id"])
        queries.append(query)
    return queries


def normalize_benchmark_session(scene: str, payload: object) -> dict:
    session_payload = payload if isinstance(payload, dict) else {}
    seen_ids: set[str] = set()
    current_payload = session_payload.get("current_query", {})
    return {
        "scene": scene,
        "drafts": normalize_history_queries(session_payload.get("drafts", []), seen_ids),
        "archived_queries": normalize_history_queries(session_payload.get("archived_queries", []), seen_ids),
        "current_query": normalize_query_payload(current_payload if isinstance(current_payload, dict) else {}),
    }


def reorder_frames(anchor_frame: int | None, frames: list[int]) -> list[int]:
    ordered = sorted({int(v) for v in frames})
    if anchor_frame is None or anchor_frame not in ordered:
        return ordered
    return [anchor_frame] + [frame for frame in ordered if frame != anchor_frame]


def export_node_ids(query: dict) -> list[int]:
    node_ids = [int(v) for v in query.get("node_ids", [])]
    matched_parts = query.get("matched_parts", [])
    if not node_ids or not matched_parts:
        return node_ids

    first_part_path = matched_parts[0].get("path", [])
    if first_part_path and first_part_path[0] == "Object":
        return node_ids[1:]
    return node_ids


def export_images_path(query: dict) -> list[str]:
    return [frame_idx_to_image_path(frame_idx) for frame_idx in reorder_frames(query.get("anchor_frame"), query.get("frames", []))]


def export_images_path_for_scene(scene: str, query: dict) -> list[str]:
    return [frame_idx_to_image_path_for_scene(scene, frame_idx) for frame_idx in reorder_frames(query.get("anchor_frame"), query.get("frames", []))]


def export_depth_path(scene: str, query: dict) -> list[str]:
    return [frame_idx_to_depth_path(scene, frame_idx) for frame_idx in reorder_frames(query.get("anchor_frame"), query.get("frames", []))]


def export_extrinsic_path(scene: str, query: dict) -> list[str]:
    return [frame_idx_to_extrinsic_path(scene, frame_idx) for frame_idx in reorder_frames(query.get("anchor_frame"), query.get("frames", []))]


def world_point_to_pixel(
    p_world: np.ndarray,
    w2c: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> tuple[float, float, float] | None:
    """Project a 3D world point onto a camera's image plane.

    Returns (u, v, z_cam) where z_cam is the depth in camera space,
    or None if the point is behind the camera (z_cam <= 0).
    """
    p_world_homo = np.array([p_world[0], p_world[1], p_world[2], 1.0], dtype=np.float32)
    p_cam = w2c @ p_world_homo
    z_cam = float(p_cam[2])
    if z_cam <= 0:
        return None
    u = fx * (float(p_cam[0]) / z_cam) + cx
    v = fy * (float(p_cam[1]) / z_cam) + cy
    return u, v, z_cam


def get_scannetpp_iphone_query_geometry(
    scene: str,
    frame_idx: int,
    query_point: list[int],
) -> tuple[np.ndarray, dict[str, float], np.ndarray, int, int, int, int, float]:
    intrinsics, aligned_pose = load_scannetpp_iphone_frame_camera(scene, frame_idx)
    rgb_width, rgb_height = load_scannetpp_iphone_rgb_dimensions(scene, frame_idx)
    depth_raw, depth_metric = load_scannetpp_iphone_depth(scene, frame_idx)
    depth_height, depth_width = depth_raw.shape
    depth_u, depth_v = scannetpp_rgb_to_depth_pixel(
        query_point, rgb_width, rgb_height, depth_width, depth_height
    )
    metric_depth = float(depth_metric[depth_v, depth_u])
    if not np.isfinite(metric_depth) or metric_depth <= 0:
        raise ValueError(
            f"Invalid ScanNet++ depth at RGB point ({int(query_point[0])}, {int(query_point[1])}) "
            f"mapped to ({depth_u}, {depth_v}): {metric_depth}"
        )
    depth_intrinsics = scannetpp_intrinsics_for_depth(
        intrinsics, rgb_width, rgb_height, depth_width, depth_height
    )
    world_point = depth_pixel_to_world(
        depth_u,
        depth_v,
        metric_depth,
        aligned_pose,
        **depth_intrinsics,
    )
    return world_point, intrinsics, aligned_pose, rgb_width, rgb_height, depth_u, depth_v, metric_depth


def select_visible_frames(
    candidates: list[int], anchor_frame: int, view_count: int
) -> dict:
    if not candidates:
        return {
            "frame_indices": [anchor_frame],
            "candidate_count": 0,
            "warning": "No visible frames found for this query point.",
        }

    candidates = sorted(candidates)
    candidate_count = len(candidates)
    warning = None
    if candidate_count <= view_count:
        selected = candidates
        if candidate_count < view_count:
            warning = f"Found {candidate_count} frames, requested {view_count}."
    elif anchor_frame in candidates:
        remainder = [frame for frame in candidates if frame != anchor_frame]
        other_count = view_count - 1
        if other_count <= 0:
            selected = [anchor_frame]
        else:
            step = len(remainder) / other_count
            selected = sorted({anchor_frame, *(remainder[min(int(round(index * step)), len(remainder) - 1)] for index in range(other_count))})
    else:
        step = candidate_count / view_count
        selected = [candidates[min(int(round(index * step)), candidate_count - 1)] for index in range(view_count)]
    return {
        "frame_indices": selected,
        "candidate_count": candidate_count,
        "warning": warning,
    }


def auto_select_scannetpp_iphone_frames(
    scene: str,
    anchor_frame: int,
    query_point: list[int],
    view_count: int,
    depth_tolerance: float,
) -> dict:
    world_point, _, _, _, _, _, _, _ = get_scannetpp_iphone_query_geometry(
        scene, anchor_frame, query_point
    )
    if view_count == 1:
        return select_visible_frames([anchor_frame], anchor_frame, view_count)

    candidates = []
    for frame_idx in list_scene_frames(scene):
        intrinsics, aligned_pose = load_scannetpp_iphone_frame_camera(scene, frame_idx)
        rgb_width, rgb_height = load_scannetpp_iphone_rgb_dimensions(scene, frame_idx)
        projection = world_point_to_pixel(world_point, np.linalg.inv(aligned_pose), **intrinsics)
        if projection is None:
            continue
        rgb_u, rgb_v, z_cam = projection
        if not (0 <= rgb_u < rgb_width and 0 <= rgb_v < rgb_height):
            continue
        depth_raw, depth_metric = load_scannetpp_iphone_depth(scene, frame_idx)
        depth_height, depth_width = depth_raw.shape
        rounded_rgb_u = min(rgb_width - 1, max(0, int(round(rgb_u))))
        rounded_rgb_v = min(rgb_height - 1, max(0, int(round(rgb_v))))
        depth_u, depth_v = scannetpp_rgb_to_depth_pixel(
            [rounded_rgb_u, rounded_rgb_v],
            rgb_width,
            rgb_height,
            depth_width,
            depth_height,
        )
        actual_depth = float(depth_metric[depth_v, depth_u])
        if actual_depth <= 0:
            continue
        if abs(actual_depth - z_cam) / z_cam <= depth_tolerance:
            candidates.append(frame_idx)
    return select_visible_frames(candidates, anchor_frame, view_count)


def auto_select_frames(
    scene: str,
    anchor_frame: int,
    query_point: list[int],
    view_count: int,
    depth_tolerance: float = 0.20,
) -> dict:
    """Auto-select frames where the query point's 3D world point is visible.

    1. Back-project query point on anchor frame to get 3D world point.
    2. Project that 3D point onto every frame's image plane.
    3. Filter frames where projection is in-bounds AND depth is within tolerance.
    4. Select view_count frames evenly spaced from candidates (anchor always included).

    Returns dict with frame_indices, candidate_count, warning (or None).
    """
    if is_scannetpp_iphone_scene(scene):
        return auto_select_scannetpp_iphone_frames(
            scene, anchor_frame, query_point, view_count, depth_tolerance
        )

    intrinsics = load_scene_intrinsics(scene)
    fx, fy, cx, cy = intrinsics["fx"], intrinsics["fy"], intrinsics["cx"], intrinsics["cy"]

    # Step 1: Back-project query point on anchor frame to 3D world point
    u_q, v_q = int(query_point[0]), int(query_point[1])
    anchor_depth, anchor_depth_metric = load_scene_depth(scene, anchor_frame, intrinsics)
    h, w = anchor_depth.shape[:2]
    if not (0 <= u_q < w and 0 <= v_q < h):
        raise ValueError(f"Query point ({u_q}, {v_q}) out of bounds ({w}, {h})")

    metric_depth = float(anchor_depth_metric[v_q, u_q])
    if not np.isfinite(metric_depth) or metric_depth <= 0:
        raise ValueError(f"Invalid depth at query point: {metric_depth}")

    anchor_extrinsic_path = get_scene_extrinsic_path(scene, anchor_frame)
    c2w_anchor = load_replica_pose_matrix(anchor_extrinsic_path)
    world_point = depth_pixel_to_world(u_q, v_q, metric_depth, c2w_anchor, fx, fy, cx, cy)

    # Step 2: Project 3D point onto every frame and filter
    all_frames = list_scene_frames(scene)
    candidates = []

    for frame_idx in all_frames:
        extrinsic_path = get_scene_extrinsic_path(scene, frame_idx)
        c2w = load_replica_pose_matrix(extrinsic_path)
        w2c = np.linalg.inv(c2w)

        proj = world_point_to_pixel(world_point, w2c, fx, fy, cx, cy)
        if proj is None:
            continue
        pu, pv, z_cam = proj

        # Check in-bounds
        if not (0 <= pu < w and 0 <= pv < h):
            continue

        # Check depth tolerance
        frame_depth, frame_depth_metric = load_scene_depth(scene, frame_idx, intrinsics)
        fu, fv = int(round(pu)), int(round(pv))
        if not (0 <= fu < w and 0 <= fv < h):
            continue
        actual_depth = float(frame_depth_metric[fv, fu])
        if actual_depth <= 0:
            continue
        relative_diff = abs(actual_depth - z_cam) / z_cam
        if relative_diff <= depth_tolerance:
            candidates.append(frame_idx)

    return select_visible_frames(candidates, anchor_frame, view_count)


def resolve_buildingnet_query(model_id: str, frame_idx: int, query_point: list[int]) -> dict:
    """BuildingNet 点云反向投影查询。"""
    # 1. Load intrinsics
    intrinsic_path = get_buildingnet_intrinsic_path(model_id)
    intrinsics = dict(DEFAULT_INTRINSICS)
    if intrinsic_path.is_file():
        matrix = np.loadtxt(intrinsic_path, dtype=np.float32)
        intrinsics.update({
            "fx": float(matrix[0, 0]),
            "fy": float(matrix[1, 1]),
            "cx": float(matrix[0, 2]),
            "cy": float(matrix[1, 2]),
        })
    fx, fy, cx, cy = intrinsics["fx"], intrinsics["fy"], intrinsics["cx"], intrinsics["cy"]

    # 2. Load depth — uint16 mm → float32 meters, filter 65535 sentinel
    depth_path = get_buildingnet_depth_path(model_id, frame_idx)
    depth_raw = np.load(depth_path).astype(np.float32)  # uint16 → float32
    depth_metric = depth_raw / 1000.0  # mm → meters

    h, w = depth_raw.shape[:2]
    u = int(query_point[0])
    v = int(query_point[1])
    if not (0 <= u < w and 0 <= v < h):
        raise ValueError(f"Pixel ({u}, {v}) out of bounds for image size ({w}, {h})")

    depth_raw_value = int(depth_raw[v, u])
    metric_depth = float(depth_metric[v, u])
    if depth_raw_value == 65535:
        raise ValueError(
            f"Pixel ({u}, {v}) is background (no geometry). "
            f"Please click on the visible model surface."
        )
    if not np.isfinite(metric_depth) or metric_depth <= 0:
        raise ValueError(
            f"Pixel ({u}, {v}) has invalid depth value {metric_depth}. "
            f"Please click on the visible model surface."
        )

    # 3. Load camera pose
    pose_path = get_buildingnet_pose_path(model_id, frame_idx)
    c2w = np.loadtxt(pose_path, dtype=np.float32)
    if c2w.shape != (4, 4):
        raise ValueError(f"Invalid pose matrix shape: {c2w.shape}")

    # 4. Back-project 2D to 3D world point
    world_point = depth_pixel_to_world(u, v, metric_depth, c2w, fx, fy, cx, cy)

    # 5. Load point cloud (ASCII PLY) and center it to match render coordinates.
    #    render_buildingnet.py centers the mesh at origin before rendering, so the
    #    exported c2w matrices use a centered coordinate system. The PLY must be
    #    centered identically for nearest-neighbor search to produce correct matches.
    ply_path = BUILDINGNET_BENCHMARK_DIR / model_id / f"{model_id}.ply"
    points = load_ply_xyz_ascii(ply_path)
    ply_center = points.mean(axis=0).astype(np.float32)
    points_centered = points - ply_center

    # 6. Find nearest point in centered coordinates.
    #    world_point is in the centered coordinate system (mesh centered at origin
    #    during rendering), so we search against centered PLY points.
    nearest_idx = int(np.argmin(np.sum((points_centered - world_point)**2, axis=1)))
    nearest_point = points[nearest_idx]

    # 7. Load partnext annotation and match via point_masks
    annotation_path = get_buildingnet_annotation_path(model_id)
    geometry_type, masks, hierarchy = load_scene_annotation(annotation_path)

    mask_to_paths = build_mask_to_paths(hierarchy)
    matching_parts = collect_matching_parts(nearest_idx, masks, mask_to_paths)

    node_ids = []
    for item in matching_parts:
        for node_id in item.get("node_ids", []):
            if node_id is not None and int(node_id) not in node_ids:
                node_ids.append(int(node_id))

    return {
        "query_point": [u, v],
        "node_ids": node_ids,
        "matched_parts": matching_parts,
        "geometry_type": geometry_type,
        "nearest_point_index": int(nearest_idx),
        "nearest_point_xyz": [float(v) for v in nearest_point.tolist()],
        "world_point_xyz": [float(v) for v in world_point.tolist()],
        "depth_raw": depth_raw_value,
        "depth_metric": metric_depth,
    }


def resolve_scannetpp_iphone_query(scene: str, frame_idx: int, query_point: list[int]) -> dict:
    world_point, _, _, _, _, depth_u, depth_v, metric_depth = get_scannetpp_iphone_query_geometry(
        scene, frame_idx, query_point
    )
    mesh_path, annotation_path = get_scene_annotation_paths(scene)
    vertices = load_scannetpp_iphone_mesh_vertices(scene)
    nearest_vertex_idx, nearest_distance = find_nearest_vertex(world_point, vertices)
    geometry_type, masks, hierarchy = load_scene_annotation(annotation_path)
    mask_to_paths = build_mask_to_paths(hierarchy)
    matching_parts = collect_matching_parts(nearest_vertex_idx, masks, mask_to_paths)

    node_ids = []
    for item in matching_parts:
        for node_id in item.get("node_ids", []):
            if node_id is not None and int(node_id) not in node_ids:
                node_ids.append(int(node_id))

    depth_raw, _ = load_scannetpp_iphone_depth(scene, frame_idx)
    return {
        "query_point": [int(query_point[0]), int(query_point[1])],
        "depth_point": [depth_u, depth_v],
        "node_ids": node_ids,
        "matched_parts": matching_parts,
        "geometry_type": geometry_type,
        "nearest_vertex_index": int(nearest_vertex_idx),
        "nearest_vertex_distance": float(nearest_distance),
        "nearest_vertex_xyz": [float(value) for value in vertices[nearest_vertex_idx].tolist()],
        "world_point_xyz": [float(value) for value in world_point.tolist()],
        "depth_raw": int(depth_raw[depth_v, depth_u]),
        "depth_metric": metric_depth,
    }


def resolve_query(scene: str, frame_idx: int, query_point: list[int]) -> dict:
    if is_buildingnet_scene(scene):
        return resolve_buildingnet_query(scene, frame_idx, query_point)
    if is_scannetpp_iphone_scene(scene):
        return resolve_scannetpp_iphone_query(scene, frame_idx, query_point)

    mesh_path, annotation_path = get_scene_annotation_paths(scene)
    intrinsics = load_scene_intrinsics(scene)

    depth_raw_image, depth_image = load_scene_depth(scene, frame_idx, intrinsics)
    h, w = depth_raw_image.shape[:2]
    u = int(query_point[0])
    v = int(query_point[1])
    if not (0 <= u < w and 0 <= v < h):
        raise ValueError(f"Pixel ({u}, {v}) out of bounds for image size ({w}, {h})")

    depth_value = depth_raw_image[v, u]
    metric_depth = float(depth_image[v, u])
    if not np.isfinite(metric_depth) or metric_depth <= 0:
        raise ValueError(f"Pixel ({u}, {v}) has invalid depth value {metric_depth}")

    c2w = load_replica_pose_matrix(get_scene_extrinsic_path(scene, frame_idx))
    world_point = depth_pixel_to_world(
        u,
        v,
        metric_depth,
        c2w,
        fx=intrinsics["fx"],
        fy=intrinsics["fy"],
        cx=intrinsics["cx"],
        cy=intrinsics["cy"],
    )

    vertices = load_mesh_vertices(mesh_path)
    nearest_vertex_idx, nearest_distance = find_nearest_vertex(world_point, vertices)
    nearest_vertex_xyz = vertices[nearest_vertex_idx]
    geometry_type, masks, hierarchy = load_scene_annotation(annotation_path)
    mask_to_paths = build_mask_to_paths(hierarchy)
    matching_parts = collect_matching_parts(nearest_vertex_idx, masks, mask_to_paths)

    node_ids = []
    for item in matching_parts:
        for node_id in item.get("node_ids", []):
            if node_id is not None and int(node_id) not in node_ids:
                node_ids.append(int(node_id))

    return {
        "query_point": [u, v],
        "node_ids": node_ids,
        "matched_parts": matching_parts,
        "geometry_type": geometry_type,
        "nearest_vertex_index": int(nearest_vertex_idx),
        "nearest_vertex_distance": float(nearest_distance),
        "nearest_vertex_xyz": [float(vv) for vv in nearest_vertex_xyz.tolist()],
        "world_point_xyz": [float(vv) for vv in world_point.tolist()],
        "depth_raw": float(depth_value) if depth_raw_image.dtype.kind == "f" else int(depth_value),
        "depth_metric": metric_depth,
    }


@app.get("/")
def index():
    return render_template("home.html")


@app.get("/annotator")
def annotator():
    return render_template("index.html")


@app.get("/benchmark")
def benchmark():
    return render_template("benchmark.html")


@app.post("/api/upload")
def upload_file():
    if "file" not in request.files:
        return jsonify({"error": "missing file field"}), 400

    f = request.files["file"]
    if not f.filename:
        return jsonify({"error": "empty filename"}), 400

    if not is_allowed(f.filename):
        return jsonify({"error": "unsupported file type"}), 400

    safe_name = secure_filename(f.filename)
    ext = Path(safe_name).suffix.lower()
    out_name = f"{uuid4().hex}{ext}"
    out_path = UPLOAD_DIR / out_name
    f.save(out_path)

    return jsonify({
        "filename": safe_name,
        "url": f"/uploads/{out_name}",
        "ext": ext,
    })


@app.get("/uploads/<path:filename>")
def uploaded_file(filename: str):
    return send_from_directory(UPLOAD_DIR, filename)


@app.get("/api/benchmark/scenes")
def benchmark_scenes():
    return jsonify({"scenes": list_available_scenes()})


@app.get("/api/benchmark/scene/<scene>")
def benchmark_scene_detail(scene: str):
    if is_buildingnet_scene(scene):
        summary = get_buildingnet_scene_summary(scene)
        frames = list_scene_frames(scene)
        if not frames or not summary["has_annotation"]:
            return jsonify({"error": f"BuildingNet scene '{scene}' has no frames or annotation"}), 404
        session = load_benchmark_session(scene)
        return jsonify({"scene": summary, "frames": frames, "session": session})

    frames = list_scene_frames(scene)
    if not frames:
        return jsonify({"error": f"scene '{scene}' has no frames"}), 404

    try:
        get_scene_annotation_paths(scene)
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 404

    session = load_benchmark_session(scene)
    return jsonify({
        "scene": get_scene_summary(scene),
        "frames": frames,
        "session": session,
    })


@app.get("/api/benchmark/scene/<scene>/frame/<int:frame_idx>")
def benchmark_scene_frame(scene: str, frame_idx: int):
    frame_path = get_scene_color_path(scene, frame_idx)
    if not frame_path.is_file():
        return jsonify({"error": f"frame {frame_idx} not found for scene '{scene}'"}), 404

    image = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
    if image is None:
        return jsonify({"error": "failed to read frame image"}), 500
    height, width = image.shape[:2]
    return jsonify({
        "scene": scene,
        "frame_idx": frame_idx,
        "image_url": f"/api/benchmark/scene/{scene}/frame/{frame_idx}/image",
        "width": width,
        "height": height,
    })


@app.get("/api/benchmark/scene/<scene>/frame/<int:frame_idx>/image")
def benchmark_scene_frame_image(scene: str, frame_idx: int):
    frame_path = get_scene_color_path(scene, frame_idx)
    if not frame_path.is_file():
        return jsonify({"error": f"frame {frame_idx} not found for scene '{scene}'"}), 404
    return send_from_directory(frame_path.parent, frame_path.name)


@app.get("/api/benchmark/scene/<scene>/frame/<int:frame_idx>/thumbnail")
def benchmark_scene_frame_thumbnail(scene: str, frame_idx: int):
    frame_path = get_scene_color_path(scene, frame_idx)
    if not frame_path.is_file():
        return jsonify({"error": f"frame {frame_idx} not found for scene '{scene}'"}), 404

    image = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
    if image is None:
        return jsonify({"error": "failed to read frame image"}), 500

    height, width = image.shape[:2]
    if width > THUMB_MAX_WIDTH:
        scale = THUMB_MAX_WIDTH / float(width)
        thumb = cv2.resize(image, (THUMB_MAX_WIDTH, max(1, int(round(height * scale)))), interpolation=cv2.INTER_AREA)
    else:
        thumb = image

    success, encoded = cv2.imencode(".jpg", thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not success:
        return jsonify({"error": "failed to encode thumbnail"}), 500

    return send_file(
        BytesIO(encoded.tobytes()),
        mimetype="image/jpeg",
        download_name=f"frame-{frame_idx:06d}.thumb.jpg",
        max_age=3600,
    )


@app.post("/api/benchmark/scene/<scene>/resolve-query")
def benchmark_resolve_query(scene: str):
    payload = request.get_json(silent=True) or {}
    try:
        frame_idx = int(payload.get("anchor_frame"))
    except (TypeError, ValueError):
        return jsonify({"error": "anchor_frame must be an integer"}), 400
    query_point = payload.get("query_point")
    if not isinstance(query_point, list) or len(query_point) != 2:
        return jsonify({"error": "query_point must be [u, v]"}), 400

    try:
        result = resolve_query(scene, frame_idx, query_point)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(result)


@app.post("/api/benchmark/scene/<scene>/auto-select-frames")
def benchmark_auto_select_frames(scene: str):
    payload = request.get_json(silent=True) or {}
    anchor_frame = payload.get("anchor_frame")
    query_point = payload.get("query_point")
    view_count = payload.get("view_count")

    if anchor_frame is None:
        return jsonify({"error": "anchor_frame is required"}), 400
    if not isinstance(query_point, list) or len(query_point) != 2:
        return jsonify({"error": "query_point must be [u, v]"}), 400
    if view_count is None or not isinstance(view_count, int) or view_count < 1:
        return jsonify({"error": "view_count must be a positive integer"}), 400

    depth_tolerance = float(payload.get("depth_tolerance", 0.10))

    try:
        result = auto_select_frames(
            scene,
            int(anchor_frame),
            query_point,
            view_count,
            depth_tolerance,
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(result)


@app.post("/api/benchmark/scene/<scene>/session")
def benchmark_save_session(scene: str):
    payload = request.get_json(silent=True) or {}
    session = normalize_benchmark_session(scene, payload)
    save_benchmark_session(scene, session)
    return jsonify({"ok": True, "session": session})


@app.get("/api/benchmark/scene/<scene>/benchmarks")
def benchmark_list(scene: str):
    benchmarks = list_scene_benchmarks(scene)
    return jsonify({"ok": True, "benchmarks": benchmarks})


@app.get("/api/benchmark/scene/<scene>/benchmarks/<path:filename>")
def benchmark_read(scene: str, filename: str):
    try:
        benchmark = load_scene_benchmark(scene, filename)
    except (FileNotFoundError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 404 if isinstance(exc, FileNotFoundError) else 400
    return jsonify({"ok": True, **benchmark})


@app.post("/api/benchmark/scene/<scene>/export")
def benchmark_export(scene: str):
    payload = request.get_json(silent=True) or {}
    name = (payload.get("name") or "").strip()
    session = load_benchmark_session(scene)
    output = {
        "querys": [
            {
                "images_path": export_images_path_for_scene(scene, item),
                "depth_path": export_depth_path(scene, item),
                "extrinsic_path": export_extrinsic_path(scene, item),
                "query_point": item.get("query_point"),
                "node_ids": export_node_ids(item),
            }
            for item in session.get("archived_queries", [])
            if item.get("query_point") and item.get("frames")
        ]
    }
    try:
        output_path = get_scene_benchmark_export_path(scene, name)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    return jsonify({
        "ok": True,
        "path": str(output_path),
        "query_count": len(output["querys"]),
        "filename": output_path.name,
        "benchmark": output,
    })


def load_ply_xyz_ascii(ply_path: Path) -> np.ndarray:
    """Load XYZ coordinates from an ASCII PLY point cloud file.

    BuildingNet point clouds are format ascii 1.0, fixed at 100K points.
    """
    with open(ply_path, "r") as f:
        header_end = 0
        vertex_count = 0
        for line in f:
            header_end += 1
            line_stripped = line.strip()
            if line_stripped.startswith("element vertex"):
                vertex_count = int(line_stripped.split()[-1])
            elif line_stripped == "end_header":
                break

    points = np.loadtxt(
        ply_path, skiprows=header_end, max_rows=vertex_count,
        usecols=(0, 1, 2), dtype=np.float32,
    )
    if points.ndim == 1:
        points = points.reshape(1, -1)
    return points



def main():
    import argparse

    parser = argparse.ArgumentParser(description="PartArbor: Hierarchical 3D Annotation and Benchmark Construction")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: localhost)")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--debug", action="store_true", help="Enable Flask's development debugger")
    args = parser.parse_args()
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
