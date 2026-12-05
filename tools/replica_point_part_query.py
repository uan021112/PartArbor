#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from part_extractor.part_extractor import PartExtractor


PLY_SCALAR_FMT = {
    "char": "b",
    "int8": "b",
    "uchar": "B",
    "uint8": "B",
    "short": "h",
    "int16": "h",
    "ushort": "H",
    "uint16": "H",
    "int": "i",
    "int32": "i",
    "uint": "I",
    "uint32": "I",
    "float": "f",
    "float32": "f",
    "double": "d",
    "float64": "d",
}


@dataclass
class PlyProperty:
    kind: str
    name: str
    dtype: Optional[str] = None
    count_dtype: Optional[str] = None
    item_dtype: Optional[str] = None


@dataclass
class PlyElement:
    name: str
    count: int
    properties: List[PlyProperty]


def _pack_fmt(dtype: str, endian: str = "<") -> str:
    if dtype not in PLY_SCALAR_FMT:
        raise ValueError(f"Unsupported PLY dtype: {dtype}")
    return endian + PLY_SCALAR_FMT[dtype]


def _unpack_scalar(buf: bytes, offset: int, dtype: str, endian: str = "<") -> Tuple[Any, int]:
    fmt = _pack_fmt(dtype, endian)
    size = struct.calcsize(fmt)
    if offset + size > len(buf):
        raise ValueError("Unexpected EOF while parsing binary PLY")
    return struct.unpack_from(fmt, buf, offset)[0], offset + size


def _parse_header(f) -> Tuple[str, List[PlyElement], int]:
    first = f.readline()
    if first.strip() != b"ply":
        raise ValueError("Not a PLY file")

    fmt = None
    elements: List[PlyElement] = []
    current: Optional[PlyElement] = None
    header_len = len(first)

    while True:
        line = f.readline()
        if not line:
            raise ValueError("Invalid PLY: missing end_header")
        header_len += len(line)
        s = line.decode("utf-8", errors="replace").strip()
        if not s or s.startswith("comment"):
            continue
        if s == "end_header":
            break

        parts = s.split()
        key = parts[0]
        if key == "format":
            fmt = parts[1]
        elif key == "element":
            current = PlyElement(name=parts[1], count=int(parts[2]), properties=[])
            elements.append(current)
        elif key == "property":
            if current is None:
                raise ValueError("Invalid PLY header: property before element")
            if parts[1] == "list":
                current.properties.append(
                    PlyProperty(
                        kind="list",
                        name=parts[4],
                        count_dtype=parts[2],
                        item_dtype=parts[3],
                    )
                )
            else:
                current.properties.append(PlyProperty(kind="scalar", dtype=parts[1], name=parts[2]))

    if fmt != "binary_little_endian":
        raise ValueError(f"Unsupported PLY format: {fmt}, only binary_little_endian is supported")
    return fmt, elements, header_len


def _parse_binary_record(buf: bytes, offset: int, props: Sequence[PlyProperty]) -> Tuple[Dict[str, Any], int]:
    out: Dict[str, Any] = {}
    for prop in props:
        if prop.kind == "scalar":
            out[prop.name], offset = _unpack_scalar(buf, offset, prop.dtype or "")
            continue

        count, offset = _unpack_scalar(buf, offset, prop.count_dtype or "")
        values = []
        for _ in range(int(count)):
            value, offset = _unpack_scalar(buf, offset, prop.item_dtype or "")
            values.append(int(value))
        out[prop.name] = values
    return out, offset


def _coerce_literal(value: Any) -> Any:
    if isinstance(value, str):
        return ast.literal_eval(value)
    return value


def _sanitize_filename(value: str) -> str:
    kept = [ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in value]
    sanitized = "".join(kept).strip("_")
    return sanitized or "part"


def read_replica_depth(depth_path: Path, png_depth_scale: float, scene_scale: float) -> Tuple[np.ndarray, np.ndarray]:
    depth_raw = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    if depth_raw is None:
        raise FileNotFoundError(f"Failed to read depth image: {depth_path}")
    depth = depth_raw.astype(np.float32) / png_depth_scale
    depth *= scene_scale
    return depth_raw, depth


def load_replica_c2w(traj_path: Path, frame_idx: int) -> np.ndarray:
    with traj_path.open("r", encoding="utf-8") as f:
        lines = f.readlines()
    if frame_idx < 0 or frame_idx >= len(lines):
        raise IndexError(f"frame_idx {frame_idx} out of range for {traj_path}")
    return np.array(list(map(float, lines[frame_idx].split())), dtype=np.float32).reshape(4, 4)


def replica_depth_pixel_to_world(
    u: int,
    v: int,
    depth_raw: int,
    c2w: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    png_depth_scale: float,
    scene_scale: float,
) -> np.ndarray:
    depth = float(depth_raw) / png_depth_scale
    depth *= scene_scale

    x_cam = (u - cx) / fx * depth
    y_cam = (v - cy) / fy * depth
    z_cam = depth

    p_cam = np.array([x_cam, y_cam, z_cam, 1.0], dtype=np.float32)
    p_world = c2w @ p_cam
    return p_world[:3]


def load_mesh_vertices(mesh_path: Path) -> np.ndarray:
    with mesh_path.open("rb") as f:
        _, elements, _ = _parse_header(f)
        payload = f.read()

    vertex_elem = next((e for e in elements if e.name == "vertex"), None)
    if vertex_elem is None:
        raise ValueError("PLY must contain vertex element")

    coord_names = [name for name in ("x", "y", "z") if any(p.name == name for p in vertex_elem.properties)]
    if coord_names != ["x", "y", "z"]:
        raise ValueError("Vertex element must contain x/y/z properties")

    offset = 0
    vertices = np.empty((vertex_elem.count, 3), dtype=np.float32)

    for elem in elements:
        for row_idx in range(elem.count):
            row, offset = _parse_binary_record(payload, offset, elem.properties)
            if elem.name == "vertex":
                vertices[row_idx] = [float(row["x"]), float(row["y"]), float(row["z"])]
    return vertices


def load_annotation(annotation_path: Path) -> Tuple[Dict[str, List[int]], List[Dict[str, Any]]]:
    with annotation_path.open("r", encoding="utf-8") as f:
        annotation = json.load(f)

    vertex_masks = _coerce_literal(annotation["vertex_masks"])
    hierarchy = _coerce_literal(annotation["hierarchyList"])
    if not isinstance(vertex_masks, dict):
        raise ValueError("vertex_masks must be dict-like")
    if not isinstance(hierarchy, list):
        raise ValueError("hierarchyList must be list-like")
    return {str(k): [int(v) for v in values] for k, values in vertex_masks.items()}, hierarchy


def build_mask_to_paths(hierarchy: List[Dict[str, Any]]) -> Dict[str, List[List[Dict[str, Any]]]]:
    mask_to_paths: Dict[str, List[List[Dict[str, Any]]]] = {}

    def walk(node: Dict[str, Any], path: List[Dict[str, Any]]) -> None:
        current = path + [node]
        if "maskId" in node:
            mask_to_paths.setdefault(str(node["maskId"]), []).append(current)
        for child in node.get("children", []):
            walk(child, current)

    for root in hierarchy:
        walk(root, [])
    return mask_to_paths


def find_nearest_vertex(world_point: np.ndarray, vertices: np.ndarray) -> Tuple[int, float]:
    deltas = vertices - world_point[None, :]
    distances = np.linalg.norm(deltas, axis=1)
    nearest_idx = int(np.argmin(distances))
    return nearest_idx, float(distances[nearest_idx])


def collect_matching_parts(
    vertex_idx: int,
    vertex_masks: Dict[str, List[int]],
    mask_to_paths: Dict[str, List[List[Dict[str, Any]]]],
) -> List[Dict[str, Any]]:
    matches: List[Dict[str, Any]] = []
    for mask_id, vertex_ids in vertex_masks.items():
        if vertex_idx not in set(vertex_ids):
            continue
        for path in mask_to_paths.get(mask_id, []):
            matches.append(
                {
                    "mask_id": int(mask_id),
                    "leaf_name": path[-1].get("name"),
                    "path": [node.get("name") for node in path],
                    "node_ids": [node.get("nodeId") for node in path],
                }
            )
    matches.sort(key=lambda item: (item["mask_id"], item["path"]))
    return matches


def write_point_visualization_ply(output_path: Path, query_point: np.ndarray, nearest_vertex: np.ndarray) -> None:
    header = "\n".join(
        [
            "ply",
            "format ascii 1.0",
            "element vertex 2",
            "property float x",
            "property float y",
            "property float z",
            "property uchar red",
            "property uchar green",
            "property uchar blue",
            "end_header",
        ]
    )
    rows = [
        f"{query_point[0]} {query_point[1]} {query_point[2]} 255 0 0",
        f"{nearest_vertex[0]} {nearest_vertex[1]} {nearest_vertex[2]} 0 255 0",
    ]
    with output_path.open("w", encoding="utf-8") as f:
        f.write(header)
        f.write("\n")
        f.write("\n".join(rows))
        f.write("\n")


def write_query_overlay_image(
    rgb_path: Path,
    output_path: Path,
    u: int,
    v: int,
    scene_name: str,
    frame_idx: int,
) -> None:
    image = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Failed to read RGB image: {rgb_path}")

    point = (int(u), int(v))
    cv2.circle(image, point, 10, (0, 0, 255), 2, lineType=cv2.LINE_AA)
    cv2.drawMarker(
        image,
        point,
        (0, 255, 255),
        markerType=cv2.MARKER_CROSS,
        markerSize=20,
        thickness=2,
        line_type=cv2.LINE_AA,
    )

    label = f"{scene_name} frame={frame_idx} uv=({u},{v})"
    text_origin = (max(8, u + 14), max(24, v - 14))
    cv2.putText(image, label, text_origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, label, text_origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)

    if not cv2.imwrite(str(output_path), image):
        raise OSError(f"Failed to write overlay image: {output_path}")


def export_part_models(
    extractor: PartExtractor,
    matched_parts: List[Dict[str, Any]],
    output_dir: Path,
) -> List[Dict[str, Any]]:
    exported: List[Dict[str, Any]] = []
    exported_keys = set()

    for match in matched_parts:
        path = match["path"]
        for level_idx, part_name in enumerate(path[1:], start=1):
            key = tuple(path[: level_idx + 1])
            if key in exported_keys:
                continue
            exported_keys.add(key)

            rel_name = "__".join(_sanitize_filename(name) for name in path[1 : level_idx + 1])
            ply_path = output_dir / f"part_{rel_name}.ply"
            extractor.save_part(part_name, ply_path)
            exported.append(
                {
                    "part_name": part_name,
                    "path": path[: level_idx + 1],
                    "ply_path": str(ply_path),
                }
            )

    return exported


def resolve_paths(scene_name: str, dataset_root: Path, mesh_root: Path) -> Tuple[Path, Path, Path]:
    scene_dir = dataset_root / scene_name
    if not scene_dir.is_dir():
        raise FileNotFoundError(f"Replica scene directory not found: {scene_dir}")

    depth_path = scene_dir / "results"
    traj_path = scene_dir / "traj.txt"
    if not depth_path.is_dir():
        raise FileNotFoundError(f"Depth directory not found: {depth_path}")
    if not traj_path.is_file():
        raise FileNotFoundError(f"traj.txt not found: {traj_path}")

    mesh_scene_dir = mesh_root / scene_name
    if not mesh_scene_dir.is_dir():
        raise FileNotFoundError(f"Mesh/annotation directory not found: {mesh_scene_dir}")

    json_candidates = sorted(mesh_scene_dir.glob("*.partnext.json"))
    if not json_candidates:
        raise FileNotFoundError(f"No .partnext.json found under {mesh_scene_dir}")

    mesh_path = mesh_scene_dir / "mesh.ply"
    if not mesh_path.is_file():
        raise FileNotFoundError(f"mesh.ply not found: {mesh_path}")
    return depth_path, traj_path, json_candidates[0]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Query all owning PartNeXt parts for one Replica/NICE-SLAM pixel."
    )
    parser.add_argument("--scene", required=True, help="Replica scene name, e.g. room1")
    parser.add_argument("--frame-idx", type=int, required=True, help="Frame index")
    parser.add_argument("--u", type=int, required=True, help="Pixel column")
    parser.add_argument("--v", type=int, required=True, help="Pixel row")
    parser.add_argument(
        "--dataset-root",
        default="data/replica_nice_slam",
        help="Replica NICE-SLAM dataset root",
    )
    parser.add_argument(
        "--mesh-root",
        default="data/test_data",
        help="Root containing mesh.ply and *.partnext.json per scene",
    )
    parser.add_argument("--mesh-path", default=None, help="Optional explicit mesh.ply path")
    parser.add_argument("--annotation-path", default=None, help="Optional explicit *.partnext.json path")
    parser.add_argument("--traj-path", default=None, help="Optional explicit traj.txt path")
    parser.add_argument("--depth-path", default=None, help="Optional explicit depth PNG path")
    parser.add_argument("--rgb-path", default=None, help="Optional explicit RGB image path")
    parser.add_argument("--output-dir", default="outputs/point-query", help="Output directory")
    parser.add_argument("--fx", type=float, default=600.0)
    parser.add_argument("--fy", type=float, default=600.0)
    parser.add_argument("--cx", type=float, default=599.5)
    parser.add_argument("--cy", type=float, default=339.5)
    parser.add_argument("--png-depth-scale", type=float, default=6553.5)
    parser.add_argument("--scene-scale", type=float, default=1.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    dataset_root = Path(args.dataset_root).expanduser().resolve()
    mesh_root = Path(args.mesh_root).expanduser().resolve()

    if args.depth_path is not None:
        depth_png = Path(args.depth_path).expanduser().resolve()
    else:
        depth_png = (dataset_root / args.scene / "results" / f"depth{args.frame_idx:06d}.png").resolve()

    if args.rgb_path is not None:
        rgb_path = Path(args.rgb_path).expanduser().resolve()
    else:
        rgb_path = (dataset_root / args.scene / "results" / f"frame{args.frame_idx:06d}.jpg").resolve()

    if args.traj_path is not None:
        traj_path = Path(args.traj_path).expanduser().resolve()
    else:
        traj_path = (dataset_root / args.scene / "traj.txt").resolve()

    if args.mesh_path is not None:
        mesh_path = Path(args.mesh_path).expanduser().resolve()
    else:
        mesh_path = (mesh_root / args.scene / "mesh.ply").resolve()

    if args.annotation_path is not None:
        annotation_path = Path(args.annotation_path).expanduser().resolve()
    else:
        _, _, annotation_path = resolve_paths(args.scene, dataset_root, mesh_root)

    depth_raw_image, depth_image = read_replica_depth(
        depth_png,
        png_depth_scale=args.png_depth_scale,
        scene_scale=args.scene_scale,
    )
    h, w = depth_raw_image.shape[:2]
    if not (0 <= args.u < w and 0 <= args.v < h):
        raise ValueError(f"Pixel ({args.u}, {args.v}) out of bounds for image size ({w}, {h})")

    raw_depth = int(depth_raw_image[args.v, args.u])
    metric_depth = float(depth_image[args.v, args.u])
    if raw_depth <= 0:
        raise ValueError(f"Pixel ({args.u}, {args.v}) has invalid depth value {raw_depth}")

    c2w = load_replica_c2w(traj_path, args.frame_idx)
    world_point = replica_depth_pixel_to_world(
        args.u,
        args.v,
        raw_depth,
        c2w,
        fx=args.fx,
        fy=args.fy,
        cx=args.cx,
        cy=args.cy,
        png_depth_scale=args.png_depth_scale,
        scene_scale=args.scene_scale,
    )

    vertices = load_mesh_vertices(mesh_path)
    nearest_vertex_idx, nearest_distance = find_nearest_vertex(world_point, vertices)
    nearest_vertex_xyz = vertices[nearest_vertex_idx]

    vertex_masks, hierarchy = load_annotation(annotation_path)
    mask_to_paths = build_mask_to_paths(hierarchy)
    matching_parts = collect_matching_parts(nearest_vertex_idx, vertex_masks, mask_to_paths)

    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    extractor = PartExtractor(mesh_path, annotation_path)
    exported_parts = export_part_models(extractor, matching_parts, output_dir)

    point_vis_path = output_dir / f"{args.scene}_frame{args.frame_idx:06d}_u{args.u}_v{args.v}_query_points.ply"
    write_point_visualization_ply(point_vis_path, world_point, nearest_vertex_xyz)
    rgb_overlay_path = output_dir / f"{args.scene}_frame{args.frame_idx:06d}_u{args.u}_v{args.v}_overlay.jpg"
    write_query_overlay_image(rgb_path, rgb_overlay_path, args.u, args.v, args.scene, args.frame_idx)

    result = {
        "scene": args.scene,
        "frame_idx": args.frame_idx,
        "pixel_uv": [args.u, args.v],
        "depth_raw": raw_depth,
        "depth_metric": metric_depth,
        "world_point_xyz": [float(v) for v in world_point.tolist()],
        "mesh_path": str(mesh_path),
        "annotation_path": str(annotation_path),
        "nearest_vertex_index": nearest_vertex_idx,
        "nearest_vertex_xyz": [float(v) for v in nearest_vertex_xyz.tolist()],
        "nearest_vertex_distance": nearest_distance,
        "matched_parts": matching_parts,
        "match_count": len(matching_parts),
        "exported_part_models": exported_parts,
        "query_point_visualization_ply": str(point_vis_path),
        "query_point_rgb_overlay": str(rgb_overlay_path),
    }

    output_path = output_dir / f"{args.scene}_frame{args.frame_idx:06d}_u{args.u}_v{args.v}.json"
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"\nsaved_to: {output_path}")


if __name__ == "__main__":
    main()
