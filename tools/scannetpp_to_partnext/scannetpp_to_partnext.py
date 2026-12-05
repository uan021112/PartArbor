#!/usr/bin/env python3
"""Convert one standard ScanNet++ scans directory to PartNeXt mesh JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


MESH_FILENAME = "mesh_aligned_0.05.ply"
SEGMENTS_FILENAME = "segments.json"
ANNOTATIONS_FILENAME = "segments_anno.json"
MAX_PLY_HEADER_LINES = 10_000
MAX_PLY_HEADER_BYTES = 1_048_576


def _is_integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def read_vertex_count(ply_path: Path) -> int:
    """Read and validate only the PLY header needed for vertex-mask validation."""
    with ply_path.open("rb") as stream:
        first_line = stream.readline(MAX_PLY_HEADER_BYTES + 1)
        if len(first_line) > MAX_PLY_HEADER_BYTES:
            raise ValueError(f"{ply_path}: PLY header exceeds {MAX_PLY_HEADER_BYTES} bytes")
        if first_line.strip() != b"ply":
            raise ValueError(f"{ply_path}: missing PLY magic 'ply'")

        vertex_counts: list[int] = []
        header_bytes = len(first_line)
        header_lines = 1
        while header_lines < MAX_PLY_HEADER_LINES:
            raw_line = stream.readline(MAX_PLY_HEADER_BYTES + 1)
            if not raw_line:
                raise ValueError(f"{ply_path}: missing end_header")
            if len(raw_line) > MAX_PLY_HEADER_BYTES:
                raise ValueError(f"{ply_path}: PLY header line exceeds {MAX_PLY_HEADER_BYTES} bytes")

            header_lines += 1
            header_bytes += len(raw_line)
            if header_bytes > MAX_PLY_HEADER_BYTES:
                raise ValueError(f"{ply_path}: PLY header exceeds {MAX_PLY_HEADER_BYTES} bytes")

            line = raw_line.decode("ascii", errors="replace").strip()
            if line == "end_header":
                break

            fields = line.split()
            if len(fields) >= 2 and fields[:2] == ["element", "vertex"]:
                if len(fields) != 3 or not fields[2].isdigit():
                    raise ValueError(
                        f"{ply_path}: vertex declaration must be 'element vertex <non-negative integer>'"
                    )
                vertex_counts.append(int(fields[2]))
        else:
            raise ValueError(f"{ply_path}: PLY header exceeds {MAX_PLY_HEADER_LINES} lines")

    if len(vertex_counts) != 1:
        raise ValueError(
            f"{ply_path}: expected exactly one 'element vertex <N>' declaration, found {len(vertex_counts)}"
        )
    return vertex_counts[0]


def read_json_object(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as stream:
            value = json.load(stream)
    except json.JSONDecodeError as error:
        raise ValueError(f"{path}: invalid JSON: {error.msg}") from error

    if not isinstance(value, dict):
        raise ValueError(f"{path}: JSON root must be an object")
    return value


def validate_seg_indices(segments_path: Path, data: dict[str, Any], vertex_count: int) -> list[int]:
    seg_indices = data.get("segIndices")
    if not isinstance(seg_indices, list):
        raise ValueError(f"{segments_path}: segIndices must be an array")
    if len(seg_indices) != vertex_count:
        raise ValueError(
            f"{segments_path}: segIndices length {len(seg_indices)} does not match vertex count {vertex_count}"
        )

    for vertex_index, segment_id in enumerate(seg_indices):
        if not _is_integer(segment_id):
            raise ValueError(
                f"{segments_path}: segIndices[{vertex_index}] must be a non-boolean integer"
            )
    return seg_indices


def validate_groups(
    annotations_path: Path, data: dict[str, Any], available_segments: set[int]
) -> list[tuple[int, str, list[int]]]:
    groups = data.get("segGroups")
    if not isinstance(groups, list):
        raise ValueError(f"{annotations_path}: segGroups must be an array")

    group_ids: set[int] = set()
    validated: list[tuple[int, str, list[int]]] = []

    for group_index, group in enumerate(groups):
        if not isinstance(group, dict):
            raise ValueError(f"{annotations_path}: segGroups[{group_index}] must be an object")

        group_id = group.get("id")
        if not _is_integer(group_id):
            raise ValueError(f"{annotations_path}: segGroups[{group_index}].id must be a non-boolean integer")
        if group_id in group_ids:
            raise ValueError(f"{annotations_path}: duplicate group id {group_id}")
        group_ids.add(group_id)

        label = group.get("label")
        if not isinstance(label, str) or not label:
            raise ValueError(f"{annotations_path}: group {group_id} must have a nonempty string label")

        group_segments = group.get("segments")
        if not isinstance(group_segments, list) or not group_segments:
            raise ValueError(f"{annotations_path}: group {group_id} must have nonempty integer segments")

        local_segments: set[int] = set()
        for segment_id in group_segments:
            if not _is_integer(segment_id):
                raise ValueError(
                    f"{annotations_path}: group {group_id} segment {segment_id!r} must be a non-boolean integer"
                )
            if segment_id in local_segments:
                raise ValueError(f"{annotations_path}: group {group_id} repeats segment {segment_id}")
            if segment_id not in available_segments:
                raise ValueError(
                    f"{annotations_path}: group {group_id} references segment {segment_id} absent from segIndices"
                )
            local_segments.add(segment_id)

        validated.append((group_id, label, group_segments))

    return sorted(validated, key=lambda group: group[0])


def build_payload(
    vertex_count: int,
    seg_indices: list[int],
    groups: list[tuple[int, str, list[int]]],
    model_id: str,
    type_id: str,
    annotations_path: Path,
) -> dict[str, Any]:
    segment_to_masks: dict[int, list[int]] = {}
    declared_segments: set[int] = set()
    children: list[dict[str, Any]] = []
    vertex_masks: dict[str, list[int]] = {}

    for mask_id, (group_id, label, group_segments) in enumerate(groups):
        vertex_masks[str(mask_id)] = []
        children.append(
            {
                "name": f"{label}#{group_id}",
                "nodeId": mask_id + 1,
                "refNodeId": 0,
                "maskId": mask_id,
            }
        )
        for segment_id in group_segments:
            segment_to_masks.setdefault(segment_id, []).append(mask_id)
            declared_segments.add(segment_id)

    encountered_segments: set[int] = set()
    for vertex_index, segment_id in enumerate(seg_indices):
        mask_ids = segment_to_masks.get(segment_id)
        if mask_ids is not None:
            for mask_id in mask_ids:
                vertex_masks[str(mask_id)].append(vertex_index)
            encountered_segments.add(segment_id)

    dangling_segments = declared_segments - encountered_segments
    if dangling_segments:
        segment_id = min(dangling_segments)
        raise ValueError(f"{annotations_path}: declared segment {segment_id} was not encountered in segIndices")

    hierarchy = [
        {
            "name": "ScanNet++",
            "nodeId": 0,
            "refNodeId": 0,
            "children": children,
        }
    ]
    return {
        "model_id": model_id,
        "type_id": type_id,
        "geometry_type": "mesh",
        "vertex_count": vertex_count,
        "vertex_masks": repr(vertex_masks),
        "hierarchyList": repr(hierarchy),
    }


def convert_scene(scans_dir: Path, model_id: str, type_id: str) -> dict[str, Any]:
    required_paths = [
        scans_dir / MESH_FILENAME,
        scans_dir / SEGMENTS_FILENAME,
        scans_dir / ANNOTATIONS_FILENAME,
    ]
    for path in required_paths:
        if not path.is_file():
            raise FileNotFoundError(f"Required ScanNet++ input file not found: {path}")

    mesh_path, segments_path, annotations_path = required_paths
    vertex_count = read_vertex_count(mesh_path)
    seg_indices = validate_seg_indices(segments_path, read_json_object(segments_path), vertex_count)
    groups = validate_groups(annotations_path, read_json_object(annotations_path), set(seg_indices))
    return build_payload(vertex_count, seg_indices, groups, model_id, type_id, annotations_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert a ScanNet++ scans directory to PartNeXt JSON.")
    parser.add_argument("--scans-dir", required=True, type=Path, help="Standard ScanNet++ scans directory")
    parser.add_argument(
        "--out",
        type=Path,
        help="Output PartNeXt JSON path, or an existing directory for <model-id>.partnext.json",
    )
    parser.add_argument("--model-id", help="Output model ID (default: scans directory parent name)")
    parser.add_argument("--type-id", default="scannetpp", help="Output type ID (default: scannetpp)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scans_dir = args.scans_dir.expanduser()
    resolved_scans_dir = scans_dir.resolve()
    model_id = args.model_id or resolved_scans_dir.parent.name
    output_path = args.out.expanduser() if args.out else resolved_scans_dir.parent / f"{model_id}.partnext.json"
    if output_path.is_dir():
        output_path /= f"{model_id}.partnext.json"
    payload = convert_scene(scans_dir, model_id, args.type_id)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
