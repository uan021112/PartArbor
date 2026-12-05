from __future__ import annotations

import ast
import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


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


def _pack_scalar(value: Any, dtype: str, endian: str = "<") -> bytes:
    return struct.pack(_pack_fmt(dtype, endian), value)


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


def _encode_binary_record(row: Dict[str, Any], props: Sequence[PlyProperty]) -> bytes:
    chunks: List[bytes] = []
    for prop in props:
        if prop.kind == "scalar":
            chunks.append(_pack_scalar(row[prop.name], prop.dtype or ""))
            continue

        values = row[prop.name]
        chunks.append(_pack_scalar(len(values), prop.count_dtype or ""))
        for value in values:
            chunks.append(_pack_scalar(value, prop.item_dtype or ""))
    return b"".join(chunks)


def _coerce_literal(value: Any) -> Any:
    if isinstance(value, str):
        return ast.literal_eval(value)
    return value


class PartExtractor:
    def __init__(self, model_path: str | Path, json_path: str | Path) -> None:
        self.model_path = Path(model_path)
        self.json_path = Path(json_path)
        self._annotation = self._load_annotation()
        self._geometry_type = str(self._annotation.get("geometry_type", "mesh"))
        self._vertex_masks = self._parse_masks()
        self._hierarchy = self._parse_hierarchy()

    def extract_part(self, part_name: str) -> Dict[str, Any]:
        mask_ids = self._collect_mask_ids_for_node(
            lambda node: node.get("name") == part_name,
            f"Part not found: {part_name}",
        )
        vertex_indices = self._collect_vertices(mask_ids)
        return self._extract_submesh(vertex_indices)

    def extract_part_by_node_id(self, node_id: int) -> Dict[str, Any]:
        mask_ids = self._collect_mask_ids_for_node(
            lambda node: int(node.get("nodeId", -1)) == int(node_id),
            f"Part not found for nodeId: {node_id}",
        )
        vertex_indices = self._collect_vertices(mask_ids)
        return self._extract_submesh(vertex_indices)

    def save_part(self, part_name: str, output_path: str | Path) -> Path:
        submesh = self.extract_part(part_name)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self._write_binary_ply(output_path, submesh)
        return output_path

    def save_part_by_node_id(self, node_id: int, output_path: str | Path) -> Path:
        submesh = self.extract_part_by_node_id(node_id)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self._write_binary_ply(output_path, submesh)
        return output_path

    def _load_annotation(self) -> Dict[str, Any]:
        with self.json_path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def _parse_masks(self) -> Dict[str, List[int]]:
        if self._geometry_type == "pointcloud":
            raw_masks = self._annotation.get("point_masks")
        else:
            raw_masks = self._annotation.get("vertex_masks")

        if raw_masks is None:
            raise ValueError(f"Missing masks for geometry_type={self._geometry_type}")

        masks = _coerce_literal(raw_masks)
        if not isinstance(masks, dict):
            raise ValueError("Masks must be a dict-like value")
        return {str(k): [int(v) for v in values] for k, values in masks.items()}

    def _parse_hierarchy(self) -> List[Dict[str, Any]]:
        hierarchy = _coerce_literal(self._annotation["hierarchyList"])
        if not isinstance(hierarchy, list):
            raise ValueError("hierarchyList must be a list-like value")
        return hierarchy

    def _collect_mask_ids_for_node(self, matcher: Any, not_found_message: str) -> List[str]:
        collected: List[str] = []

        def gather(node: Dict[str, Any]) -> None:
            if "maskId" in node:
                collected.append(str(node["maskId"]))
            for child in node.get("children", []):
                gather(child)

        def walk(node: Dict[str, Any]) -> bool:
            if matcher(node):
                gather(node)
                return True
            for child in node.get("children", []):
                if walk(child):
                    return True
            return False

        for root in self._hierarchy:
            if walk(root):
                break

        if not collected:
            raise ValueError(not_found_message)
        return collected

    def _collect_vertices(self, mask_ids: Iterable[str]) -> List[int]:
        vertices = set()
        for mask_id in mask_ids:
            values = self._vertex_masks.get(mask_id)
            if values is None:
                raise ValueError(f"maskId {mask_id} not found in vertex_masks")
            vertices.update(int(v) for v in values)
        if not vertices:
            raise ValueError("Selected part does not contain any vertices")
        return sorted(vertices)

    def _extract_submesh(self, vertex_indices: Sequence[int]) -> Dict[str, Any]:
        with self.model_path.open("rb") as f:
            _, elements, _ = _parse_header(f)
            payload = f.read()

        vertex_elem = next((e for e in elements if e.name == "vertex"), None)
        face_elem = next((e for e in elements if e.name == "face"), None)
        if vertex_elem is None:
            raise ValueError("PLY must contain vertex element")

        selected = set(int(v) for v in vertex_indices)
        vertex_rows: List[Dict[str, Any]] = []
        face_rows: List[Dict[str, Any]] = []
        offset = 0

        for elem in elements:
            for _ in range(elem.count):
                row, offset = _parse_binary_record(payload, offset, elem.properties)
                if elem.name == "vertex":
                    vertex_rows.append(row)
                elif elem.name == "face":
                    face_rows.append(row)

        sub_vertices = [vertex_rows[idx] for idx in vertex_indices]

        if face_elem is None:
            return {
                "geometry_type": "pointcloud",
                "vertex_properties": vertex_elem.properties,
                "vertices": sub_vertices,
            }

        index_map = {old_idx: new_idx for new_idx, old_idx in enumerate(vertex_indices)}
        sub_faces: List[Dict[str, Any]] = []
        for row in face_rows:
            face_indices = row.get("vertex_indices")
            if not face_indices:
                continue
            if any(int(v) not in selected for v in face_indices):
                continue
            new_row = dict(row)
            new_row["vertex_indices"] = [index_map[int(v)] for v in face_indices]
            sub_faces.append(new_row)

        if not sub_faces:
            raise ValueError("Selected part does not contain any complete faces")

        return {
            "geometry_type": "mesh",
            "vertex_properties": vertex_elem.properties,
            "face_properties": face_elem.properties,
            "vertices": sub_vertices,
            "faces": sub_faces,
        }

    def _write_binary_ply(self, output_path: Path, submesh: Dict[str, Any]) -> None:
        geometry_type = submesh["geometry_type"]
        vertex_props: Sequence[PlyProperty] = submesh["vertex_properties"]
        vertices: Sequence[Dict[str, Any]] = submesh["vertices"]

        header_lines = [
            "ply",
            "format binary_little_endian 1.0",
            f"element vertex {len(vertices)}",
        ]
        for prop in vertex_props:
            header_lines.append(f"property {prop.dtype} {prop.name}")

        if geometry_type == "mesh":
            face_props: Sequence[PlyProperty] = submesh["face_properties"]
            faces: Sequence[Dict[str, Any]] = submesh["faces"]
            header_lines.append(f"element face {len(faces)}")
            for prop in face_props:
                if prop.kind == "list":
                    header_lines.append(
                        f"property list {prop.count_dtype} {prop.item_dtype} {prop.name}"
                    )
                else:
                    header_lines.append(f"property {prop.dtype} {prop.name}")
        header_lines.append("end_header")
        header = ("\n".join(header_lines) + "\n").encode("utf-8")

        with output_path.open("wb") as f:
            f.write(header)
            for row in vertices:
                f.write(_encode_binary_record(row, vertex_props))
            if geometry_type == "mesh":
                for row in faces:
                    f.write(_encode_binary_record(row, face_props))
