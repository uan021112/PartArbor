#!/usr/bin/env python3
"""Convert Replica semantic mesh annotations to a vertex-mask JSON.

Key guarantee:
- Vertex indices in output masks follow the original PLY vertex order.
- No face reordering and no triangulation are performed by default.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple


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


OBJ_ID_CANDIDATES = [
    "object_id",
    "objectid",
    "obj_id",
    "instance_id",
    "instanceid",
    "semantic_id",
    "label",
]

FACE_LIST_CANDIDATES = ["vertex_indices", "vertex_index"]


@dataclass
class PlyProperty:
    kind: str  # "scalar" | "list"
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
        raise ValueError("Not a PLY file (missing 'ply' magic)")

    fmt = None
    elements: List[PlyElement] = []
    current: Optional[PlyElement] = None
    header_end = 0

    while True:
        line = f.readline()
        if not line:
            raise ValueError("Invalid PLY: missing end_header")
        header_end += len(line)
        s = line.decode("utf-8", errors="replace").strip()
        if not s or s.startswith("comment"):
            continue
        if s == "end_header":
            break

        parts = s.split()
        key = parts[0]
        if key == "format":
            if len(parts) < 2:
                raise ValueError("Invalid PLY header: malformed format line")
            fmt = parts[1]
        elif key == "element":
            if len(parts) != 3:
                raise ValueError(f"Invalid PLY header element line: {s}")
            current = PlyElement(name=parts[1], count=int(parts[2]), properties=[])
            elements.append(current)
        elif key == "property":
            if current is None:
                raise ValueError("Invalid PLY header: property before element")
            if parts[1] == "list":
                if len(parts) != 5:
                    raise ValueError(f"Invalid list property line: {s}")
                current.properties.append(
                    PlyProperty(
                        kind="list",
                        name=parts[4],
                        count_dtype=parts[2],
                        item_dtype=parts[3],
                    )
                )
            else:
                if len(parts) != 3:
                    raise ValueError(f"Invalid scalar property line: {s}")
                current.properties.append(PlyProperty(kind="scalar", dtype=parts[1], name=parts[2]))

    if fmt not in {"ascii", "binary_little_endian"}:
        raise ValueError(f"Unsupported PLY format: {fmt} (only ascii/binary_little_endian)")
    return fmt, elements, header_end + len(first)


def _find_obj_id_property(props: Iterable[PlyProperty]) -> Optional[str]:
    names = [p.name for p in props]
    low = {n.lower(): n for n in names}
    for c in OBJ_ID_CANDIDATES:
        if c in low:
            return low[c]
    return None


def _find_face_list_property(props: Iterable[PlyProperty]) -> Optional[str]:
    names = [p.name for p in props]
    low = {n.lower(): n for n in names}
    for c in FACE_LIST_CANDIDATES:
        if c in low:
            return low[c]
    for p in props:
        if p.kind == "list":
            return p.name
    return None


def _parse_ascii_record(line: str, props: List[PlyProperty]) -> Dict[str, Any]:
    toks = line.strip().split()
    out: Dict[str, Any] = {}
    t = 0
    for p in props:
        if p.kind == "scalar":
            if t >= len(toks):
                raise ValueError("Malformed ASCII PLY row")
            v = toks[t]
            t += 1
            if p.dtype in {"char", "int8", "short", "int16", "int", "int32"}:
                out[p.name] = int(v)
            elif p.dtype in {"uchar", "uint8", "ushort", "uint16", "uint", "uint32"}:
                out[p.name] = int(v)
            elif p.dtype in {"float", "float32", "double", "float64"}:
                out[p.name] = float(v)
            else:
                raise ValueError(f"Unsupported scalar dtype: {p.dtype}")
        else:
            if t >= len(toks):
                raise ValueError("Malformed ASCII PLY list row")
            n = int(toks[t])
            t += 1
            if t + n > len(toks):
                raise ValueError("Malformed ASCII PLY list row length")
            vals = [int(x) for x in toks[t : t + n]]
            t += n
            out[p.name] = vals
    return out


def _parse_binary_record(buf: bytes, offset: int, props: List[PlyProperty]) -> Tuple[Dict[str, Any], int]:
    out: Dict[str, Any] = {}
    for p in props:
        if p.kind == "scalar":
            v, offset = _unpack_scalar(buf, offset, p.dtype or "")
            out[p.name] = v
        else:
            n, offset = _unpack_scalar(buf, offset, p.count_dtype or "")
            vals = []
            for _ in range(int(n)):
                v, offset = _unpack_scalar(buf, offset, p.item_dtype or "")
                vals.append(int(v))
            out[p.name] = vals
    return out, offset


def read_replica_semantic_ply(
    path: str,
    non_triangle_policy: str = "keep",
) -> Tuple[List[int], List[Tuple[int, ...]], List[Optional[int]], int]:
    """Read vertices/faces/object ids from PLY in original face order.

    Returns:
      vertex_obj_ids: len == vertex_count (if vertex has object id, else all -1)
      faces: each item is vertex index tuple in original face order
      face_obj_ids: len == len(faces), object id from face property if available
      dropped_faces: number of non-triangle faces dropped (only if policy=skip)
    """
    with open(path, "rb") as f:
        fmt, elements, _ = _parse_header(f)
        payload = f.read()

    vertex_obj_ids: List[int] = []
    faces: List[Tuple[int, ...]] = []
    face_obj_ids: List[Optional[int]] = []
    dropped_faces = 0

    vertex_elem = next((e for e in elements if e.name == "vertex"), None)
    face_elem = next((e for e in elements if e.name == "face"), None)
    if vertex_elem is None or face_elem is None:
        raise ValueError("PLY must contain both 'vertex' and 'face' elements")

    obj_prop = _find_obj_id_property(vertex_elem.properties)
    face_list_prop = _find_face_list_property(face_elem.properties)
    if face_list_prop is None:
        names = ", ".join(p.name for p in face_elem.properties)
        raise ValueError(f"Cannot find face vertex list property. Available: {names}")
    face_obj_prop = _find_obj_id_property(face_elem.properties)

    if fmt == "ascii":
        lines = payload.decode("utf-8", errors="replace").splitlines()
        i = 0
        for elem in elements:
            for _ in range(elem.count):
                if i >= len(lines):
                    raise ValueError("Unexpected EOF while parsing ASCII PLY data")
                row = _parse_ascii_record(lines[i], elem.properties)
                i += 1
                if elem.name == "vertex":
                    vertex_obj_ids.append(int(row[obj_prop])) if obj_prop in row else vertex_obj_ids.append(-1)
                elif elem.name == "face":
                    verts = row[face_list_prop]
                    if len(verts) == 3 or non_triangle_policy == "keep":
                        faces.append(tuple(int(v) for v in verts))
                        face_obj_ids.append(int(row[face_obj_prop])) if face_obj_prop and face_obj_prop in row else face_obj_ids.append(None)
                    else:
                        if non_triangle_policy == "error":
                            raise ValueError(
                                f"Face with {len(verts)} vertices detected. "
                                "Refusing to triangulate to keep original face-index mapping stable."
                            )
                        dropped_faces += 1
    else:
        offset = 0
        for elem in elements:
            for _ in range(elem.count):
                row, offset = _parse_binary_record(payload, offset, elem.properties)
                if elem.name == "vertex":
                    vertex_obj_ids.append(int(row[obj_prop])) if obj_prop and obj_prop in row else vertex_obj_ids.append(-1)
                elif elem.name == "face":
                    verts = row[face_list_prop]
                    if len(verts) == 3 or non_triangle_policy == "keep":
                        faces.append(tuple(int(v) for v in verts))
                        face_obj_ids.append(int(row[face_obj_prop])) if face_obj_prop and face_obj_prop in row else face_obj_ids.append(None)
                    else:
                        if non_triangle_policy == "error":
                            raise ValueError(
                                f"Face with {len(verts)} vertices detected. "
                                "Refusing to triangulate to keep original face-index mapping stable."
                            )
                        dropped_faces += 1

    if len(vertex_obj_ids) != vertex_elem.count:
        raise ValueError("Vertex count mismatch while parsing PLY")

    return vertex_obj_ids, faces, face_obj_ids, dropped_faces


def parse_semantic_id_to_class(info_json: Dict[str, Any]) -> Dict[int, str]:
    classes = info_json.get("classes", [])
    class_map: Dict[int, str] = {}
    if isinstance(classes, list):
        for c in classes:
            if not isinstance(c, dict):
                continue
            cid = c.get("id", c.get("class_id"))
            cname = c.get("name", c.get("class_name"))
            if isinstance(cid, int) and isinstance(cname, str):
                class_map[cid] = cname

    out: Dict[int, str] = {}
    objects = info_json.get("objects", [])
    if isinstance(objects, list):
        for o in objects:
            if not isinstance(o, dict):
                continue
            oid = o.get("id", o.get("object_id"))
            if not isinstance(oid, int):
                continue
            cname = o.get("class_name", o.get("name"))
            if not isinstance(cname, str):
                cid = o.get("class_id")
                if isinstance(cid, int) and cid in class_map:
                    cname = class_map[cid]
            if not isinstance(cname, str):
                cname = f"object_{oid}"
            out[oid] = cname
    return out


def build_partnext_payload(
    vertex_obj_ids: List[int],
    faces: List[Tuple[int, ...]],
    face_obj_ids: List[Optional[int]],
    id_to_class: Dict[int, str],
    model_id: str,
    type_id: str,
    mixed_face_policy: str,
) -> Tuple[Dict[str, Any], Dict[str, int]]:
    face_by_obj: Dict[int, List[int]] = {}
    mixed_face_count = 0
    invalid_obj_face_count = 0

    use_face_obj_id = any(x is not None for x in face_obj_ids)

    if use_face_obj_id:
        for fi, oid in enumerate(face_obj_ids):
            if oid is None or int(oid) < 0:
                invalid_obj_face_count += 1
                continue
            face_by_obj.setdefault(int(oid), []).append(fi)
    else:
        # Fallback: infer object id from vertex labels. This is not expected for Replica mesh_semantic.ply.
        for fi, verts in enumerate(faces):
            ids = [vertex_obj_ids[v] for v in verts]
            uniq = set(ids)
            if len(uniq) == 1:
                oid = next(iter(uniq))
                if oid >= 0:
                    face_by_obj.setdefault(oid, []).append(fi)
                else:
                    invalid_obj_face_count += 1
                continue

            nonneg = [x for x in ids if x >= 0]
            if len(nonneg) == 0:
                invalid_obj_face_count += 1
                continue
            if mixed_face_policy == "skip":
                mixed_face_count += 1
                continue
            if mixed_face_policy == "error":
                raise ValueError(
                    f"Found mixed-object face at index {fi} with vertex object ids={ids}. "
                    "Use --mixed-face-policy skip to ignore such faces."
                )
            freq: Dict[int, int] = {}
            for x in nonneg:
                freq[x] = freq.get(x, 0) + 1
            major = max(freq.items(), key=lambda kv: kv[1])[0]
            face_by_obj.setdefault(major, []).append(fi)
            mixed_face_count += 1

    object_ids = sorted(face_by_obj.keys())
    vertex_masks: Dict[str, List[int]] = {}
    children: List[Dict[str, Any]] = []
    node_id = 1

    for mask_id, oid in enumerate(object_ids):
        cls = id_to_class.get(oid, f"object_{oid}")
        children.append(
            {
                "name": f"{cls}#{oid}",
                "nodeId": node_id,
                "refNodeId": oid,
                "maskId": mask_id,
            }
        )
        vset = set()
        for fi in face_by_obj[oid]:
            verts = faces[fi]
            for v in verts:
                vset.add(int(v))
        vertex_masks[str(mask_id)] = sorted(vset)
        node_id += 1

    hierarchy = [
        {
            "name": "Object",
            "nodeId": 0,
            "refNodeId": 0,
            "children": children,
        }
    ]

    payload = {
        "model_id": model_id,
        "type_id": type_id,
        "geometry_type": "mesh",
        "vertex_count": len(vertex_obj_ids),
        "vertex_masks": repr(vertex_masks),
        "hierarchyList": repr(hierarchy),
    }
    stats = {
        "vertex_count": len(vertex_obj_ids),
        "face_count": len(faces),
        "num_parts": len(object_ids),
        "mixed_face_count": mixed_face_count,
        "invalid_obj_face_count": invalid_obj_face_count,
    }
    return payload, stats


def _default_paths(scene_dir: str) -> Tuple[str, str]:
    mesh = os.path.join(scene_dir, "habitat", "mesh_semantic.ply")
    info = os.path.join(scene_dir, "habitat", "info_semantic.json")
    return mesh, info


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert Replica habitat semantic mesh to vertex-mask PartNeXt-like JSON."
    )
    parser.add_argument("--scene-dir", required=True, help="Replica scene directory")
    parser.add_argument(
        "--mesh-ply",
        default=None,
        help="Path to mesh_semantic.ply (default: <scene-dir>/habitat/mesh_semantic.ply)",
    )
    parser.add_argument(
        "--info-json",
        default=None,
        help="Path to info_semantic.json (default: <scene-dir>/habitat/info_semantic.json)",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Output JSON path (default: <scene-dir>/<model_id>.partnext.json)",
    )
    parser.add_argument(
        "--model-id",
        default=None,
        help="PartNeXt model_id (default: basename(scene-dir))",
    )
    parser.add_argument("--type-id", default="replica", help="PartNeXt type_id")
    parser.add_argument(
        "--mixed-face-policy",
        choices=["skip", "majority", "error"],
        default="skip",
        help="How to handle faces whose 3 vertices have different object ids",
    )
    parser.add_argument(
        "--non-triangle-policy",
        choices=["keep", "error", "skip"],
        default="keep",
        help=(
            "How to handle non-triangle faces. "
            "'keep' preserves raw face indexing exactly (recommended for Replica)."
        ),
    )
    args = parser.parse_args()

    scene_dir = os.path.abspath(args.scene_dir)
    default_mesh, default_info = _default_paths(scene_dir)
    mesh_ply = os.path.abspath(args.mesh_ply or default_mesh)
    info_json = os.path.abspath(args.info_json or default_info)

    model_id = args.model_id or os.path.basename(scene_dir.rstrip("/"))
    out_path = os.path.abspath(args.out or os.path.join(scene_dir, f"{model_id}.partnext.json"))

    if not os.path.isfile(mesh_ply):
        raise FileNotFoundError(f"PLY not found: {mesh_ply}")
    if not os.path.isfile(info_json):
        raise FileNotFoundError(f"semantic json not found: {info_json}")

    with open(info_json, "r", encoding="utf-8") as f:
        semantic_info = json.load(f)
    id_to_class = parse_semantic_id_to_class(semantic_info)

    vertex_obj_ids, faces, face_obj_ids, dropped_faces = read_replica_semantic_ply(
        mesh_ply, non_triangle_policy=args.non_triangle_policy
    )
    payload, stats = build_partnext_payload(
        vertex_obj_ids=vertex_obj_ids,
        faces=faces,
        face_obj_ids=face_obj_ids,
        id_to_class=id_to_class,
        model_id=model_id,
        type_id=args.type_id,
        mixed_face_policy=args.mixed_face_policy,
    )

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"[OK] wrote: {out_path}")
    print(
        "[Stats] "
        f"vertices={stats['vertex_count']} "
        f"faces={stats['face_count']} "
        f"parts={stats['num_parts']} "
        f"mixed_faces={stats['mixed_face_count']} "
        f"invalid_obj_faces={stats['invalid_obj_face_count']} "
        f"dropped_non_triangle_faces={dropped_faces}"
    )
    print(
        "[Mapping] Vertex indices in vertex_masks follow original PLY vertex order."
    )


if __name__ == "__main__":
    main()
