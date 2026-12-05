import ast
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
CONVERTER = REPOSITORY_ROOT / "tools" / "scannetpp_to_partnext" / "scannetpp_to_partnext.py"

_SPEC = importlib.util.spec_from_file_location("scannetpp_to_partnext", CONVERTER)
assert _SPEC is not None and _SPEC.loader is not None
_CONVERTER_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_CONVERTER_MODULE)
build_payload = _CONVERTER_MODULE.build_payload
convert_scene = _CONVERTER_MODULE.convert_scene
read_vertex_count = _CONVERTER_MODULE.read_vertex_count


def load_app_annotation_reader(monkeypatch):
    from app import load_scene_annotation
    return load_scene_annotation


def write_scene(tmp_path, seg_indices, groups, *, mesh_header=None, mesh_body=b"not parsed"):
    """Create a standard ScanNet++ scans directory without geometry payload parsing."""
    scans_dir = tmp_path / "scene-123" / "scans"
    scans_dir.mkdir(parents=True)
    header = mesh_header or (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(seg_indices)}\n"
        "property float x\n"
        "end_header\n"
    )
    (scans_dir / "mesh_aligned_0.05.ply").write_bytes(header.encode("ascii") + mesh_body)
    (scans_dir / "segments.json").write_text(json.dumps({"segIndices": seg_indices}), encoding="utf-8")
    (scans_dir / "segments_anno.json").write_text(
        json.dumps({"segGroups": groups}), encoding="utf-8"
    )
    return scans_dir


def parse_payload(payload):
    """Match the PartNeXt literal contract without importing app and its optional CV stack."""
    return ast.literal_eval(payload["vertex_masks"]), ast.literal_eval(payload["hierarchyList"])


def test_convert_scene_emits_exact_ordered_masks_and_omits_unassigned_vertices(tmp_path):
    scans_dir = write_scene(
        tmp_path,
        [10, 20, 10, 30, 99, 20],
        [
            {"id": 7, "label": "chair", "segments": [20]},
            {"id": 2, "label": "table", "segments": [10, 30]},
        ],
    )

    payload = convert_scene(scans_dir, "scene-123", "custom-scannetpp")
    masks, hierarchy = parse_payload(payload)

    assert payload == {
        "model_id": "scene-123",
        "type_id": "custom-scannetpp",
        "geometry_type": "mesh",
        "vertex_count": 6,
        "vertex_masks": payload["vertex_masks"],
        "hierarchyList": payload["hierarchyList"],
    }
    assert masks == {"0": [0, 2, 3], "1": [1, 5]}
    assert 4 not in {vertex for indices in masks.values() for vertex in indices}
    assert hierarchy == [
        {
            "name": "ScanNet++",
            "nodeId": 0,
            "refNodeId": 0,
            "children": [
                {"name": "table#2", "nodeId": 1, "refNodeId": 0, "maskId": 0},
                {"name": "chair#7", "nodeId": 2, "refNodeId": 0, "maskId": 1},
            ],
        }
    ]


def test_shuffled_groups_sort_by_numeric_id_and_duplicate_labels_remain_distinct(tmp_path):
    scans_dir = write_scene(
        tmp_path,
        [11, 3, 11, 9, 3],
        [
            {"id": 9, "label": "panel", "segments": [9]},
            {"id": 3, "label": "panel", "segments": [3]},
            {"id": 11, "label": "panel", "segments": [11]},
        ],
    )

    masks, hierarchy = parse_payload(convert_scene(scans_dir, "scene-123", "scannetpp"))

    assert masks == {"0": [1, 4], "1": [3], "2": [0, 2]}
    leaves = hierarchy[0]["children"]
    assert [leaf["name"] for leaf in leaves] == ["panel#3", "panel#9", "panel#11"]
    assert [leaf["nodeId"] for leaf in leaves] == [1, 2, 3]
    assert [leaf["maskId"] for leaf in leaves] == [0, 1, 2]
    assert {str(leaf["maskId"]) for leaf in leaves} == set(masks)


def test_cli_writes_parser_compatible_literal_fields(tmp_path):
    scans_dir = write_scene(
        tmp_path,
        [1, 2, 1],
        [{"id": 4, "label": "lamp", "segments": [1]}],
    )
    output_path = tmp_path / "converted.partnext.json"

    result = subprocess.run(
        [
            sys.executable,
            str(CONVERTER),
            "--scans-dir",
            str(scans_dir),
            "--out",
            str(output_path),
            "--model-id",
            "cli-model",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout == f"Wrote {output_path}\n"
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    masks, hierarchy = parse_payload(payload)
    assert payload["model_id"] == "cli-model"
    assert payload["type_id"] == "scannetpp"
    assert masks == {"0": [0, 2]}
    assert hierarchy[0]["children"][0]["maskId"] == 0


def test_cli_writes_model_named_json_when_out_is_an_existing_directory(tmp_path):
    scans_dir = write_scene(
        tmp_path,
        [1, 2, 1],
        [{"id": 4, "label": "lamp", "segments": [1]}],
    )
    output_dir = tmp_path / "exports"
    output_dir.mkdir()
    output_path = output_dir / "directory-model.partnext.json"

    result = subprocess.run(
        [
            sys.executable,
            str(CONVERTER),
            "--scans-dir",
            str(scans_dir),
            "--out",
            str(output_dir),
            "--model-id",
            "directory-model",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout == f"Wrote {output_path}\n"
    assert json.loads(output_path.read_text(encoding="utf-8"))["model_id"] == "directory-model"


def test_cli_relative_scans_dir_uses_resolved_scene_defaults(tmp_path):
    scans_dir = write_scene(
        tmp_path,
        [1, 2, 1],
        [{"id": 4, "label": "lamp", "segments": [1]}],
    )
    scene_dir = scans_dir.parent
    output_path = scene_dir / "scene-123.partnext.json"

    result = subprocess.run(
        [sys.executable, str(CONVERTER), "--scans-dir", "scans"],
        cwd=scene_dir,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout == f"Wrote {output_path}\n"
    assert json.loads(output_path.read_text(encoding="utf-8"))["model_id"] == "scene-123"


def test_app_load_scene_annotation_accepts_converter_output(tmp_path, monkeypatch):
    scans_dir = write_scene(
        tmp_path,
        [1, 2, 1],
        [{"id": 4, "label": "lamp", "segments": [1]}],
    )
    output_path = tmp_path / "scene-123.partnext.json"
    output_path.write_text(
        json.dumps(convert_scene(scans_dir, "scene-123", "scannetpp")),
        encoding="utf-8",
    )

    load_scene_annotation = load_app_annotation_reader(monkeypatch)

    assert load_scene_annotation(output_path) == (
        "mesh",
        {"0": [0, 2]},
        [
            {
                "name": "ScanNet++",
                "nodeId": 0,
                "refNodeId": 0,
                "children": [
                    {"name": "lamp#4", "nodeId": 1, "refNodeId": 0, "maskId": 0}
                ],
            }
        ],
    )


@pytest.mark.parametrize(
    ("seg_indices", "groups", "expected"),
    [
        (
            [1, True],
            [{"id": 1, "label": "part", "segments": [1]}],
            r"segments\.json: segIndices\[1\] must be a non-boolean integer",
        ),
        (
            [1, 2],
            [
                {"id": 1, "label": "one", "segments": [1]},
                {"id": 1, "label": "two", "segments": [2]},
            ],
            r"segments_anno\.json: duplicate group id 1",
        ),
        (
            [1, 2],
            [{"id": 1, "label": "one", "segments": [3]}],
            r"segments_anno\.json: group 1 references segment 3 absent from segIndices",
        ),
    ],
)
def test_convert_scene_reports_contextual_json_validation_errors(tmp_path, seg_indices, groups, expected):
    scans_dir = write_scene(tmp_path, seg_indices, groups)

    with pytest.raises(ValueError, match=expected):
        convert_scene(scans_dir, "scene-123", "scannetpp")


def test_convert_scene_reports_missing_file_and_ply_header_context(tmp_path):
    scans_dir = tmp_path / "scene-123" / "scans"
    scans_dir.mkdir(parents=True)

    with pytest.raises(FileNotFoundError, match=r"Required ScanNet\+\+ input file not found: .*mesh_aligned_0\.05\.ply"):
        convert_scene(scans_dir, "scene-123", "scannetpp")

    scans_dir = write_scene(
        tmp_path / "invalid-header",
        [1],
        [{"id": 1, "label": "part", "segments": [1]}],
        mesh_header="not-a-ply\nend_header\n",
    )
    with pytest.raises(ValueError, match=r"mesh_aligned_0\.05\.ply: missing PLY magic 'ply'"):
        convert_scene(scans_dir, "scene-123", "scannetpp")


def test_segment_overlap_is_preserved_in_each_group_mask(tmp_path):
    scans_dir = write_scene(
        tmp_path,
        [1, 2],
        [
            {"id": 1, "label": "one", "segments": [1]},
            {"id": 2, "label": "two", "segments": [1]},
        ],
    )

    masks, hierarchy = parse_payload(convert_scene(scans_dir, "scene-123", "scannetpp"))

    assert masks == {"0": [0], "1": [0]}
    assert [leaf["name"] for leaf in hierarchy[0]["children"]] == ["one#1", "two#2"]


def test_build_payload_reports_declared_but_unencountered_segment_with_context(tmp_path):
    annotations_path = tmp_path / "segments_anno.json"

    with pytest.raises(
        ValueError,
        match=r"segments_anno\.json: declared segment 99 was not encountered in segIndices",
    ):
        build_payload(
            vertex_count=2,
            seg_indices=[1, 2],
            groups=[(4, "part", [1, 99])],
            model_id="scene-123",
            type_id="scannetpp",
            annotations_path=annotations_path,
        )


def test_convert_scene_reads_only_ply_header_not_geometry_payload(tmp_path):
    scans_dir = write_scene(
        tmp_path,
        [1, 2],
        [{"id": 1, "label": "part", "segments": [1]}],
        mesh_body=b"this is deliberately not valid PLY geometry\x00\xff",
    )

    payload = convert_scene(scans_dir, "scene-123", "scannetpp")

    assert payload["vertex_count"] == 2
    assert ast.literal_eval(payload["vertex_masks"]) == {"0": [0]}


def test_ply_header_reader_rejects_missing_end_header_and_bounded_malformed_headers(tmp_path):
    missing_end_header = tmp_path / "missing-end-header.ply"
    missing_end_header.write_bytes(b"ply\nelement vertex 1\n")
    with pytest.raises(ValueError, match=r"missing-end-header\.ply: missing end_header"):
        read_vertex_count(missing_end_header)

    oversized_line = tmp_path / "oversized-line.ply"
    oversized_line.write_bytes(b"ply\n" + b"comment " + b"x" * 1_048_577)
    with pytest.raises(ValueError, match=r"oversized-line\.ply: PLY header line exceeds"):
        read_vertex_count(oversized_line)

    excessive_lines = tmp_path / "excessive-lines.ply"
    excessive_lines.write_bytes(b"ply\n" + b"comment\n" * _CONVERTER_MODULE.MAX_PLY_HEADER_LINES)
    with pytest.raises(ValueError, match=r"excessive-lines\.ply: PLY header exceeds .* lines"):
        read_vertex_count(excessive_lines)
