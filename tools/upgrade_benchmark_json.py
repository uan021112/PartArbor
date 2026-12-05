from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def frame_idx_to_image_path(frame_idx: int) -> str:
    return f"color/frame-{frame_idx:06d}.color.jpg"


def frame_idx_to_depth_path(frame_idx: int) -> str:
    return f"depth/frame-{frame_idx:06d}.depth.png"


def frame_idx_to_extrinsic_path(frame_idx: int) -> str:
    return f"extrinsic/frame-{frame_idx:06d}.txt"


def upgrade_query(query: dict[str, Any]) -> dict[str, Any]:
    if "images_path" in query:
        upgraded = dict(query)
        if "depth_path" not in upgraded and "frames" in query:
            frames = [int(frame_idx) for frame_idx in query.get("frames", [])]
            upgraded["depth_path"] = [frame_idx_to_depth_path(frame_idx) for frame_idx in frames]
        if "extrinsic_path" not in upgraded and "frames" in query:
            frames = [int(frame_idx) for frame_idx in query.get("frames", [])]
            upgraded["extrinsic_path"] = [frame_idx_to_extrinsic_path(frame_idx) for frame_idx in frames]
        upgraded.pop("frames", None)
        return upgraded

    frames = [int(frame_idx) for frame_idx in query.get("frames", [])]
    upgraded = dict(query)
    upgraded.pop("frames", None)
    upgraded["images_path"] = [frame_idx_to_image_path(frame_idx) for frame_idx in frames]
    upgraded["depth_path"] = [frame_idx_to_depth_path(frame_idx) for frame_idx in frames]
    upgraded["extrinsic_path"] = [frame_idx_to_extrinsic_path(frame_idx) for frame_idx in frames]
    return upgraded


def upgrade_payload(payload: dict[str, Any]) -> dict[str, Any]:
    querys = payload.get("querys", [])
    if not isinstance(querys, list):
        raise ValueError("'querys' must be a list")
    return {
        **payload,
        "querys": [upgrade_query(query) for query in querys],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Upgrade old benchmark.json files to the new relative-path schema.")
    parser.add_argument("input", help="Path to old benchmark JSON")
    parser.add_argument(
        "--output",
        help="Path to upgraded JSON. Defaults to overwriting the input when --in-place is set, otherwise <input>.upgraded.json.",
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="Overwrite the input file",
    )
    return parser.parse_args()


def resolve_output_path(input_path: Path, output_arg: str | None, in_place: bool) -> Path:
    if in_place:
        return input_path
    if output_arg:
        return Path(output_arg).expanduser().resolve()
    if input_path.name.endswith(".benchmark.json"):
        scene_name = input_path.name[: -len(".benchmark.json")]
        return input_path.with_name(f"{scene_name}.benchmark.upgraded.json")
    return input_path.with_suffix(".upgraded.json")


def main() -> None:
    args = parse_args()
    input_path = Path(args.input).expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    output_path = resolve_output_path(input_path, args.output, args.in_place)
    with input_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    upgraded = upgrade_payload(payload)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(upgraded, f, ensure_ascii=False, indent=2)
        f.write("\n")

    print(output_path)


if __name__ == "__main__":
    main()
