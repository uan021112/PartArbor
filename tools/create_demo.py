"""Generate an original synthetic scene for both workspaces (no external data)."""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import cv2
import numpy as np


def generate_demo(scene_dir: Path) -> Path:
    scene_dir = Path(scene_dir)
    if scene_dir.exists() and any(scene_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite an existing scene: {scene_dir}")
    for folder in ("color", "depth", "extrinsic", "intrinsic"):
        (scene_dir / folder).mkdir(parents=True, exist_ok=True)

    # Bounds are in metres, with +z pointing into the image and +y downwards.
    boxes = [
        ((-.70, -.50, 2.00), (.70, .50, 2.55), (87, 114, 143)),
        ((-.64, -.44, 1.94), (-.025, .44, 2.00), (79, 157, 178)),
        ((-.115, -.13, 1.87), (-.075, .13, 1.94), (235, 191, 113)),
        ((.025, -.44, 1.94), (.64, .44, 2.00), (109, 183, 164)),
        ((.075, -.13, 1.87), (.115, .13, 1.94), (235, 191, 113)),
    ]
    # Rotate the complete scene so the default annotator view sees the doors.
    world_transform = np.array([[-1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1, 4.5], [0, 0, 0, 1]], dtype=float)
    vertices, faces, masks = [], [], {}
    subdivisions = 10
    for mask_id, (low, high, color) in enumerate(boxes):
        begin = len(vertices)
        for axis in range(3):
            others = [a for a in range(3) if a != axis]
            for side in (0, 1):
                offset = len(vertices)
                for i in range(subdivisions + 1):
                    for j in range(subdivisions + 1):
                        point = list(low)
                        point[axis] = (low, high)[side][axis]
                        for a, t in zip(others, (i, j)):
                            point[a] = low[a] + (high[a] - low[a]) * t / subdivisions
                        vertices.append((*(world_transform @ np.array([*point, 1]))[:3], *color))
                for i in range(subdivisions):
                    for j in range(subdivisions):
                        a = offset + i * (subdivisions + 1) + j
                        b, c, d = a + 1, a + subdivisions + 1, a + subdivisions + 2
                        faces.extend(((a, b, c), (b, d, c)))
        masks[str(mask_id)] = list(range(begin, len(vertices)))

    mesh_path = scene_dir / f"{scene_dir.name}_mesh.ply"
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {len(vertices)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\n"
              f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n")
    with mesh_path.open("wb") as stream:
        stream.write(header.encode("ascii"))
        for vertex in vertices:
            stream.write(struct.pack("<fffBBB", *vertex))
        for face in faces:
            stream.write(struct.pack("<Biii", 3, *face))

    def leaf(name, node_id, mask_id):
        return {"name": name, "nodeId": node_id, "refNodeId": 0, "maskId": mask_id}

    hierarchy = [{"name": "Object", "nodeId": 0, "refNodeId": 0, "children": [
        {"name": "cabinet", "nodeId": 1, "refNodeId": 0, "children": [
            leaf("body", 2, 0),
            {"name": "left_door", "nodeId": 3, "refNodeId": 0, "children": [leaf("panel", 4, 1), leaf("handle", 5, 2)]},
            {"name": "right_door", "nodeId": 6, "refNodeId": 0, "children": [leaf("panel", 7, 3), leaf("handle", 8, 4)]},
        ]}
    ]}]
    payload = {
        "model_id": mesh_path.name, "type_id": "synthetic", "geometry_type": "mesh",
        "vertex_count": len(vertices), "vertex_masks": json.dumps(masks),
        "hierarchyList": json.dumps(hierarchy),
    }
    (scene_dir / f"{scene_dir.name}.partnext.json").write_text(json.dumps(payload, indent=2) + "\n")

    width, height = 320, 240
    intrinsic = np.eye(4)
    intrinsic[0, 0] = intrinsic[1, 1] = 240
    intrinsic[0, 2], intrinsic[1, 2] = (width - 1) / 2, (height - 1) / 2
    np.savetxt(scene_dir / "intrinsic/intrinsic_depth.txt", intrinsic, fmt="%.8f")
    vv, uu = np.mgrid[:height, :width]
    rays = np.stack(((uu - intrinsic[0, 2]) / intrinsic[0, 0],
                     (vv - intrinsic[1, 2]) / intrinsic[1, 1], np.ones_like(uu)), axis=-1)
    for frame in range(8):
        origin = np.array([(frame - 3.5) * .06, 0, 0])
        c2w = np.eye(4)
        c2w[:3, 3] = origin
        np.savetxt(scene_dir / f"extrinsic/frame-{frame:06d}.txt", world_transform @ c2w, fmt="%.8f")
        depth = np.full((height, width), np.inf)
        rgb = np.full((height, width, 3), (235, 240, 246), dtype=np.uint8)
        for low, high, color in boxes:
            with np.errstate(divide="ignore", invalid="ignore"):
                t0 = (np.asarray(low) - origin) / rays
                t1 = (np.asarray(high) - origin) / rays
            near = np.minimum(t0, t1).max(axis=-1)
            far = np.maximum(t0, t1).min(axis=-1)
            hit = (far >= near) & (near > 0) & (near < depth)
            depth[hit] = near[hit]
            rgb[hit] = color
        depth[~np.isfinite(depth)] = 0
        encoded_depth = np.rint(depth * 6553.5).astype(np.uint16)
        assert cv2.imwrite(str(scene_dir / f"color/frame-{frame:06d}.color.jpg"), rgb[..., ::-1])
        assert cv2.imwrite(str(scene_dir / f"depth/frame-{frame:06d}.depth.png"), encoded_depth)
    return scene_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "data/replica/demo-cabinet")
    args = parser.parse_args()
    scene = generate_demo(args.output.expanduser().resolve())
    print(f"Created {scene}: 8 RGB-D views, 5 leaf parts, 4 hierarchy levels.")
    print("Annotator: open demo-cabinet_mesh.ply, then import demo-cabinet.partnext.json.")
    print("Benchmark: load demo-cabinet and click a door panel (e.g. frame 0, pixel [135, 120]).")


if __name__ == "__main__":
    main()
