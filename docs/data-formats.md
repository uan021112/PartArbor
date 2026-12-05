# Data formats

## Hierarchical annotation

Annotations refer to **vertex indices in the original geometry**, not triangle indices. A mesh uses `vertex_masks`; a point cloud uses `point_masks`. Keep geometry and annotation together, without reordering vertices or resampling the geometry after annotation.

```json
{
  "model_id": "example_mesh.ply",
  "type_id": "example",
  "geometry_type": "mesh",
  "vertex_count": 4,
  "vertex_masks": {"0": [0, 1], "1": [2, 3]},
  "hierarchyList": [
    {
      "name": "Object", "nodeId": 0, "refNodeId": 0,
      "children": [
        {"name": "left", "nodeId": 1, "refNodeId": 0, "maskId": 0},
        {"name": "right", "nodeId": 2, "refNodeId": 0, "maskId": 1}
      ]
    }
  ]
}
```

The UI exports `hierarchyList` and the masks as **Python-literal strings within JSON** for compatibility with existing PartNeXt tooling. The readers also accept nested JSON arrays/objects as shown above. Python consumers should use `ast.literal_eval` for string-valued fields, never `eval`.

- Each leaf has a `maskId` with a corresponding mask key. Groups have `children` and no mask.
- Node IDs are assigned in traversal order when exporting. Editing/re-exporting a hierarchy may change IDs; regenerate dependent benchmarks after such edits.
- Each mask contains unique zero-based indices within the vertex/point count. Saving a new leaf does not automatically remove overlaps with other leaves. A subdivision partitions its source leaf into two disjoint children.
- Point cloud exports use `point_count`, `point_masks`, and `geometry_type: "pointcloud"`.
- The benchmark reader for Replica, TNT and ScanNet++ expects **binary little-endian PLY**. The prepared BuildingNet reader expects ASCII PLY with XYZ in the first three vertex columns.

## Prepared scene layouts

The benchmark workspace lists scenes with the required directories and annotation assets. Every selected frame must have its corresponding depth and camera information. The annotation and geometry are selected by the patterns below; keep **one matching geometry and one annotation** per scene.

### Replica-style scenes (also used by the synthetic demo)

```text
<replica_root>/<scene>/
  <scene>_mesh.ply
  <scene>.partnext.json
  color/frame-000000.color.jpg
  depth/frame-000000.depth.png
  extrinsic/frame-000000.txt
  intrinsic/intrinsic_depth.txt
```

Frame numbers have six digits. Depth PNG is single-channel, interpreted as `depth_metres = stored_value / 6553.5`. Extrinsics are 4×4 **camera-to-world** matrices. Intrinsics are 4×4 matrices containing `fx, fy, cx, cy` at `[0,0], [1,1], [0,2], [1,2]`.

Images and depth must be aligned and have the same dimensions. Camera axes use x right, y down, z forward. Geometry and camera translations must share the same coordinate system and scale. The original NICE-SLAM `results/` and `traj.txt` layout must be rearranged into this prepared layout before using the web benchmark workspace.

### Tanks and Temples

```text
<tnt_root>/<scene>/
  <scene>.ply
  processed/
    <scene>.partnext.json
    color/frame-000000.color.jpg
    depth/frame-000000.color.npy
    pose/frame-000000.pose.txt
    intrinsic/intrinsic_depth.txt
```

Depth arrays are in **metres**. Poses and intrinsics use the conventions above. If `depth_aligned/` or `pose_aligned/` exists, it is used instead of `depth/` or `pose/`, respectively, including in exported paths. These directories must contain a complete set of selected frames. Raw photographs or a reconstruction alone do not supply all benchmark inputs.

### ScanNet++ iPhone

```text
<scannetpp_root>/<scene>/
  <scene>.partnext.json
  scans/mesh_aligned_0.05.ply
  iphone/
    rgb/frame_000000.jpg
    depth/frame_000000.png
    pose_intrinsic_imu.json
```

Depth is a single-channel uint16 PNG in **millimetres**. Metadata entries are keyed by `frame_000000` and must contain a 3×3 `intrinsic` and a 4×4 `aligned_pose` (camera-to-world in the aligned mesh coordinate system). RGB query coordinates are mapped to the depth resolution, and intrinsics are scaled accordingly. The exported `extrinsic_path` references the shared metadata JSON; use the image basename to select the frame entry.

Annotation conversion from the standard ScanNet++ semantic scans:

```bash
python tools/scannetpp_to_partnext/scannetpp_to_partnext.py \
  --scans-dir /path/to/scannetpp/scene/scans \
  --out /path/to/scannetpp/scene/scene.partnext.json
```

This converts semantic annotations into an initial hierarchy. Use the annotator to refine it into the desired part hierarchy. It does not extract RGB/depth from compressed iPhone recordings.

### Prepared BuildingNet renders

```text
<buildingnet_benchmark_root>/<model>/
  <model>.ply
  <model>.partnext.json
  color/frame-000000.png
  depth/frame-000000.npy
  pose/frame-000000.pose.txt
  intrinsic/intrinsic_depth.txt
```

The annotation uses `point_masks`. Depth arrays store **millimetres**; `65535` denotes background. Render poses must refer to the point cloud centered by its mean XYZ, matching the adapter's query convention. Rendering data is not bundled; the source BuildingNet point clouds alone are insufficient for benchmark generation.

The Replica and BuildingNet annotation converters are also included under `tools/replica_to_partnext/` and `tools/buildingnet_to_partnext/`. Run each script with `--help` for its source annotation inputs. These converters seed the hierarchy; they do not replace manual part refinement or prepare calibrated RGB-D views.

## Benchmark output

```json
{
  "querys": [
    {
      "images_path": ["color/frame-000000.color.jpg", "color/frame-000003.color.jpg"],
      "depth_path": ["depth/frame-000000.depth.png", "depth/frame-000003.depth.png"],
      "extrinsic_path": ["extrinsic/frame-000000.txt", "extrinsic/frame-000003.txt"],
      "query_point": [135, 120],
      "node_ids": [1, 3, 4]
    }
  ]
}
```

- `querys` is the existing evaluation format's spelling.
- The three path lists have corresponding entries, relative to the scene root.
- The **first image is the anchor**. `query_point` is `[column, row]` in that RGB image, with zero-based coordinates. It is not a normalized coordinate.
- `node_ids` are the matching hierarchy path's node IDs. An enclosing root named `Object` is omitted on export.
- Part assignment uses the nearest geometry vertex to the back-projected point. Review the displayed match, especially around boundaries or when geometry, depth and pose are imperfectly aligned.
- Automatic view selection checks projected depth consistency, then samples candidates across frame order. It is not a guarantee of camera-angle diversity; fewer views may be returned if visibility is insufficient.
- Only archived queries are exported. Names, draft state and editing history stay in the session JSON.

Exports are saved to `<benchmark_dir>/<scene>/<name>.benchmark.json`, and the browser downloads a copy. Source scene directories are not changed. Previously exported scene-local benchmarks and legacy `<benchmark_dir>/<scene>.benchmark.json` files remain readable.
