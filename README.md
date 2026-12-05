# PartArbor

**Hierarchical 3D Annotation and Benchmark Construction**

Browser-based tools for **3D hierarchical part annotation** and **multi-view benchmark generation**, prepared as companion tooling for ParS3R.

[中文说明](README.zh-CN.md) · [Data formats](docs/data-formats.md) · [MIT license](LICENSE)

| Workspace | What it does |
| --- | --- |
| **3D Hierarchical Annotation** | Load a mesh or point cloud, brush or lasso vertices, build and refine a part hierarchy, inspect colored or exploded views, and export PartNeXt-style JSON. |
| **Benchmark Generation** | Read existing annotations and calibrated RGB-D views, choose a query pixel and its owning parts, assemble image sets manually or automatically, and export benchmark JSON. |

![Hierarchical part annotation and exploded view](docs/screenshots/annotator.png)

![Multi-view benchmark generation](docs/screenshots/benchmark.png)

## Quick start

Requires **Python 3.10–3.12** and a desktop browser with WebGL. No GPU framework or model checkpoint is required. The required three.js 0.164.1 modules are bundled under `static/vendor/three/`; after installing the Python dependencies, both workspaces run offline.

From the repository directory:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tools/create_demo.py
python app.py
```

On Windows, activate the environment with `.venv\Scripts\activate` instead.

Open **http://127.0.0.1:8001**. The home page has two workspaces:

- `/annotator` — 3D Hierarchical Annotation
- `/benchmark` — Benchmark Generation

The server binds to localhost by default. Use `python app.py --port 8002` to change the port. `--host 0.0.0.0` enables access from other machines; use it only on a trusted network, as this local research tool has no accounts or authentication. The debugger is off unless `--debug` is supplied.

## Try the complete workflow

The demo generator creates an original synthetic cabinet with **5 leaf parts, 4 hierarchy levels and 8 calibrated RGB-D views** under `data/replica/demo-cabinet/`. It does not download or redistribute any dataset. Running the generator again refuses to overwrite an existing scene.

### 1. Inspect or edit the hierarchy

1. Open **3D Hierarchical Annotation** and choose `data/replica/demo-cabinet/demo-cabinet_mesh.ply` as the local file.
2. Click **Import hierarchy** and choose `demo-cabinet.partnext.json` from the same directory.
3. Select a node and use **Visualize selected** or **Explode selected** to inspect its parts.
4. Use **Brush** or **Lasso**, then **Save as leaf** to annotate new parts. Groups organize leaves; drag nodes or use the reorder buttons to adjust the tree. Double-click a name to rename it.
5. A leaf's **Subdivide** action isolates it. Select a proper subset and click **Finish subdivision** to create selected and remaining child parts. Repeat for finer levels. **Merge siblings** and **Merge leaves** combine leaves.
6. Click **Export hierarchy** to download the annotation. The benchmark reader expects one `*.partnext.json` beside the matching geometry; replace the demo's annotation there with your exported file when testing edits.

Hold **Ctrl** to navigate while using brush/lasso. **W/A/S/D/Q/E** move the camera when the viewport is active. **Ctrl+Z** undoes selection changes; it does not undo hierarchy edits. Annotation edits stay in browser memory until exported.

The annotator accepts PLY, PCD, OBJ, STL, GLB and self-contained glTF. **PLY is recommended for benchmark work** because the annotation and query reader must refer to the same vertex order. OBJ/glTF currently select the first usable geometry object. External glTF buffers/textures and multi-object scene merging are not supported by the single-file importer. Geometry orientation controls change the view; exported masks still index the original geometry.

### 2. Build a benchmark

1. Open **Benchmark Generation**, select `demo-cabinet`, and click **Load scene**.
2. Click a door panel to set a query pixel. On frame 0, pixel `[135, 120]` resolves to `Object / cabinet / left_door / panel`.
3. Add views manually, or choose **Automatic**, set a view count, and click **Select views**. Automatic selection back-projects the query point and checks visibility against other frames' depth maps.
4. Review the matched nodes, name the query, and click **Finish and archive**. Repeat for more query points. Drafts and archived queries can be edited, cloned or removed.
5. Click **Export benchmark**. Only archived queries are exported. The JSON is downloaded by the browser and saved under `outputs/benchmarks/<scene>/`.

Query sessions are saved under `outputs/benchmarks/<scene>.session.json`. Existing exported benchmarks can be loaded back into the workspace. Paths inside the exported JSON are relative to the **scene directory**, and the anchor image is first in each image set. The key `querys` is retained for compatibility with the existing evaluation format.

## Use your own data

The annotator works directly with local geometry and an optional annotation JSON. Benchmark generation additionally needs matching RGB frames, depth, camera poses and intrinsics. Raw dataset downloads alone are not necessarily in the prepared layout expected by this tool.

```bash
cp config.example.json config.local.json
```

Edit the paths in `config.local.json`. Relative paths resolve against the configuration file's directory; absolute paths and `~` are accepted. Alternatively, set `ANNOTATOR_CONFIG` to another configuration file before starting the app.

| Configuration key | Default | Contents |
| --- | --- | --- |
| `replica_root` | `data/replica` | Prepared Replica-style scene directories, including the demo |
| `tnt_root` | `data/tanks-and-temples` | Tanks and Temples scenes with `processed/` RGB-D assets |
| `scannetpp_root` | `data/scannetpp` | ScanNet++ scenes with aligned scans and extracted iPhone frames |
| `buildingnet_benchmark_root` | `data/buildingnet/benchmark` | Prepared BuildingNet models with rendered views |
| `upload_dir` | `uploads` | Copies made by the optional server-upload button |
| `benchmark_dir` | `outputs/benchmarks` | Sessions and benchmark exports |

Use unique scene directory names across roots. Restart the server after changing configuration or replacing cached ScanNet++ assets. Data, uploads, local configuration and generated outputs are ignored by Git.

See **[data formats](docs/data-formats.md)** for exact filenames, coordinate conventions, depth units, annotation fields and dataset conversion commands. The prepared BuildingNet adapter belongs to Benchmark Generation; a separate dataset browser is not included in this release.

## Checks

Python tests use temporary synthetic assets and do not require any dataset. JavaScript tests require **Node.js 20+**; Node is not required to run the application.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
npm test
npm run check
```

GitHub Actions runs the checks on Python 3.10 and 3.12. Tests cover query geometry, ScanNet++ frame handling, session/archive behavior, export/reload, frame-zero selection, configuration and a complete synthetic benchmark workflow.

## Repository layout

```text
app.py                   Flask pages, uploads and benchmark API
settings.py              Portable path configuration
templates/               Home and the two workspaces
static/                  three.js annotator and benchmark UI
tools/create_demo.py      Synthetic example generator
tools/*_to_partnext/      Dataset annotation conversion helpers
tools/part_extractor/     Geometry extraction helper
tests/                   Synthetic regression tests
docs/data-formats.md      Annotation and prepared dataset contracts
```

## License and data

The source code and synthetic demo generator are released under the **[MIT License](LICENSE)**. The bundled [three.js modules](static/vendor/three/README.md) retain their upstream MIT license and copyright notices. Other dependencies and datasets retain their own licenses. No original dataset files, model checkpoints or paper benchmark annotations are bundled in this source release.
