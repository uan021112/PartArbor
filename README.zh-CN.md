# PartArbor

**三维部件分层标注与 Benchmark 构建**

PartArbor 是 ParS3R 论文的配套工具，包含两个工作台：

- **3D 分层标注**：加载 mesh / 点云，画笔与套索选择，分组、递归细分、合并、层级调整、可视化、爆炸图及 PartNeXt JSON 导入导出。
- **Benchmark 生成**：读取已有标注和 RGB-D 图像，点击查询部件，手动或自动选择视角，管理草稿与归档，导出图片集、查询点及节点编号。

发布版使用英文界面。详细格式与限制见 [英文 README](README.md) 和 [数据格式文档](docs/data-formats.md)。

## 安装与启动

需要 Python 3.10–3.12、支持 WebGL 的桌面浏览器。发布版已附带固定版本的 three.js；安装 Python 依赖后，两个工作台都可以离线运行。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tools/create_demo.py
python app.py
```

打开 **http://127.0.0.1:8001**。默认仅在本机提供服务；端口可通过 `--port` 调整。

## 快速体验

示例位于 `data/replica/demo-cabinet/`，由程序生成，包含柜体、左右门板和把手，共 5 个叶子部件、4 层结构和 8 个 RGB-D 视角。

1. 进入 **3D Hierarchical Annotation**，加载 `demo-cabinet_mesh.ply`。
2. 点击 **Import hierarchy**，导入同目录的 `demo-cabinet.partnext.json`。
3. 选中节点后查看分层、爆炸图，或通过 **Subdivide** 继续细分。点击 **Export hierarchy** 保存修改；Ctrl+Z 只撤销选区修改，树编辑不会自动保存。
4. 进入 **Benchmark Generation**，选择 `demo-cabinet`，点击 **Load scene**。
5. 点击门板设置查询点，手动加入图片，或在 **Automatic** 中设置视角数并自动选图。
6. 点击 **Finish and archive** 归档 query，再点击 **Export benchmark**。浏览器会下载 JSON，同时服务端保存一份。

将自己的标注用于 Benchmark 时，需要把导出的 JSON 放回匹配的场景目录，保持几何顶点顺序不变。不要在同一场景放多个候选标注文件，以免读取到旧版本。

## 数据路径

```bash
cp config.example.json config.local.json
```

修改配置中的数据根目录，支持绝对路径、`~` 和相对于配置文件的路径。也可以通过 `ANNOTATOR_CONFIG` 指定配置文件。

Benchmark 支持准备好的 Replica、Tanks and Temples、ScanNet++ iPhone 和 BuildingNet 渲染数据。需要 RGB、深度、位姿、内参及与几何对应的分层 JSON；原始数据不一定已满足该目录结构。具体文件命名、深度单位和转换方式见 [数据格式文档](docs/data-formats.md)。

默认导出位置是 `outputs/benchmarks/<scene>/`，会话位于 `outputs/benchmarks/<scene>.session.json`。已存在于场景目录中的 Benchmark 也可以读回。导出文件的 `querys` 字段沿用原有评测格式，图片路径相对于场景根目录，锚点帧排在第一张。

## 发布内容与验证

本分支包含源码、说明、合成示例生成器和测试；原始场景、标注成果、运行缓存和本机配置均不随代码发布。采用 **[MIT 许可证](LICENSE)**，数据集仍遵循各自许可。

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
npm test
npm run check
```

后两项需要 Node.js 20+。运行应用本身不需要 Node.js。
