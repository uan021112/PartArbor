#!/usr/bin/env python3
"""
BuildingNet → PartNeXt 格式转换脚本

将 BuildingNet 数据集（点云 PLY + 标签 JSON）转换为 PartNeXt 格式 JSON。
点云与标签前缀相同，只需输入 PLY 或标签 JSON 任一路径即可自动匹配。

用法:
    # 输入 PLY 路径
    python3 tools/buildingnet_to_partnext/buildingnet_to_partnext.py \\
        /path/to/BuildingNet/POINT_CLOUDS/COMMERCIALhouse_mesh0798.ply

    # 输入标签路径
    python3 tools/buildingnet_to_partnext/buildingnet_to_partnext.py \\
        /path/to/BuildingNet/point_labels/COMMERCIALhouse_mesh0798_label.json

    # 指定输出路径
    python3 tools/buildingnet_to_partnext/buildingnet_to_partnext.py \\
        /path/to/file.ply -o output.partnext.json
"""

import argparse
import json
import os
import re
import sys


def resolve_paths(input_path):
    """
    根据输入路径自动匹配对应的 PLY 和标签文件路径。
    支持输入 PLY 路径或 _label.json 路径，自动推导另一个。
    """
    input_path = os.path.abspath(input_path)
    dirname = os.path.dirname(input_path)
    basename = os.path.basename(input_path)

    if input_path.endswith('.ply'):
        ply_path = input_path
        stem = basename[:-4]
        parent = os.path.dirname(dirname)
        label_path = os.path.join(parent, 'point_labels', stem + '_label.json')
        if not os.path.exists(label_path):
            label_path = os.path.join(dirname, stem + '_label.json')

    elif input_path.endswith('_label.json'):
        label_path = input_path
        stem = basename[:-11]
        parent = os.path.dirname(dirname)
        ply_path = os.path.join(parent, 'POINT_CLOUDS', stem + '.ply')
        if not os.path.exists(ply_path):
            ply_path = os.path.join(dirname, stem + '.ply')

    else:
        # 当作前缀处理
        print(f"Warning: 无法从扩展名判断文件类型，当作前缀处理: {input_path}",
              file=sys.stderr)
        stem = basename.rstrip('/')
        if stem.endswith('_label'):
            stem = stem[:-6]
        ply_dir = os.path.join('POINT_CLOUDS')
        label_dir = os.path.join('point_labels')
        ply_path = os.path.join(dirname, ply_dir, stem + '.ply')
        label_path = os.path.join(dirname, label_dir, stem + '_label.json')
        if not os.path.exists(ply_path):
            ply_path = os.path.join(dirname, stem + '.ply')
            label_path = os.path.join(dirname, stem + '_label.json')

    return ply_path, label_path


def parse_ply_numpy(ply_path):
    """使用 numpy 解析 PLY 文件，返回 (points_list, num_points)"""
    import numpy as np

    with open(ply_path, 'r') as f:
        header_end = 0
        for line in f:
            header_end += 1
            if line.strip() == 'end_header':
                break

    # 读头部获取顶点数
    with open(ply_path, 'r') as f:
        header = f.read(4096)
    m = re.search(r'element vertex (\d+)', header)
    if not m:
        raise ValueError(f"无法从 PLY 文件获取顶点数: {ply_path}")
    num_vertices = int(m.group(1))

    data = np.loadtxt(ply_path, skiprows=header_end, max_rows=num_vertices, usecols=(0, 1, 2))
    if data.ndim == 1:
        data = data.reshape(1, -1)

    points = data.tolist()
    return points, num_vertices


def parse_ply_manual(ply_path):
    """纯 Python 解析 PLY（numpy 不可用时的降级方案）"""
    with open(ply_path, 'r') as f:
        content = f.read()

    header_end = content.find('end_header')
    if header_end == -1:
        raise ValueError(f"无效的 PLY 文件 (无 end_header): {ply_path}")

    header = content[:header_end]
    m = re.search(r'element vertex (\d+)', header)
    if not m:
        raise ValueError(f"无法从 PLY 文件获取顶点数: {ply_path}")
    num_vertices = int(m.group(1))

    data_start = header_end + len('end_header\n')
    data_text = content[data_start:]

    lines = data_text.strip().split('\n')
    points = []
    for line in lines[:num_vertices]:
        parts = line.strip().split()
        if len(parts) >= 3:
            points.append([float(parts[0]), float(parts[1]), float(parts[2])])

    if len(points) != num_vertices:
        raise ValueError(f"期望 {num_vertices} 个点, 实际得到 {len(points)} 个")
    return points, num_vertices


def read_ply_points(ply_path):
    """读取 PLY 文件中的点云坐标 (x, y, z)。"""
    try:
        return parse_ply_numpy(ply_path)
    except Exception as e:
        print(f"numpy 解析失败 ({e}), 使用手动解析...", file=sys.stderr)
        return parse_ply_manual(ply_path)


def read_labels(label_path):
    """读取 BuildingNet 标签 JSON，返回 {point_index: label_id}。"""
    with open(label_path, 'r') as f:
        labels = json.load(f)
    return {int(k): v for k, v in labels.items()}


def build_point_masks(labels, num_points):
    """
    将标签数据按 label 值分组，构建 point_masks。
    返回 {label_str: [sorted point indices]}。
    """
    masks = {}
    for idx, label in labels.items():
        label_str = str(label)
        if label_str not in masks:
            masks[label_str] = []
        masks[label_str].append(idx)
    for k in masks:
        masks[k].sort()
    return masks


def build_hierarchy(unique_labels):
    """
    构建 hierarchyList。
    BuildingNet 标签是扁平的，创建二级结构：根节点 + 每个标签一个叶子节点。
    """
    children = []
    for i, label_str in enumerate(unique_labels, 1):
        children.append({
            "name": f"part_{label_str}",
            "nodeId": i,
            "refNodeId": 0,
            "maskId": int(label_str)
        })

    return [{
        "name": "BuildingNet",
        "nodeId": 0,
        "refNodeId": 0,
        "children": children
    }]


def extract_type_id(model_id):
    """从 model_id 提取 type_id（类别前缀，如 COMMERCIAL、PUBLIC）。"""
    m = re.match(r'^([A-Z]+)', model_id)
    return m.group(1) if m else "buildingnet"


def batch_convert(ply_dir, label_dir, output_dir, type_id=None):
    """批量转换 BuildingNet 数据集所有模型。"""
    from pathlib import Path
    import glob

    ply_dir = Path(ply_dir).expanduser().resolve()
    label_dir = Path(label_dir).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    ply_files = sorted(ply_dir.glob("*.ply"))
    print(f"找到 {len(ply_files)} 个 PLY 文件")

    success = 0
    errors = []

    for ply_path in ply_files:
        model_id = ply_path.stem
        label_path = label_dir / f"{model_id}_label.json"

        if not label_path.is_file():
            errors.append(f"{model_id}: 标签文件不存在")
            continue

        out_path = output_dir / f"{model_id}.partnext.json"
        if out_path.is_file():
            print(f"  [{success+1}/{len(ply_files)}] 跳过已存在: {model_id}")
            success += 1
            continue

        try:
            points, num_points = read_ply_points(str(ply_path))
            labels = read_labels(str(label_path))

            if len(labels) != num_points:
                errors.append(f"{model_id}: 标签数 ({len(labels)}) != 点数 ({num_points})")
                continue

            point_masks = build_point_masks(labels, num_points)
            unique_labels = sorted(point_masks.keys(), key=int)
            hierarchy = build_hierarchy(unique_labels)

            tid = type_id or extract_type_id(model_id)
            output_payload = {
                "model_id": model_id,
                "type_id": tid,
                "geometry_type": "pointcloud",
                "point_count": num_points,
                "points": repr({"xyz": points}),
                "point_masks": repr(point_masks),
                "hierarchyList": repr(hierarchy),
            }

            with open(str(out_path), 'w') as f:
                json.dump(output_payload, f, indent=2, ensure_ascii=False)

            print(f"  [{success+1}/{len(ply_files)}] OK: {model_id} ({num_points} pts, {len(unique_labels)} labels)")
            success += 1

        except Exception as e:
            errors.append(f"{model_id}: {e}")
            print(f"  [{success+1}/{len(ply_files)}] ERROR: {model_id}: {e}")

    print(f"\n完成: {success}/{len(ply_files)} 成功")
    if errors:
        print(f"错误 ({len(errors)}):")
        for e in errors[:10]:
            print(f"  - {e}")
        if len(errors) > 10:
            print(f"  ... 及 {len(errors)-10} 个其他错误")


def main():
    parser = argparse.ArgumentParser(
        description='BuildingNet → PartNeXt 格式转换',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 单个转换
  %(prog)s /path/to/BuildingNet/POINT_CLOUDS/COMMERCIALhouse_mesh0798.ply
  %(prog)s /path/to/BuildingNet/point_labels/COMMERCIALhouse_mesh0798_label.json

  # 批量转换
  %(prog)s --batch --ply-dir /path/to/BuildingNet/POINT_CLOUDS \\
      --label-dir /path/to/BuildingNet/point_labels \\
      --output-dir /path/to/BuildingNet/partnext
        """,
    )
    parser.add_argument('input', nargs='?', help='点云 PLY 或标签 JSON 路径')
    parser.add_argument('-o', '--output', help='输出 PartNeXt JSON 路径')
    parser.add_argument('--type-id', help='type_id（默认从文件名自动提取）')
    parser.add_argument('--model-id', help='model_id（默认使用文件名）')
    parser.add_argument('--batch', action='store_true', help='批量转换模式')
    parser.add_argument('--ply-dir', help='PLY 文件目录（批量模式）')
    parser.add_argument('--label-dir', help='标签 JSON 目录（批量模式）')
    parser.add_argument('--output-dir', help='输出目录（批量模式）')
    args = parser.parse_args()

    if args.batch:
        batch_convert(
            ply_dir=args.ply_dir,
            label_dir=args.label_dir,
            output_dir=args.output_dir,
            type_id=args.type_id,
        )
        return

    # ----- 路径解析 -----
    ply_path, label_path = resolve_paths(args.input)

    if not os.path.exists(ply_path):
        print(f"错误: PLY 文件不存在: {ply_path}", file=sys.stderr)
        sys.exit(1)
    if not os.path.exists(label_path):
        print(f"错误: 标签文件不存在: {label_path}", file=sys.stderr)
        sys.exit(1)

    # ----- 模型/类型 ID -----
    ply_basename = os.path.basename(ply_path)
    model_id = args.model_id or ply_basename.rsplit('.', 1)[0]
    type_id = args.type_id or extract_type_id(model_id)

    print(f"PLY:   {ply_path}")
    print(f"Label: {label_path}")
    print(f"model_id: {model_id}")
    print(f"type_id:  {type_id}")

    # ----- 读取点云 -----
    print("读取点云...")
    points, num_points = read_ply_points(ply_path)
    print(f"  点数: {num_points}")

    # ----- 读取标签 -----
    print("读取标签...")
    labels = read_labels(label_path)
    if len(labels) != num_points:
        print(f"错误: 标签数量 ({len(labels)}) 与点数 ({num_points}) 不匹配",
              file=sys.stderr)
        sys.exit(1)

    # ----- 构建 mask -----
    print("构建 point_masks...")
    point_masks = build_point_masks(labels, num_points)
    unique_labels = sorted(point_masks.keys(), key=int)
    print(f"  唯一标签: {', '.join(unique_labels)}")
    for k in unique_labels:
        print(f"    标签 {k}: {len(point_masks[k])} 点")

    # ----- 构建 hierarchy -----
    print("构建 hierarchyList...")
    hierarchy = build_hierarchy(unique_labels)

    # ----- 构建 PartNeXt JSON -----
    output_payload = {
        "model_id": model_id,
        "type_id": type_id,
        "geometry_type": "pointcloud",
        "point_count": num_points,
        "points": repr({"xyz": points}),
        "point_masks": repr(point_masks),
        "hierarchyList": repr(hierarchy),
    }

    # ----- 输出 -----
    output_path = args.output or f"{model_id}.partnext.json"
    print(f"写入: {output_path}")
    with open(output_path, 'w') as f:
        json.dump(output_payload, f, indent=2, ensure_ascii=False)

    print("完成!")


if __name__ == '__main__':
    main()
