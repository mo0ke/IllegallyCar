"""
从 Shapefile + 航拍影像中裁剪斑马线区域，生成 YOLO OBB 格式的训练数据。

用法:
  python tools/crop_crosswalks.py \
      --shp geodata/shapefile/Crosswalks.shp \
      --imagery geodata/imagery/ \
      --csv Crosswalks.csv \
      --output obb_dataset_augmented \
      --crop-size 640 \
      --margin 1.5

所需数据:
  1. Shapefile (.shp + .shx + .dbf + .prj) — 包含斑马线多边形几何坐标
  2. 航拍影像 (GeoTIFF / JP2) — 与 Shapefile 同一坐标系
  3. Crosswalks.csv (可选) — 用于获取 CrossType 标签信息

依赖:
  pip install geopandas rasterio shapely opencv-python numpy
"""

import argparse
import csv
import os
import random
import sys
from pathlib import Path

import cv2
import numpy as np

try:
    import geopandas as gpd
except ImportError:
    print("请安装 geopandas: pip install geopandas")
    sys.exit(1)

try:
    import rasterio
    from rasterio.windows import from_bounds
    from rasterio.transform import rowcol
except ImportError:
    print("请安装 rasterio: pip install rasterio")
    sys.exit(1)

from shapely.geometry import box as shapely_box

RASTER_EXTENSIONS = {".tif", ".tiff", ".geotiff", ".img", ".jp2", ".j2k", ".jpx"}

# ============================================================
# YOLO OBB 标签映射 (与 dataset.yaml 一致)
# ============================================================
CLASS_MAP = {
    "crosswalk": 0,
    "guide_arrows": 1,
}

CROSSTYPE_TO_CLASS = {
    "Zebra": "crosswalk",
    "Parallel": "crosswalk",
}


# ============================================================
# 核心: 从 GeoTIFF 裁剪一个多边形区域
# ============================================================
def crop_polygon_from_raster(raster_path, polygon, crop_size=640, margin=1.5):
    """
    从 GeoTIFF 中裁剪包含指定多边形的正方形区域。

    Args:
        raster_path: GeoTIFF 文件路径
        polygon: shapely Polygon 对象 (斑马线多边形)
        crop_size: 输出图片尺寸 (像素)
        margin: 裁剪边距倍率 (1.5 = 多边形外扩 50%)

    Returns:
        (image_array, pixel_corners) 或 (None, None) 失败时
        pixel_corners: 多边形最小外接旋转矩形的 4 个角点在裁剪图中的像素坐标
    """
    with rasterio.open(raster_path) as src:
        minx, miny, maxx, maxy = polygon.bounds
        cx, cy = (minx + maxx) / 2, (miny + maxy) / 2
        span = max(maxx - minx, maxy - miny) * margin

        half = span / 2
        win_bounds = (cx - half, cy - half, cx + half, cy + half)

        raster_bounds = shapely_box(*src.bounds)
        crop_bounds = shapely_box(*win_bounds)
        if not raster_bounds.intersects(crop_bounds):
            return None, None

        win_bounds_clipped = (
            max(win_bounds[0], src.bounds.left),
            max(win_bounds[1], src.bounds.bottom),
            min(win_bounds[2], src.bounds.right),
            min(win_bounds[3], src.bounds.top),
        )

        window = from_bounds(*win_bounds_clipped, transform=src.transform)
        bands = src.read(window=window)

        if bands.shape[0] == 0 or bands.shape[1] == 0 or bands.shape[2] == 0:
            return None, None

        if bands.shape[0] >= 3:
            img = np.transpose(bands[:3], (1, 2, 0))
        else:
            img = np.transpose(bands, (1, 2, 0))
            if img.shape[2] == 1:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

        img_h, img_w = img.shape[:2]
        if img_h < 10 or img_w < 10:
            return None, None

        img_resized = cv2.resize(img, (crop_size, crop_size))

        scale_x = crop_size / (win_bounds_clipped[2] - win_bounds_clipped[0])
        scale_y = crop_size / (win_bounds_clipped[3] - win_bounds_clipped[1])

        obb = polygon.minimum_rotated_rectangle
        coords = list(obb.exterior.coords)[:4]

        pixel_corners = []
        for gx, gy in coords:
            px = (gx - win_bounds_clipped[0]) * scale_x
            py = (win_bounds_clipped[3] - gy) * scale_y  # y 轴翻转
            pixel_corners.append((px, py))

        return img_resized, pixel_corners


# ============================================================
# 生成 YOLO OBB 标签行
# ============================================================
def make_obb_label(class_id, pixel_corners, img_size):
    """
    将像素坐标角点转为 YOLO OBB 归一化格式。

    YOLO OBB 格式: class_id x1 y1 x2 y2 x3 y3 x4 y4
    所有坐标归一化到 [0, 1]
    """
    normalized = []
    for px, py in pixel_corners:
        nx = max(0.0, min(1.0, px / img_size))
        ny = max(0.0, min(1.0, py / img_size))
        normalized.append(f"{nx:.6f}")
        normalized.append(f"{ny:.6f}")
    return f"{class_id} " + " ".join(normalized)


# ============================================================
# 加载 CSV 获取 CrossType 信息
# ============================================================
def load_crosstype_map(csv_path):
    """从 Crosswalks.csv 加载 OBJECTID → CrossType 映射"""
    mapping = {}
    if not csv_path or not os.path.exists(csv_path):
        return mapping

    with open(csv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            oid_key = None
            for key in reader.fieldnames:
                if "OBJECTID" in key:
                    oid_key = key
                    break
            if oid_key:
                try:
                    mapping[int(row[oid_key])] = row.get("CrossType", "").strip()
                except (ValueError, KeyError):
                    pass
    return mapping


# ============================================================
# 影像索引：缓存每个文件的 bounds，避免反复打开大文件
# ============================================================
_raster_bounds_cache = {}


def build_raster_index(raster_files):
    """预加载所有影像的 bounds 和 CRS"""
    index = []
    for rpath in raster_files:
        try:
            with rasterio.open(rpath) as src:
                bounds = shapely_box(*src.bounds)
                crs = src.crs
                index.append({"path": rpath, "bounds": bounds, "crs": crs})
                print(f"      影像: {os.path.basename(rpath)} | CRS: {crs} | "
                      f"Bounds: {src.bounds}")
        except Exception as e:
            print(f"      警告: 无法打开 {rpath}: {e}")
    return index


def find_covering_raster(polygon, raster_index):
    """找到覆盖给定多边形的第一个影像文件 (使用预建索引)"""
    poly_center = polygon.centroid

    for item in raster_index:
        if item["bounds"].contains(poly_center):
            return item["path"]
    return None


# ============================================================
# 主流程
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description="从 Shapefile + 航拍影像裁剪斑马线, 生成 YOLO OBB 训练数据"
    )
    parser.add_argument("--shp", required=True, help="斑马线 Shapefile (.shp) 路径")
    parser.add_argument(
        "--imagery", required=True,
        help="航拍影像路径 (单个 GeoTIFF 或包含多个 .tif 的目录)",
    )
    parser.add_argument("--csv", default=None, help="Crosswalks.csv 路径 (可选, 用于 CrossType)")
    parser.add_argument("--output", default="obb_dataset_augmented", help="输出目录")
    parser.add_argument("--crop-size", type=int, default=640, help="裁剪图片尺寸 (默认 640)")
    parser.add_argument("--margin", type=float, default=1.5, help="裁剪边距倍率 (默认 1.5)")
    parser.add_argument("--max-samples", type=int, default=None, help="最大样本数 (默认全部)")
    parser.add_argument(
        "--split", type=float, nargs=3, default=[0.8, 0.1, 0.1],
        metavar=("TRAIN", "VAL", "TEST"),
        help="train/val/test 划分比例 (默认 0.8 0.1 0.1)",
    )
    parser.add_argument("--min-area", type=float, default=10.0, help="最小多边形面积 (平方米, 过滤噪声)")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    # --- 1. 读取 Shapefile ---
    print(f"[1/5] 读取 Shapefile: {args.shp}")
    gdf = gpd.read_file(args.shp)
    print(f"      共 {len(gdf)} 条记录, CRS: {gdf.crs}")
    print(f"      列: {list(gdf.columns)}")

    if gdf.geometry.is_empty.all():
        print("错误: Shapefile 中没有有效几何体")
        return

    # --- 2. 收集航拍影像 ---
    print(f"[2/5] 收集航拍影像: {args.imagery}")
    if os.path.isdir(args.imagery):
        raster_files = sorted(
            str(p)
            for p in Path(args.imagery).rglob("*")
            if p.suffix.lower() in RASTER_EXTENSIONS
        )
    else:
        raster_files = [args.imagery]
    print(f"      找到 {len(raster_files)} 个影像文件")

    if not raster_files:
        print("错误: 未找到任何影像文件")
        return

    raster_index = build_raster_index(raster_files)
    if not raster_index:
        print("错误: 没有可用的影像文件")
        return

    # --- CRS 对齐检查 ---
    raster_crs = raster_index[0]["crs"]
    if gdf.crs and raster_crs and gdf.crs != raster_crs:
        print(f"      CRS 不一致! Shapefile={gdf.crs}, 影像={raster_crs}")
        print(f"      正在将 Shapefile 重投影到 {raster_crs} ...")
        gdf = gdf.to_crs(raster_crs)
        print(f"      重投影完成")

    # 预筛选: 只保留在影像覆盖范围内的斑马线
    all_imagery_bounds = raster_index[0]["bounds"]
    for item in raster_index[1:]:
        all_imagery_bounds = all_imagery_bounds.union(item["bounds"])

    original_count = len(gdf)
    gdf = gdf[gdf.geometry.intersects(all_imagery_bounds)].copy()
    print(f"      影像范围内的斑马线: {len(gdf)} / {original_count}")

    if len(gdf) == 0:
        print("错误: 没有斑马线落在影像覆盖范围内")
        return

    # --- 3. 加载 CrossType 映射 ---
    crosstype_map = load_crosstype_map(args.csv)
    if crosstype_map:
        print(f"[3/5] 已加载 {len(crosstype_map)} 条 CrossType 映射")
    else:
        print("[3/5] 未加载 CSV 或无 CrossType 信息, 所有斑马线标记为 class 0")

    # --- 4. 创建输出目录 ---
    splits = {"train": args.split[0], "val": args.split[1], "test": args.split[2]}
    for split in splits:
        os.makedirs(os.path.join(args.output, split, "images"), exist_ok=True)
        os.makedirs(os.path.join(args.output, split, "labels"), exist_ok=True)

    # --- 5. 逐条裁剪 ---
    print(f"[4/5] 开始裁剪 (共 {len(gdf)} 条候选)...")
    indices = list(range(len(gdf)))
    random.shuffle(indices)
    if args.max_samples:
        indices = indices[: args.max_samples]

    success, skipped = 0, 0

    for idx in indices:
        row = gdf.iloc[idx]
        polygon = row.geometry

        if polygon is None or polygon.is_empty:
            skipped += 1
            continue

        if polygon.area < args.min_area:
            skipped += 1
            continue

        raster_path = find_covering_raster(polygon, raster_index)
        if raster_path is None:
            skipped += 1
            continue

        img, corners = crop_polygon_from_raster(
            raster_path, polygon, args.crop_size, args.margin,
        )
        if img is None:
            skipped += 1
            continue

        oid = row.get("OBJECTID", idx)
        cross_type = crosstype_map.get(oid, "") if crosstype_map else ""
        class_name = CROSSTYPE_TO_CLASS.get(cross_type, "crosswalk")
        class_id = CLASS_MAP.get(class_name, 0)

        label_line = make_obb_label(class_id, corners, args.crop_size)

        r = random.random()
        if r < splits["train"]:
            split = "train"
        elif r < splits["train"] + splits["val"]:
            split = "val"
        else:
            split = "test"

        filename = f"cw_{oid:06d}"
        img_path = os.path.join(args.output, split, "images", f"{filename}.jpg")
        lbl_path = os.path.join(args.output, split, "labels", f"{filename}.txt")

        cv2.imwrite(img_path, img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        with open(lbl_path, "w") as f:
            f.write(label_line + "\n")

        success += 1
        if success % 500 == 0:
            print(f"      已处理 {success} 张 (跳过 {skipped})")

    print(f"[5/5] 完成! 成功: {success}, 跳过: {skipped}")

    # --- 6. 生成 dataset.yaml ---
    yaml_path = os.path.join(args.output, "dataset.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(f"path: {os.path.abspath(args.output)}\n")
        f.write("train: train/images\n")
        f.write("val: val/images\n")
        f.write("test: test/images\n\n")
        f.write(f"nc: {len(CLASS_MAP)}\n")
        f.write(f"names: {list(CLASS_MAP.keys())}\n")
    print(f"      dataset.yaml 已生成: {yaml_path}")

    # --- 统计 ---
    for split in splits:
        img_dir = os.path.join(args.output, split, "images")
        n = len([f for f in os.listdir(img_dir) if f.endswith(".jpg")])
        print(f"      {split}: {n} 张")


if __name__ == "__main__":
    main()
