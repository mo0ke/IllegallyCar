"""
快速验证 Shapefile 与航拍影像的兼容性。
在正式裁剪前运行此脚本，确认数据可用。

用法:
  python tools/validate_geodata.py \
      --shp geodata/shapefile/Crosswalks.shp \
      --imagery geodata/imagery/19TCG210890.jp2
"""

import argparse
import os
import sys

try:
    import geopandas as gpd
except ImportError:
    print("请安装: pip install geopandas")
    sys.exit(1)

try:
    import rasterio
except ImportError:
    print("请安装: pip install rasterio")
    sys.exit(1)

from shapely.geometry import box as shapely_box


def main():
    parser = argparse.ArgumentParser(description="验证 Shapefile + 影像兼容性")
    parser.add_argument("--shp", required=True, help="Shapefile (.shp) 路径")
    parser.add_argument("--imagery", required=True, help="航拍影像 (.jp2/.tif) 路径")
    args = parser.parse_args()

    ok = True

    # --- 1. Shapefile ---
    print("=" * 60)
    print("1. 检查 Shapefile")
    print("=" * 60)

    required_ext = {".shp", ".shx", ".dbf", ".prj"}
    base = os.path.splitext(args.shp)[0]
    for ext in required_ext:
        path = base + ext
        exists = os.path.exists(path)
        status = "OK" if exists else "MISSING"
        print(f"   {ext}: {status}")
        if not exists:
            ok = False

    if not os.path.exists(args.shp):
        print("   错误: .shp 文件不存在!")
        return

    gdf = gpd.read_file(args.shp)
    print(f"\n   记录数: {len(gdf)}")
    print(f"   CRS:    {gdf.crs}")
    print(f"   列:     {list(gdf.columns)}")

    geom_types = gdf.geometry.geom_type.value_counts()
    print(f"   几何类型:")
    for gt, cnt in geom_types.items():
        print(f"      {gt}: {cnt}")

    valid = gdf.geometry.is_valid.sum()
    empty = gdf.geometry.is_empty.sum()
    print(f"   有效几何: {valid} / {len(gdf)}")
    print(f"   空几何:   {empty}")

    shp_bounds = gdf.total_bounds
    print(f"   总范围:   {shp_bounds}")

    has_objectid = any("OBJECTID" in c.upper() for c in gdf.columns)
    has_crosstype = "CrossType" in gdf.columns
    print(f"   含 OBJECTID: {'Yes' if has_objectid else 'No'}")
    print(f"   含 CrossType: {'Yes' if has_crosstype else 'No'}")
    if has_crosstype:
        ct = gdf["CrossType"].value_counts()
        for t, c in ct.items():
            print(f"      {t}: {c}")

    # --- 2. 影像 ---
    print("\n" + "=" * 60)
    print("2. 检查航拍影像")
    print("=" * 60)

    if not os.path.exists(args.imagery):
        print(f"   错误: 影像文件不存在: {args.imagery}")
        return

    size_mb = os.path.getsize(args.imagery) / (1024 * 1024)
    print(f"   文件:   {os.path.basename(args.imagery)}")
    print(f"   大小:   {size_mb:.1f} MB")

    with rasterio.open(args.imagery) as src:
        print(f"   CRS:    {src.crs}")
        print(f"   尺寸:   {src.width} x {src.height} px")
        print(f"   波段数: {src.count}")
        print(f"   数据类型: {src.dtypes}")
        print(f"   分辨率:  {src.res}")
        print(f"   范围:   {src.bounds}")
        img_crs = src.crs
        img_bounds = shapely_box(*src.bounds)

    # --- 3. CRS 对齐 ---
    print("\n" + "=" * 60)
    print("3. CRS 兼容性检查")
    print("=" * 60)

    if gdf.crs == img_crs:
        print(f"   CRS 一致: {gdf.crs}")
    elif gdf.crs is not None and img_crs is not None:
        print(f"   CRS 不一致!")
        print(f"      Shapefile: {gdf.crs}")
        print(f"      影像:      {img_crs}")
        print(f"   -> 裁剪工具会自动重投影 Shapefile，无需手动处理")
        gdf = gdf.to_crs(img_crs)
        print(f"   -> 已重投影到 {img_crs}")
    else:
        print("   警告: 无法确认 CRS 兼容性 (某个数据缺少 CRS 信息)")
        ok = False

    # --- 4. 空间覆盖 ---
    print("\n" + "=" * 60)
    print("4. 空间覆盖分析")
    print("=" * 60)

    in_range = gdf[gdf.geometry.intersects(img_bounds)]
    total = len(gdf)
    covered = len(in_range)
    pct = covered / total * 100 if total > 0 else 0

    print(f"   Shapefile 总记录:      {total}")
    print(f"   落在影像范围内:        {covered} ({pct:.1f}%)")
    print(f"   不在影像范围 (将跳过): {total - covered}")

    if covered == 0:
        print("\n   !! 没有斑马线落在此影像范围内 !!")
        print("   可能原因:")
        print("     - 影像瓦片与斑马线不在同一区域")
        print("     - CRS 投影有误")
        print("     - 需要下载更多影像瓦片")
        ok = False
    else:
        area_stats = in_range.geometry.area
        print(f"\n   覆盖范围内斑马线面积统计:")
        print(f"      最小: {area_stats.min():.2f}")
        print(f"      最大: {area_stats.max():.2f}")
        print(f"      均值: {area_stats.mean():.2f}")

        if has_crosstype:
            ct_in = in_range["CrossType"].value_counts()
            print(f"   覆盖范围内 CrossType 分布:")
            for t, c in ct_in.items():
                print(f"      {t}: {c}")

    # --- 结论 ---
    print("\n" + "=" * 60)
    if ok and covered > 0:
        print(f"PASS: 数据验证通过! 预计可裁剪 ~{covered} 个斑马线样本")
        print(f"\n运行裁剪:")
        print(f"  python tools/crop_crosswalks.py \\")
        print(f"      --shp \"{args.shp}\" \\")
        print(f"      --imagery \"{args.imagery}\" \\")
        print(f"      --csv Crosswalks.csv \\")
        print(f"      --output obb_dataset_augmented")
    else:
        print("FAIL: 数据存在问题，请检查上方输出")
    print("=" * 60)


if __name__ == "__main__":
    main()
