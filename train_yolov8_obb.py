"""
YOLOv8-OBB 训练脚本 - 斑马线旋转框检测
=========================================
支持: HBB→OBB标注转换 / 数据集划分 / 训练 / 验证 / 导出 / 推理

新增 CrosswalkNet 模式 (arXiv:2506.07885):
  --crosswalknet  启用 Dual-branch SPPF + Soft-CBAM 增强架构

OBB 标注格式 (每行):
  class_id  x1 y1  x2 y2  x3 y3  x4 y4
  四个顶点坐标，归一化到 [0, 1]

用法:
  python train_yolov8_obb.py init   --data_dir obb_dataset
  python train_yolov8_obb.py convert --src_dir train_data_v5_format_1 --dst_dir obb_dataset
  python train_yolov8_obb.py train  --data_dir obb_dataset --crosswalknet
  python train_yolov8_obb.py train  --data_dir obb_dataset --epochs 200
  python train_yolov8_obb.py val    --weights runs/obb/best.pt --data_dir obb_dataset
  python train_yolov8_obb.py export --weights runs/obb/best.pt --format onnx
  python train_yolov8_obb.py predict --weights runs/obb/best.pt --source test_images/
"""

import argparse
import math
import os
import random
import shutil
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

try:
    from ultralytics import YOLO
except ImportError:
    print("请先安装 ultralytics: pip install ultralytics")
    sys.exit(1)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


# ============================================================
# 工具函数
# ============================================================

def _list_images(directory):
    if not os.path.isdir(directory):
        return []
    return sorted(f for f in os.listdir(directory)
                  if Path(f).suffix.lower() in IMAGE_EXTS)


def _collect_all_pairs(data_dir):
    """收集 data_dir 下所有 (img, lbl) 对，兼容扁平与已拆分结构"""
    pairs = []

    flat_img = os.path.join(data_dir, "images")
    flat_lbl = os.path.join(data_dir, "labels")
    if _list_images(flat_img):
        for name in _list_images(flat_img):
            img = os.path.join(flat_img, name)
            lbl = os.path.join(flat_lbl, Path(name).stem + ".txt")
            pairs.append((img, lbl if os.path.exists(lbl) else None))

    for split in ("train", "val", "test"):
        img_dir = os.path.join(data_dir, split, "images")
        lbl_dir = os.path.join(data_dir, split, "labels")
        for name in _list_images(img_dir):
            img = os.path.join(img_dir, name)
            lbl = os.path.join(lbl_dir, Path(name).stem + ".txt")
            pairs.append((img, lbl if os.path.exists(lbl) else None))

    return pairs


# ============================================================
# HBB → OBB 标注转换
# ============================================================

def hbb_to_obb_label(cx, cy, w, h, angle_deg=0.0):
    """将 YOLO HBB (cx, cy, w, h) 转为 OBB 四顶点 (x1,y1 .. x4,y4)。

    angle_deg: 旋转角度（度），默认 0 即水平框。
    顶点顺序: 左上 → 右上 → 右下 → 左下（旋转后）。
    所有坐标保持归一化 [0, 1]。
    """
    hw, hh = w / 2, h / 2
    corners = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]

    rad = math.radians(angle_deg)
    cos_a, sin_a = math.cos(rad), math.sin(rad)

    pts = []
    for dx, dy in corners:
        rx = cos_a * dx - sin_a * dy + cx
        ry = sin_a * dx + cos_a * dy + cy
        pts.extend([rx, ry])
    return pts


def convert_label_file(src_path, dst_path, angle_deg=0.0):
    """将单个 HBB 标注文件转为 OBB 格式"""
    lines = []
    with open(src_path, "r") as f:
        for raw in f:
            parts = raw.strip().split()
            if len(parts) < 5:
                continue

            cls_id = parts[0]
            values = list(map(float, parts[1:]))

            if len(values) == 4:
                cx, cy, w, h = values
                pts = hbb_to_obb_label(cx, cy, w, h, angle_deg)
                coords = " ".join(f"{v:.6f}" for v in pts)
                lines.append(f"{cls_id} {coords}")
            elif len(values) == 8:
                coords = " ".join(f"{v:.6f}" for v in values)
                lines.append(f"{cls_id} {coords}")

    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    with open(dst_path, "w") as f:
        f.write("\n".join(lines) + "\n" if lines else "")
    return len(lines)


def estimate_crosswalk_angle(img_path, bbox_norm, canny_low=50, canny_high=150,
                             hough_thresh=40, min_lines=3):
    """通过 Canny + HoughLines 估算斑马线条纹方向，返回旋转角度（度）。
    若条纹不够明显则返回 0。
    """
    img = cv2.imread(img_path)
    if img is None:
        return 0.0

    h, w = img.shape[:2]
    cx, cy, bw, bh = bbox_norm
    x1 = max(int((cx - bw / 2) * w), 0)
    y1 = max(int((cy - bh / 2) * h), 0)
    x2 = min(int((cx + bw / 2) * w), w)
    y2 = min(int((cy + bh / 2) * h), h)

    roi = img[y1:y2, x1:x2]
    if roi.size == 0:
        return 0.0

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, canny_low, canny_high)
    lines = cv2.HoughLines(edges, 1, np.pi / 180, hough_thresh)

    if lines is None or len(lines) < min_lines:
        return 0.0

    angles = []
    for line in lines:
        theta = line[0][1]
        deg = math.degrees(theta) - 90
        angles.append(deg)

    median_angle = float(np.median(angles))
    if abs(median_angle) < 2.0:
        return 0.0
    return median_angle


# ============================================================
# 数据集管理
# ============================================================

def create_dataset_yaml(data_dir, output_path, classes):
    """生成 OBB 数据集 YAML"""
    test_dir = os.path.join(data_dir, "test", "images")

    content = f"path: {os.path.abspath(data_dir)}\n"
    content += "train: train/images\n"
    content += "val: val/images\n"
    if os.path.isdir(test_dir) and _list_images(test_dir):
        content += "test: test/images\n"
    content += f"\nnc: {len(classes)}\n"
    content += f"names: {classes}\n"

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"OBB 数据集配置已生成: {output_path}")


def create_sample_structure(data_dir):
    for d in ("train/images", "train/labels",
              "val/images", "val/labels",
              "test/images", "test/labels"):
        os.makedirs(os.path.join(data_dir, d), exist_ok=True)

    print(f"OBB 数据集目录已创建: {data_dir}")
    print("请按以下结构放置数据:")
    print(f"  {data_dir}/")
    print("  ├── train/")
    print("  │   ├── images/   <- 训练图片 (.jpg/.png)")
    print("  │   └── labels/   <- OBB 标注 (.txt)")
    print("  ├── val/")
    print("  │   ├── images/")
    print("  │   └── labels/")
    print("  └── test/  (可选)")
    print("      ├── images/")
    print("      └── labels/")
    print()
    print("OBB 标注格式 (每行):")
    print("  class_id x1 y1 x2 y2 x3 y3 x4 y4  (归一化 0~1, 四个顶点)")
    print("  示例: 0 0.10 0.62 0.69 0.62 0.69 0.74 0.10 0.74")


def resplit_dataset(data_dir, output_dir=None,
                    train_ratio=0.7, val_ratio=0.2, test_ratio=0.1,
                    seed=42):
    """重新划分 OBB 数据集"""
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6

    if output_dir is None:
        output_dir = data_dir

    pairs = _collect_all_pairs(data_dir)
    total = len(pairs)
    if total == 0:
        print(f"未找到图片: {os.path.abspath(data_dir)}")
        return False

    random.seed(seed)
    random.shuffle(pairs)

    n_train = int(total * train_ratio)
    n_val = int(total * val_ratio)
    split_map = {
        "train": pairs[:n_train],
        "val": pairs[n_train:n_train + n_val],
        "test": pairs[n_train + n_val:],
    }

    for split in ("train", "val", "test"):
        for sub in ("images", "labels"):
            os.makedirs(os.path.join(output_dir, split, sub), exist_ok=True)

    use_copy = os.path.abspath(data_dir) != os.path.abspath(output_dir)
    transfer = shutil.copy2 if use_copy else shutil.move

    for split, split_pairs in split_map.items():
        dst_img = os.path.join(output_dir, split, "images")
        dst_lbl = os.path.join(output_dir, split, "labels")
        for img_path, lbl_path in split_pairs:
            dst_i = os.path.join(dst_img, Path(img_path).name)
            if os.path.abspath(img_path) != os.path.abspath(dst_i):
                transfer(img_path, dst_i)
            if lbl_path:
                dst_l = os.path.join(dst_lbl, Path(lbl_path).name)
                if os.path.abspath(lbl_path) != os.path.abspath(dst_l):
                    transfer(lbl_path, dst_l)

    for cache in Path(output_dir).rglob("*.cache"):
        cache.unlink()

    print(f"\n数据集划分完成 (seed={seed}):")
    print(f"  总计:  {total} 张")
    print(f"  train: {len(split_map['train'])} ({train_ratio:.0%})")
    print(f"  val:   {len(split_map['val'])} ({val_ratio:.0%})")
    print(f"  test:  {len(split_map['test'])} ({test_ratio:.0%})")
    return True


# ============================================================
# HBB → OBB 批量转换
# ============================================================

def convert_hbb_to_obb(src_dir, dst_dir, classes, estimate_angle=False, seed=42):
    """将 HBB 格式数据集转换为 OBB 格式。

    estimate_angle=True 时会读取图片用边缘检测估算斑马线旋转角度。
    """
    pairs = _collect_all_pairs(src_dir)
    if not pairs:
        print(f"源目录无数据: {os.path.abspath(src_dir)}")
        return False

    for split in ("train", "val", "test"):
        for sub in ("images", "labels"):
            os.makedirs(os.path.join(dst_dir, split, sub), exist_ok=True)

    labeled = [(img, lbl) for img, lbl in pairs if lbl is not None]
    random.seed(seed)
    random.shuffle(labeled)

    n = len(labeled)
    n_train = int(n * 0.7)
    n_val = int(n * 0.2)
    assignments = {
        "train": labeled[:n_train],
        "val": labeled[n_train:n_train + n_val],
        "test": labeled[n_train + n_val:],
    }

    total_labels = 0
    for split, split_pairs in assignments.items():
        for img_path, lbl_path in split_pairs:
            img_name = Path(img_path).name
            lbl_name = Path(lbl_path).stem + ".txt"

            shutil.copy2(img_path, os.path.join(dst_dir, split, "images", img_name))

            angle = 0.0
            if estimate_angle:
                with open(lbl_path, "r") as f:
                    first_line = f.readline().strip().split()
                if len(first_line) >= 5:
                    bbox = list(map(float, first_line[1:5]))
                    angle = estimate_crosswalk_angle(img_path, bbox)

            dst_lbl = os.path.join(dst_dir, split, "labels", lbl_name)
            count = convert_label_file(lbl_path, dst_lbl, angle)
            total_labels += count

    yaml_path = os.path.join(dst_dir, "dataset.yaml")
    create_dataset_yaml(dst_dir, yaml_path, classes)

    print(f"\nHBB → OBB 转换完成:")
    print(f"  源目录: {os.path.abspath(src_dir)}")
    print(f"  输出:   {os.path.abspath(dst_dir)}")
    print(f"  图片:   {n} 张")
    print(f"  标注:   {total_labels} 个目标")
    print(f"  角度估算: {'开启' if estimate_angle else '关闭 (水平框→无旋转OBB)'}")
    return True


# ============================================================
# 训练
# ============================================================

def _apply_crosswalknet_defaults(args):
    """Apply CrosswalkNet paper hyperparameters as defaults.

    Only overrides values that the user hasn't explicitly set via CLI.
    Paper: arXiv:2506.07885, Table 2 row (d).
    """
    defaults = {
        "model_size": "m",
        "epochs": 200,
        "imgsz": 1024,
        "optimizer": "AdamW",
        "lr": 0.001,
        "lrf": 0.01,
        "weight_decay": 0.001,
        "dropout": 0.05,
        "degrees": 8.0,
        "mosaic": 1.0,
        "mixup": 0.15,
        "patience": 40,
        "close_mosaic": 15,
        "angle_loss_weight": 2.5,
        "box_loss_weight": 7.5,
        "multi_scale": 0.5,
        "train_ratio": 0.82,
        "val_ratio": 0.18,
        "test_ratio": 0.0,
    }
    for key, val in defaults.items():
        if not _cli_was_explicit(key):
            setattr(args, key, val)
    return args


_explicit_args = set()


def _cli_was_explicit(name):
    return name in _explicit_args


def train(args):
    use_crosswalknet = getattr(args, "crosswalknet", False)

    if use_crosswalknet:
        args = _apply_crosswalknet_defaults(args)

    print("=" * 60)
    if use_crosswalknet:
        print("CrosswalkNet-OBB 训练 (arXiv:2506.07885)")
        print("  增强: Dual-branch SPPF + Soft-CBAM + Cosine Annealing")
    else:
        print("YOLOv8-OBB 训练 — 斑马线旋转框检测")
    print("=" * 60)

    classes = [c.strip() for c in args.classes.split(",")]
    model_name = f"yolov8{args.model_size}-obb.pt"

    print(f"类别 ({len(classes)}): {classes}")
    print(f"基础模型: {model_name}")
    print(f"轮次: {args.epochs}")
    print(f"批量: {args.batch}")
    print(f"图像尺寸: {args.imgsz}")
    print(f"设备: {args.device}")
    print(f"Weight decay: {args.weight_decay}")
    print(f"Dropout: {args.dropout}")
    if use_crosswalknet:
        print(f"旋转增强: ±{args.degrees}°  (论文推荐 ±8°)")
        print(f"角度损失权重: {args.angle_loss_weight}")
        print(f"多尺度训练: {'开启' if args.multi_scale > 0 else '关闭'}")
        if hasattr(args, 'p2_head') and args.p2_head:
            print(f"P2 小目标检测头: 开启")

    data_yaml = os.path.join(args.data_dir, "dataset.yaml")
    if not os.path.exists(data_yaml) or args.regenerate_yaml:
        create_dataset_yaml(args.data_dir, data_yaml, classes)

    all_pairs = _collect_all_pairs(args.data_dir)
    if not all_pairs:
        print(f"\n数据集为空，请先准备数据或执行转换:")
        print("  python train_yolov8_obb.py convert --src_dir <HBB数据> --dst_dir <OBB数据>")
        return

    val_dir = os.path.join(args.data_dir, "val", "images")
    if not _list_images(val_dir):
        print(f"\n验证集为空，按 {args.train_ratio:.0%}/{args.val_ratio:.0%}/{args.test_ratio:.0%} 自动划分...")
        if not resplit_dataset(args.data_dir,
                               train_ratio=args.train_ratio,
                               val_ratio=args.val_ratio,
                               test_ratio=args.test_ratio):
            return

    train_dir = os.path.join(args.data_dir, "train", "images")
    test_dir = os.path.join(args.data_dir, "test", "images")
    print(f"\n数据集统计:")
    print(f"  train: {len(_list_images(train_dir))} 张")
    print(f"  val:   {len(_list_images(val_dir))} 张")
    if os.path.isdir(test_dir):
        print(f"  test:  {len(_list_images(test_dir))} 张")

    # --- 构建模型 ---
    use_p2 = getattr(args, "p2_head", False)
    if use_crosswalknet and not args.weights:
        from modules.crosswalknet import build_crosswalknet
        model = build_crosswalknet(
            model_size=args.model_size,
            pretrained=True,
            p2_head=use_p2,
        )
    elif use_p2 and not args.weights:
        from modules.crosswalknet import add_p2_head
        model_name_pt = f"yolov8{args.model_size}-obb.pt"
        model = YOLO(model_name_pt)
        model = add_p2_head(model)
    elif args.weights:
        if not os.path.exists(args.weights):
            print(f"权重文件不存在: {args.weights}")
            return
        print(f"加载自定义权重: {args.weights}")
        model = YOLO(args.weights)
    else:
        print(f"加载预训练模型: {model_name}")
        model = YOLO(model_name)

    train_args = {
        "data": data_yaml,
        "epochs": args.epochs,
        "batch": args.batch,
        "imgsz": args.imgsz,
        "device": args.device,
        "workers": args.workers,
        "patience": args.patience,
        "save": True,
        "save_period": args.save_period,
        "project": args.project,
        "name": args.name or f"{'cwnet' if use_crosswalknet else 'obb'}_{datetime.now():%Y%m%d_%H%M%S}",
        "exist_ok": args.exist_ok,
        "pretrained": True,
        "optimizer": args.optimizer,
        "lr0": args.lr,
        "lrf": args.lrf,
        "cos_lr": True,
        "warmup_epochs": args.warmup_epochs,
        "weight_decay": args.weight_decay,
        "dropout": args.dropout,
        "degrees": args.degrees,
        "translate": 0.1,
        "scale": 0.5,
        "shear": args.shear,
        "perspective": 0.0001,
        "fliplr": 0.5,
        "flipud": 0.0,
        "hsv_h": 0.015,
        "hsv_s": 0.7,
        "hsv_v": 0.4,
        "mosaic": args.mosaic,
        "mixup": args.mixup,
        "close_mosaic": args.close_mosaic,
        "augment": True,
        "box": args.box_loss_weight,
        "angle": args.angle_loss_weight,
        "multi_scale": args.multi_scale,
    }

    if args.resume:
        train_args["resume"] = True

    print(f"\n开始训练...")
    results = model.train(**train_args)

    print("\n" + "=" * 60)
    print("训练完成!")
    print(f"最佳模型: {model.trainer.best}")
    print("=" * 60)
    return model


# ============================================================
# 验证
# ============================================================

def validate(args):
    print("=" * 60)
    print("YOLOv8-OBB 验证")
    print("=" * 60)

    if not os.path.exists(args.weights):
        print(f"权重文件不存在: {args.weights}")
        return

    model = YOLO(args.weights)
    data_yaml = os.path.join(args.data_dir, "dataset.yaml")
    if not os.path.exists(data_yaml):
        print(f"数据集配置不存在: {data_yaml}")
        return

    results = model.val(
        data=data_yaml,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        split=args.split,
    )

    print(f"\n{'='*40}")
    print(f"mAP50:    {results.box.map50:.4f}")
    print(f"mAP50-95: {results.box.map:.4f}")
    print(f"{'='*40}")


# ============================================================
# 导出
# ============================================================

def export_model(args):
    print("=" * 60)
    print("YOLOv8-OBB 导出")
    print("=" * 60)

    if not os.path.exists(args.weights):
        print(f"权重文件不存在: {args.weights}")
        return

    model = YOLO(args.weights)
    export_args = {
        "format": args.format,
        "imgsz": args.imgsz,
        "half": args.half,
        "simplify": True,
    }

    if args.format == "onnx":
        export_args["dynamic"] = args.dynamic
        export_args["opset"] = 12
    elif args.format == "openvino":
        export_args["dynamic"] = False

    path = model.export(**export_args)
    print(f"\n导出完成: {path}")


# ============================================================
# 推理
# ============================================================

def predict(args):
    print("=" * 60)
    print("YOLOv8-OBB 推理测试")
    print("=" * 60)

    if not os.path.exists(args.weights):
        print(f"权重文件不存在: {args.weights}")
        return

    model = YOLO(args.weights)
    results = model.predict(
        source=args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        save=True,
        save_txt=args.save_txt,
        project=args.project,
        name="obb_predict",
        exist_ok=True,
    )

    for r in results:
        obb = r.obb
        if obb is None:
            print(f"图片: {r.path} -> 无 OBB 检测结果")
            continue

        print(f"图片: {r.path} -> 检测到 {len(obb)} 个旋转目标")
        for i in range(len(obb)):
            cls_id = int(obb.cls[i])
            conf = float(obb.conf[i])
            name = r.names[cls_id]
            xywhr = obb.xywhr[i].cpu().numpy()
            print(f"  {name}: conf={conf:.2f}  "
                  f"cx={xywhr[0]:.1f} cy={xywhr[1]:.1f} "
                  f"w={xywhr[2]:.1f} h={xywhr[3]:.1f} "
                  f"angle={math.degrees(xywhr[4]):.1f}°")


# ============================================================
# CLI
# ============================================================

def build_parser():
    parser = argparse.ArgumentParser(
        description="YOLOv8-OBB 训练工具 — 斑马线旋转框检测",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", help="子命令")

    # ---- init ----
    p = sub.add_parser("init", help="初始化 OBB 数据集目录")
    p.add_argument("--data_dir", default="obb_dataset")
    p.add_argument("--classes", default="crosswalk,guide_arrows")

    # ---- convert ----
    p = sub.add_parser("convert", help="将 HBB 数据集转换为 OBB 格式")
    p.add_argument("--src_dir", required=True,
                   help="源 HBB 数据集目录 (YOLO格式 cx,cy,w,h)")
    p.add_argument("--dst_dir", default="obb_dataset",
                   help="输出 OBB 数据集目录")
    p.add_argument("--classes", default="crosswalk,guide_arrows")
    p.add_argument("--estimate_angle", action="store_true",
                   help="启用 Canny+Hough 自动估算斑马线旋转角度")
    p.add_argument("--seed", type=int, default=42)

    # ---- split ----
    p = sub.add_parser("split", help="重新划分 OBB 数据集")
    p.add_argument("--data_dir", default="obb_dataset")
    p.add_argument("--output_dir", default=None)
    p.add_argument("--train_ratio", type=float, default=0.7)
    p.add_argument("--val_ratio", type=float, default=0.2)
    p.add_argument("--test_ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)

    # ---- train ----
    p = sub.add_parser("train", help="训练 OBB 模型")
    p.add_argument("--data_dir", default="obb_dataset")
    p.add_argument("--classes", default="crosswalk,guide_arrows")
    p.add_argument("--crosswalknet", action="store_true",
                   help="启用 CrosswalkNet 增强架构 "
                        "(Dual-branch SPPF + Soft-CBAM, arXiv:2506.07885)")
    p.add_argument("--model_size", default="n", choices=["n", "s", "m", "l", "x"],
                   help="模型规模: n(nano) s(small) m(medium) l(large) x(xlarge). "
                        "CrosswalkNet 模式下默认 l")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--imgsz", type=int, default=1024,
                   help="输入图像尺寸 (OBB 推荐 1024)")
    p.add_argument("--device", default="0", help="设备: 0/1/cpu/mps")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--patience", type=int, default=50,
                   help="早停等待轮次")
    p.add_argument("--save_period", type=int, default=10)
    p.add_argument("--optimizer", default="AdamW",
                   choices=["SGD", "Adam", "AdamW", "auto"])
    p.add_argument("--lr", type=float, default=0.001, help="初始学习率")
    p.add_argument("--lrf", type=float, default=0.01, help="最终学习率比例")
    p.add_argument("--weight_decay", type=float, default=0.001)
    p.add_argument("--warmup_epochs", type=float, default=3.0)
    p.add_argument("--dropout", type=float, default=0.05,
                   help="Dropout 正则化 (0.0=关闭, 0.05=轻度, 0.1=中度)")
    p.add_argument("--degrees", type=float, default=180.0,
                   help="旋转增强角度范围 (CrosswalkNet 默认 ±8°, 普通 OBB 默认 180°)")
    p.add_argument("--shear", type=float, default=0.0)
    p.add_argument("--mosaic", type=float, default=1.0,
                   help="Mosaic 增强概率")
    p.add_argument("--mixup", type=float, default=0.1)
    p.add_argument("--close_mosaic", type=int, default=10,
                   help="最后 N 轮关闭 Mosaic")
    p.add_argument("--box_loss_weight", type=float, default=7.5,
                   help="box 损失权重")
    p.add_argument("--angle_loss_weight", type=float, default=1.0,
                   help="angle 损失权重 (CrosswalkNet 推荐 2.5)")
    p.add_argument("--multi_scale", type=float, default=0.0,
                   help="多尺度训练 (0=关闭, 0.5=推荐)")
    p.add_argument("--project", default="runs/obb")
    p.add_argument("--name", default=None)
    p.add_argument("--exist_ok", action="store_true")
    p.add_argument("--weights", default=None,
                   help="自定义预训练权重 (如之前训练的 best.pt)")
    p.add_argument("--resume", action="store_true", help="恢复训练")
    p.add_argument("--p2_head", action="store_true",
                   help="添加 P2 小目标检测头 (提升小斑马线检测)")
    p.add_argument("--regenerate_yaml", action="store_true")
    p.add_argument("--train_ratio", type=float, default=0.7)
    p.add_argument("--val_ratio", type=float, default=0.2)
    p.add_argument("--test_ratio", type=float, default=0.1)

    # ---- val ----
    p = sub.add_parser("val", help="验证 OBB 模型")
    p.add_argument("--weights", required=True)
    p.add_argument("--data_dir", default="obb_dataset")
    p.add_argument("--imgsz", type=int, default=1024)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="0")
    p.add_argument("--split", default="val", choices=["val", "test"])

    # ---- export ----
    p = sub.add_parser("export", help="导出 OBB 模型")
    p.add_argument("--weights", required=True)
    p.add_argument("--format", default="onnx",
                   choices=["onnx", "torchscript", "openvino", "engine",
                            "coreml", "tflite"])
    p.add_argument("--imgsz", type=int, default=1024)
    p.add_argument("--half", action="store_true", help="FP16 量化")
    p.add_argument("--dynamic", action="store_true", help="动态 batch (ONNX)")

    # ---- predict ----
    p = sub.add_parser("predict", help="OBB 推理测试")
    p.add_argument("--weights", required=True)
    p.add_argument("--source", required=True, help="图片/视频/目录")
    p.add_argument("--imgsz", type=int, default=1024)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.45)
    p.add_argument("--device", default="0")
    p.add_argument("--save_txt", action="store_true")
    p.add_argument("--project", default="runs/obb")

    return parser


def _detect_explicit_args(parser, argv):
    """Detect which arguments the user explicitly passed on the command line."""
    explicit = set()
    for token in argv:
        if token.startswith("--"):
            name = token.lstrip("-").split("=")[0].replace("-", "_")
            explicit.add(name)
    return explicit


def main():
    global _explicit_args
    parser = build_parser()
    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return

    if args.command == "train":
        _explicit_args = _detect_explicit_args(parser, sys.argv[1:])

    handlers = {
        "init": lambda: (
            create_sample_structure(args.data_dir),
            create_dataset_yaml(
                args.data_dir,
                os.path.join(args.data_dir, "dataset.yaml"),
                [c.strip() for c in args.classes.split(",")],
            ),
        ),
        "convert": lambda: convert_hbb_to_obb(
            args.src_dir, args.dst_dir,
            [c.strip() for c in args.classes.split(",")],
            estimate_angle=args.estimate_angle,
            seed=args.seed,
        ),
        "split": lambda: resplit_dataset(
            args.data_dir,
            output_dir=args.output_dir,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
        ),
        "train": lambda: train(args),
        "val": lambda: validate(args),
        "export": lambda: export_model(args),
        "predict": lambda: predict(args),
    }

    handlers[args.command]()


if __name__ == "__main__":
    main()
