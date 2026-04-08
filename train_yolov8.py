"""
YOLOv8 训练脚本 - 无人机斑马线违停检测
支持: 训练 / 验证 / 导出 / 推理测试
"""

import argparse
import os
import sys
import random
import shutil
from pathlib import Path
from datetime import datetime

try:
    from ultralytics import YOLO
except ImportError:
    print("请先安装 ultralytics: pip install ultralytics")
    sys.exit(1)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _list_images(directory):
    """列出目录下所有图片文件"""
    if not os.path.isdir(directory):
        return []
    return [f for f in os.listdir(directory)
            if Path(f).suffix.lower() in IMAGE_EXTS]


def _collect_all_images(data_dir):
    """收集 data_dir 下所有图片+标注，兼容两种目录结构：
    1) 扁平结构: data_dir/images/ + data_dir/labels/
    2) 已拆分结构: data_dir/{train,val,test}/images/ + labels/
    返回 [(img_path, lbl_path_or_None), ...]
    """
    all_pairs = []

    # 尝试扁平结构: data_dir/images/
    flat_img = os.path.join(data_dir, "images")
    flat_lbl = os.path.join(data_dir, "labels")
    if _list_images(flat_img):
        for img_name in _list_images(flat_img):
            img_path = os.path.join(flat_img, img_name)
            lbl_name = Path(img_name).stem + ".txt"
            lbl_path = os.path.join(flat_lbl, lbl_name)
            if not os.path.exists(lbl_path):
                lbl_path = None
            all_pairs.append((img_path, lbl_path))

    # 尝试已拆分结构: data_dir/{train,val,test}/images/
    for split in ["train", "val", "test"]:
        img_dir = os.path.join(data_dir, split, "images")
        lbl_dir = os.path.join(data_dir, split, "labels")
        for img_name in _list_images(img_dir):
            img_path = os.path.join(img_dir, img_name)
            lbl_name = Path(img_name).stem + ".txt"
            lbl_path = os.path.join(lbl_dir, lbl_name)
            if not os.path.exists(lbl_path):
                lbl_path = None
            all_pairs.append((img_path, lbl_path))

    return all_pairs


def resplit_dataset(data_dir, output_dir=None, train_ratio=0.6, val_ratio=0.2,
                    test_ratio=0.2, seed=42):
    """将所有图片重新按比例划分到 train/val/test。
    data_dir:   源数据目录（扁平或已拆分均可）
    output_dir: 输出目录，默认与 data_dir 相同
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        f"比例之和必须为 1.0，当前: {train_ratio + val_ratio + test_ratio}"

    if output_dir is None:
        output_dir = data_dir

    all_pairs = _collect_all_images(data_dir)
    total = len(all_pairs)
    if total == 0:
        print(f"未找到任何图片，无法拆分")
        print(f"  搜索路径: {os.path.abspath(data_dir)}")
        print(f"  期望结构: <data_dir>/images/*.jpg  或  <data_dir>/train/images/*.jpg")
        return False

    random.seed(seed)
    random.shuffle(all_pairs)

    n_train = int(total * train_ratio)
    n_val = int(total * val_ratio)

    split_map = {
        "train": all_pairs[:n_train],
        "val": all_pairs[n_train:n_train + n_val],
        "test": all_pairs[n_train + n_val:],
    }

    # 创建输出目录
    for split in ["train", "val", "test"]:
        for sub in ["images", "labels"]:
            os.makedirs(os.path.join(output_dir, split, sub), exist_ok=True)

    # 分发文件（move 如果同目录树，copy+delete 如果跨目录）
    use_copy = (os.path.abspath(data_dir) != os.path.abspath(output_dir))
    transfer = shutil.copy2 if use_copy else shutil.move

    for split, pairs in split_map.items():
        dst_img_dir = os.path.join(output_dir, split, "images")
        dst_lbl_dir = os.path.join(output_dir, split, "labels")
        for img_path, lbl_path in pairs:
            dst_img = os.path.join(dst_img_dir, Path(img_path).name)
            if os.path.abspath(img_path) != os.path.abspath(dst_img):
                transfer(img_path, dst_img)
            if lbl_path:
                dst_lbl = os.path.join(dst_lbl_dir, Path(lbl_path).name)
                if os.path.abspath(lbl_path) != os.path.abspath(dst_lbl):
                    transfer(lbl_path, dst_lbl)

    # 如果是 copy 模式（源 != 输出），不删源文件；如果是 move 且扁平结构，清理空的源目录
    if not use_copy:
        for sub in ["images", "labels"]:
            flat_dir = os.path.join(data_dir, sub)
            if os.path.isdir(flat_dir) and not os.listdir(flat_dir):
                os.rmdir(flat_dir)

    # 清除旧缓存
    for cache_file in Path(output_dir).rglob("*.cache"):
        cache_file.unlink()

    print(f"\n数据集划分完成 (seed={seed}):")
    print(f"  来源:  {os.path.abspath(data_dir)}")
    if use_copy:
        print(f"  输出:  {os.path.abspath(output_dir)}")
    print(f"  总计:  {total} 张")
    print(f"  train: {len(split_map['train'])} 张 ({train_ratio:.0%})")
    print(f"  val:   {len(split_map['val'])} 张 ({val_ratio:.0%})")
    print(f"  test:  {len(split_map['test'])} 张 ({test_ratio:.0%})")
    return True


def create_dataset_yaml(data_dir, output_path, classes):
    """生成数据集 YAML 配置文件"""
    train_dir = os.path.join(data_dir, "train", "images")
    val_dir = os.path.join(data_dir, "val", "images")
    test_dir = os.path.join(data_dir, "test", "images")

    yaml_content = f"path: {os.path.abspath(data_dir)}\n"
    yaml_content += f"train: train/images\n"
    yaml_content += f"val: val/images\n"
    if os.path.isdir(test_dir) and _list_images(test_dir):
        yaml_content += f"test: test/images\n"
    yaml_content += f"\nnc: {len(classes)}\n"
    yaml_content += f"names: {classes}\n"

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(yaml_content)

    print(f"数据集配置已生成: {output_path}")
    return output_path


def create_sample_structure(data_dir):
    """创建示例数据集目录结构"""
    dirs = [
        "train/images", "train/labels",
        "val/images", "val/labels",
        "test/images", "test/labels",
    ]
    for d in dirs:
        os.makedirs(os.path.join(data_dir, d), exist_ok=True)

    print(f"数据集目录结构已创建: {data_dir}")
    print("请按以下结构放置数据:")
    print(f"  {data_dir}/")
    print("  ├── train/")
    print("  │   ├── images/   <- 训练图片 (.jpg/.png)")
    print("  │   └── labels/   <- YOLO格式标注 (.txt)")
    print("  ├── val/")
    print("  │   ├── images/   <- 验证图片")
    print("  │   └── labels/   <- 验证标注")
    print("  └── test/")
    print("      ├── images/   <- 测试图片 (可选)")
    print("      └── labels/   <- 测试标注 (可选)")
    print()
    print("标注格式 (每行): class_id cx cy w h  (归一化 0~1)")
    print("示例: 0 0.512 0.634 0.15 0.22")


def train(args):
    """训练模型"""
    print("=" * 60)
    print("YOLOv8 训练")
    print("=" * 60)

    classes = [c.strip() for c in args.classes.split(",")]
    print(f"类别 ({len(classes)}): {classes}")
    print(f"模型: yolov8{args.model_size}.pt")
    print(f"轮次: {args.epochs}")
    print(f"批量: {args.batch}")
    print(f"图像尺寸: {args.imgsz}")
    print(f"设备: {args.device}")

    # 生成数据集 YAML
    data_yaml = os.path.join(args.data_dir, "dataset.yaml")
    if not os.path.exists(data_yaml) or args.regenerate_yaml:
        create_dataset_yaml(args.data_dir, data_yaml, classes)

    # 检查数据集中是否有图片（汇总 train/val/test）
    all_pairs = _collect_all_images(args.data_dir)
    if not all_pairs:
        print(f"\n数据集中无图片，请先准备数据:")
        print("  python train_yolov8.py init --data_dir <目录>")
        return

    # 检查 val 是否为空，为空则自动按 60/20/20 重新划分
    val_img_dir = os.path.join(args.data_dir, "val", "images")
    if not _list_images(val_img_dir):
        print(f"\n验证集 val/images 为空，按 {args.train_ratio:.0%}/"
              f"{args.val_ratio:.0%}/{args.test_ratio:.0%} 自动划分...")
        if not resplit_dataset(args.data_dir,
                               train_ratio=args.train_ratio,
                               val_ratio=args.val_ratio,
                               test_ratio=args.test_ratio):
            print("自动划分失败，请手动准备数据集")
            return

    train_img_dir = os.path.join(args.data_dir, "train", "images")
    test_img_dir = os.path.join(args.data_dir, "test", "images")
    print(f"\n数据集统计:")
    print(f"  train: {len(_list_images(train_img_dir))} 张")
    print(f"  val:   {len(_list_images(val_img_dir))} 张")
    if os.path.isdir(test_img_dir):
        print(f"  test:  {len(_list_images(test_img_dir))} 张")

    # 加载模型：优先使用指定权重，否则使用官方预训练
    if args.weights:
        if not os.path.exists(args.weights):
            print(f"权重文件不存在: {args.weights}")
            return
        print(f"加载权重: {args.weights}")
        model = YOLO(args.weights)
    else:
        model = YOLO(f"yolov8{args.model_size}.pt")

    # 训练参数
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
        "name": args.name or f"train_{datetime.now():%Y%m%d_%H%M%S}",
        "exist_ok": args.exist_ok,
        "pretrained": True,
        "optimizer": args.optimizer,
        "lr0": args.lr,
        "cos_lr": True,
        "augment": True,
        "hsv_h": 0.015,
        "hsv_s": 0.7,
        "hsv_v": 0.4,
        "degrees": 10.0,
        "translate": 0.1,
        "scale": 0.5,
        "fliplr": 0.5,
        "mosaic": 1.0,
        "mixup": 0.1,
    }

    if args.resume:
        train_args["resume"] = True

    results = model.train(**train_args)
    print("\n训练完成!")
    print(f"最佳模型: {model.trainer.best}")
    return model


def validate(args):
    """验证模型"""
    print("=" * 60)
    print("YOLOv8 验证")
    print("=" * 60)

    if not os.path.exists(args.weights):
        print(f"权重文件不存在: {args.weights}")
        return

    model = YOLO(args.weights)
    results = model.val(
        data=os.path.join(args.data_dir, "dataset.yaml"),
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        split=args.split,
    )

    print(f"\nmAP50:    {results.box.map50:.4f}")
    print(f"mAP50-95: {results.box.map:.4f}")


def export_model(args):
    """导出模型"""
    print("=" * 60)
    print("YOLOv8 导出")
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

    if args.format == "openvino":
        export_args["dynamic"] = False
    elif args.format == "onnx":
        export_args["dynamic"] = args.dynamic
        export_args["opset"] = 12

    path = model.export(**export_args)
    print(f"\n导出完成: {path}")


def predict(args):
    """推理测试"""
    print("=" * 60)
    print("YOLOv8 推理测试")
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
        name="predict",
        exist_ok=True,
    )

    for r in results:
        boxes = r.boxes
        print(f"图片: {r.path} -> 检测到 {len(boxes)} 个目标")
        for box in boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            name = r.names[cls]
            print(f"  {name}: {conf:.2f}")


def build_parser():
    parser = argparse.ArgumentParser(description="YOLOv8 训练工具 - 无人机违停检测")
    subparsers = parser.add_subparsers(dest="command", help="子命令")

    # ---- init ----
    p_init = subparsers.add_parser("init", help="初始化数据集目录结构")
    p_init.add_argument("--data_dir", type=str, default="dataset", help="数据集根目录")
    p_init.add_argument("--classes", type=str,
                        default="crosswalk,guide_arrows",
                        help="逗号分隔的类别名称")

    # ---- train ----
    p_train = subparsers.add_parser("train", help="训练模型")
    p_train.add_argument("--data_dir", type=str, default="dataset", help="数据集根目录")
    p_train.add_argument("--classes", type=str,
                         default="crosswalk,guide_arrows",
                         help="逗号分隔的类别名称")
    p_train.add_argument("--model_size", type=str, default="n",
                         choices=["n", "s", "m", "l", "x"],
                         help="模型规模: n(最快) s m l x(最精)")
    p_train.add_argument("--epochs", type=int, default=100)
    p_train.add_argument("--batch", type=int, default=16)
    p_train.add_argument("--imgsz", type=int, default=640)
    p_train.add_argument("--device", type=str, default="0",
                         help="设备: 0/1/cpu/mps")
    p_train.add_argument("--workers", type=int, default=8)
    p_train.add_argument("--patience", type=int, default=30,
                         help="早停等待轮次")
    p_train.add_argument("--save_period", type=int, default=10,
                         help="每N轮保存一次checkpoint")
    p_train.add_argument("--optimizer", type=str, default="auto",
                         choices=["SGD", "Adam", "AdamW", "auto"])
    p_train.add_argument("--lr", type=float, default=0.01, help="初始学习率")
    p_train.add_argument("--project", type=str, default="runs/detect")
    p_train.add_argument("--name", type=str, default=None)
    p_train.add_argument("--exist_ok", action="store_true")
    p_train.add_argument("--weights", type=str, default=None,
                         help="预训练权重路径 (如上次训练的best.pt)，不指定则使用官方预训练")
    p_train.add_argument("--resume", action="store_true", help="从上次中断处恢复训练")
    p_train.add_argument("--regenerate_yaml", action="store_true",
                         help="重新生成 dataset.yaml")
    p_train.add_argument("--train_ratio", type=float, default=0.6,
                         help="训练集比例 (默认0.6)")
    p_train.add_argument("--val_ratio", type=float, default=0.2,
                         help="验证集比例 (默认0.2)")
    p_train.add_argument("--test_ratio", type=float, default=0.2,
                         help="测试集比例 (默认0.2)")

    # ---- split ----
    p_split = subparsers.add_parser("split", help="重新划分数据集 (train/val/test)")
    p_split.add_argument("--data_dir", type=str, default="dataset",
                         help="源数据目录 (扁平 images/labels 或已拆分结构均可)")
    p_split.add_argument("--output_dir", type=str, default=None,
                         help="输出目录 (默认与 data_dir 相同)")
    p_split.add_argument("--train_ratio", type=float, default=0.6,
                         help="训练集比例 (默认0.6)")
    p_split.add_argument("--val_ratio", type=float, default=0.2,
                         help="验证集比例 (默认0.2)")
    p_split.add_argument("--test_ratio", type=float, default=0.2,
                         help="测试集比例 (默认0.2)")
    p_split.add_argument("--seed", type=int, default=42, help="随机种子")

    # ---- val ----
    p_val = subparsers.add_parser("val", help="验证模型")
    p_val.add_argument("--weights", type=str, required=True, help="模型权重路径")
    p_val.add_argument("--data_dir", type=str, default="dataset")
    p_val.add_argument("--imgsz", type=int, default=640)
    p_val.add_argument("--batch", type=int, default=16)
    p_val.add_argument("--device", type=str, default="0")
    p_val.add_argument("--split", type=str, default="val",
                       choices=["val", "test"])

    # ---- export ----
    p_export = subparsers.add_parser("export", help="导出模型")
    p_export.add_argument("--weights", type=str, required=True)
    p_export.add_argument("--format", type=str, default="onnx",
                          choices=["onnx", "torchscript", "openvino",
                                   "engine", "coreml", "tflite"],
                          help="导出格式")
    p_export.add_argument("--imgsz", type=int, default=640)
    p_export.add_argument("--half", action="store_true", help="FP16量化")
    p_export.add_argument("--dynamic", action="store_true", help="动态batch (ONNX)")

    # ---- predict ----
    p_pred = subparsers.add_parser("predict", help="推理测试")
    p_pred.add_argument("--weights", type=str, required=True)
    p_pred.add_argument("--source", type=str, required=True,
                        help="图片/视频/目录路径")
    p_pred.add_argument("--imgsz", type=int, default=640)
    p_pred.add_argument("--conf", type=float, default=0.25)
    p_pred.add_argument("--iou", type=float, default=0.45)
    p_pred.add_argument("--device", type=str, default="0")
    p_pred.add_argument("--save_txt", action="store_true")
    p_pred.add_argument("--project", type=str, default="runs/detect")

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return

    commands = {
        "init": lambda: (
            create_sample_structure(args.data_dir),
            create_dataset_yaml(
                args.data_dir,
                os.path.join(args.data_dir, "dataset.yaml"),
                [c.strip() for c in args.classes.split(",")],
            ),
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

    commands[args.command]()


if __name__ == "__main__":
    main()
