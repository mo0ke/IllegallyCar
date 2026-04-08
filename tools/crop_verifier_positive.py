"""
从 YOLO OBB 检测数据集裁切「正样本」小图，供二阶段分类器训练（ImageFolder: positive/negative）。

默认读取项目内 obb_dataset_new：train -> data/crosswalk_verifier/train/positive，
valid -> data/crosswalk_verifier/val/positive。

用法:
  python tools/crop_verifier_positive.py
  python tools/crop_verifier_positive.py --src obb_dataset_new --out data/crosswalk_verifier --padding 0.15
"""

from __future__ import annotations

import argparse
import os
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def _find_label_for_image(img_path: Path, labels_dir: Path) -> Path | None:
    stem = img_path.stem
    for ext in (".txt",):
        p = labels_dir / f"{stem}{ext}"
        if p.is_file():
            return p
    return None


def _parse_line(parts: list[str]) -> tuple[int, np.ndarray] | None:
    if len(parts) < 2:
        return None
    try:
        cls_id = int(float(parts[0]))
    except ValueError:
        return None
    nums = [float(x) for x in parts[1:]]
    if len(nums) == 8:
        pts = np.array(nums, dtype=np.float64).reshape(4, 2)
        return cls_id, pts
    if len(nums) == 4:
        x1, y1, x2, y2 = nums
        return cls_id, np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float64)
    return None


def _obb_to_pixel_box(pts_norm: np.ndarray, w: int, h: int) -> tuple[int, int, int, int]:
    pts = pts_norm.copy()
    pts[:, 0] = np.clip(pts[:, 0], 0.0, 1.0) * w
    pts[:, 1] = np.clip(pts[:, 1], 0.0, 1.0) * h
    x1 = int(np.floor(pts[:, 0].min()))
    y1 = int(np.floor(pts[:, 1].min()))
    x2 = int(np.ceil(pts[:, 0].max()))
    y2 = int(np.ceil(pts[:, 1].max()))
    return x1, y1, x2, y2


def _pad_box(
    x1: int, y1: int, x2: int, y2: int,
    w: int, h: int, pad_ratio: float,
) -> tuple[int, int, int, int]:
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    px = int(bw * pad_ratio)
    py = int(bh * pad_ratio)
    nx1 = max(0, x1 - px)
    ny1 = max(0, y1 - py)
    nx2 = min(w, x2 + px)
    ny2 = min(h, y2 + py)
    return nx1, ny1, nx2, ny2


def process_split(
    images_dir: Path,
    labels_dir: Path,
    out_positive: Path,
    class_ids: set[int],
    padding: float,
    min_side: int,
) -> tuple[int, int]:
    out_positive.mkdir(parents=True, exist_ok=True)
    n_crop = 0
    n_skip = 0
    if not images_dir.is_dir():
        return 0, 0

    for img_path in sorted(images_dir.iterdir()):
        if img_path.suffix.lower() not in IMAGE_EXTS:
            continue
        lab = _find_label_for_image(img_path, labels_dir)
        if lab is None:
            n_skip += 1
            continue

        im = cv2.imread(str(img_path))
        if im is None:
            n_skip += 1
            continue
        h, w = im.shape[:2]

        with open(lab, "r", encoding="utf-8") as f:
            lines = [ln.strip() for ln in f if ln.strip()]

        inst = 0
        for line in lines:
            parts = line.split()
            parsed = _parse_line(parts)
            if parsed is None:
                continue
            cls_id, pts_n = parsed
            if cls_id not in class_ids:
                continue
            x1, y1, x2, y2 = _obb_to_pixel_box(pts_n, w, h)
            if x2 <= x1 or y2 <= y1:
                continue
            x1, y1, x2, y2 = _pad_box(x1, y1, x2, y2, w, h, padding)
            if (x2 - x1) < min_side or (y2 - y1) < min_side:
                continue
            crop = im[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            name = f"{img_path.stem}_c{cls_id}_{inst}.jpg"
            out_path = out_positive / name
            inst += 1
            if cv2.imwrite(str(out_path), crop):
                n_crop += 1
            else:
                n_skip += 1
    return n_crop, n_skip


def _split_train_to_val(
    train_pos: Path,
    val_pos: Path,
    ratio: float,
    seed: int,
) -> int:
    """从 train/positive 随机移动一部分到 val/positive，返回移动数量。"""
    train_pos.mkdir(parents=True, exist_ok=True)
    val_pos.mkdir(parents=True, exist_ok=True)
    files = [p for p in train_pos.iterdir() if p.suffix.lower() in IMAGE_EXTS]
    if not files:
        return 0
    k = max(1, int(len(files) * ratio))
    rng = random.Random(seed)
    rng.shuffle(files)
    move = files[:k]
    for p in move:
        dest = val_pos / p.name
        shutil.move(str(p), str(dest))
    return len(move)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description="从 YOLO OBB 数据集裁切正样本到 verifier 目录")
    ap.add_argument(
        "--src",
        type=str,
        default=str(root / "obb_dataset_new"),
        help="含 train/images, train/labels, valid/images, valid/labels 的数据集根目录",
    )
    ap.add_argument(
        "--out",
        type=str,
        default=str(root / "data" / "crosswalk_verifier"),
        help="输出根目录（写入 train/positive 与 val/positive）",
    )
    ap.add_argument("--padding", type=float, default=0.12, help="相对宽高外扩比例")
    ap.add_argument("--min-side", type=int, default=32, help="裁切边长下限，过小则跳过")
    ap.add_argument(
        "--class-ids",
        type=str,
        default="0",
        help="视为斑马线的类别 id，逗号分隔（与 data.yaml names 一致，默认 0=crosswalk）",
    )
    ap.add_argument(
        "--split-val-ratio",
        type=float,
        default=0.15,
        help="当数据集无 valid/ 时，从已裁切的 train/positive 中按比例划到 val/positive（0 表示不划分）",
    )
    ap.add_argument("--split-seed", type=int, default=42, help="划分验证集时的随机种子")
    ap.add_argument(
        "--split-only",
        action="store_true",
        help="不裁切，仅将已有 train/positive 按比例随机移到 val/positive",
    )
    args = ap.parse_args()

    if args.split_only:
        out = Path(args.out).resolve()
        train_pos = out / "train" / "positive"
        val_pos = out / "val" / "positive"
        if args.split_val_ratio <= 0:
            print("--split-val-ratio 需 > 0", file=sys.stderr)
            sys.exit(1)
        moved = _split_train_to_val(
            train_pos, val_pos, args.split_val_ratio, args.split_seed,
        )
        print(f"已移动 {moved} 张: {train_pos} -> {val_pos} (seed={args.split_seed})")
        return

    src = Path(args.src).resolve()
    out = Path(args.out).resolve()
    class_ids = {int(x.strip()) for x in args.class_ids.split(",") if x.strip()}

    train_img = src / "train" / "images"
    train_lab = src / "train" / "labels"
    val_img = src / "valid" / "images"
    val_lab = src / "valid" / "labels"

    if not train_img.is_dir():
        print(f"错误: 未找到 {train_img}", file=sys.stderr)
        sys.exit(1)

    print(f"源: {src}")
    print(f"输出: {out}  (train/positive, val/positive)")
    print(f"类别 id: {sorted(class_ids)}  padding={args.padding}")

    c1, s1 = process_split(
        train_img, train_lab, out / "train" / "positive",
        class_ids, args.padding, args.min_side,
    )
    print(f"train: 裁切 {c1} 张, 跳过/无标签等 {s1}")

    if val_img.is_dir() and val_lab.is_dir():
        c2, s2 = process_split(
            val_img, val_lab, out / "val" / "positive",
            class_ids, args.padding, args.min_side,
        )
        print(f"val:   裁切 {c2} 张, 跳过/无标签等 {s2}")
    else:
        print("未找到 valid/images 或 valid/labels，跳过从标注直接裁 val")
        if args.split_val_ratio > 0 and c1 > 1:
            moved = _split_train_to_val(
                out / "train" / "positive",
                out / "val" / "positive",
                args.split_val_ratio,
                args.split_seed,
            )
            remain = len(list((out / "train" / "positive").glob("*")))
            print(
                f"已从 train/positive 划分 {moved} 张到 val/positive "
                f"(剩余 train {remain} 张, seed={args.split_seed})",
            )

    print("完成。请将负样本放入 train/negative 与 val/negative 后运行 train_crosswalk_verifier.py")


if __name__ == "__main__":
    main()
