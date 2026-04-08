"""
训练斑马线二阶段二分类器（真实斑马线 vs 条纹/反光/屋顶等负样本）

目录结构（ImageFolder）:
  data/crosswalk_verifier/
    train/negative/   *.jpg
    train/positive/
    val/negative/
    val/positive/

负样本：从误检视频裁切「像斑马线但不是」的图；正样本：真实斑马线检测框裁切或标注裁切。

用法:
  python tools/train_crosswalk_verifier.py --data-dir data/crosswalk_verifier --epochs 40 -o runs/cw_verify
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


def main() -> None:
    p = argparse.ArgumentParser(description="Train ResNet18 crosswalk verifier")
    p.add_argument("--data-dir", type=str, required=True, help="含 train/ 与 val/ 的根目录")
    p.add_argument("-o", "--output", type=str, default="runs/cw_verify", help="输出目录")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--device", type=str, default="0")
    p.add_argument("--image-size", type=int, default=224)
    args = p.parse_args()

    root = Path(args.data_dir)
    train_dir = root / "train"
    val_dir = root / "val"
    if not train_dir.is_dir() or not val_dir.is_dir():
        print("错误: 需要存在 {data}/train 与 {data}/val，且各自含 positive/ 与 negative/", file=sys.stderr)
        sys.exit(1)

    dev = torch.device("cuda:0" if args.device != "cpu" and torch.cuda.is_available() else "cpu")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    tf_train = transforms.Compose(
        [
            transforms.Resize((args.image_size + 32, args.image_size + 32)),
            transforms.RandomCrop(args.image_size),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.15, 0.15, 0.1, 0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    tf_val = transforms.Compose(
        [
            transforms.Resize((args.image_size, args.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    train_ds = datasets.ImageFolder(str(train_dir), transform=tf_train)
    val_ds = datasets.ImageFolder(str(val_dir), transform=tf_val)
    if len(train_ds.classes) != 2:
        print("错误: train 下应有且仅有 2 个类别文件夹（negative, positive）", file=sys.stderr)
        sys.exit(1)

    # 确保 negative=0, positive=1（字母序 negative 在前）
    class_to_idx = train_ds.class_to_idx
    print("类别映射:", class_to_idx)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=min(4, os.cpu_count() or 2),
        pin_memory=dev.type == "cuda",
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=min(4, os.cpu_count() or 2),
        pin_memory=dev.type == "cuda",
    )

    try:
        model = models.resnet18(weights="DEFAULT")
    except TypeError:
        model = models.resnet18(pretrained=True)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model = model.to(dev)

    crit = nn.CrossEntropyLoss()
    opt = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_acc = 0.0
    best_path = out / "best.pt"

    for epoch in range(args.epochs):
        model.train()
        total, correct, loss_sum = 0, 0, 0.0
        for x, y in train_loader:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            logits = model(x)
            loss = crit(logits, y)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * x.size(0)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += x.size(0)
        sched.step()

        model.eval()
        vt, vc = 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(dev), y.to(dev)
                logits = model(x)
                pred = logits.argmax(dim=1)
                vc += (pred == y).sum().item()
                vt += x.size(0)
        tr_acc = correct / max(total, 1)
        va_acc = vc / max(vt, 1)
        print(
            f"epoch {epoch+1}/{args.epochs}  train_acc={tr_acc:.4f}  val_acc={va_acc:.4f}  "
            f"loss={loss_sum/max(total,1):.4f}",
        )
        if va_acc >= best_acc:
            best_acc = va_acc
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "class_to_idx": class_to_idx,
                    "epoch": epoch,
                    "val_acc": va_acc,
                },
                best_path,
            )
            print(f"  -> 保存最佳: {best_path}  val_acc={va_acc:.4f}")

    print(f"完成。最佳验证准确率: {best_acc:.4f}  权重: {best_path}")
    print("请在 config/default_config.yaml 中设置 crosswalk_verification.classifier.model_path 为该文件。")


if __name__ == "__main__":
    main()
