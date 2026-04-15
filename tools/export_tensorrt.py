"""
将 YOLO 权重导出为 ONNX，并尝试编译为 TensorRT .engine（Ultralytics）。

说明:
  - ONNX 导出在多数环境下可用，已保存到 runs/tensorrt/ 便于后续转换。
  - TensorRT 需本机 CUDA/驱动与 pip 的 tensorrt 版本匹配；新显卡若报 CUDA error 35，
    需升级驱动 / 使用 NVIDIA 官方 TensorRT 包或换 Linux + 匹配 CUDA 再执行 trtexec。

用法:
  python tools/export_tensorrt.py
  python tools/export_tensorrt.py --onnx-only
  python tools/export_tensorrt.py --imgsz 640 --device 0

成功生成 .engine 后，在 config/default_config.yaml 中设置:
  vehicle_model: runs/tensorrt/yolov8l.engine
  crosswalk_model: runs/tensorrt/crosswalk_obb.engine
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=str, default="0")
    ap.add_argument("--imgsz", type=int, default=640, help="固定推理尺寸，需与线上一致")
    ap.add_argument("--half", action="store_true", default=True, help="FP16（ONNX/TRT）")
    ap.add_argument("--no-half", action="store_true", help="FP32")
    ap.add_argument("--vehicle", type=str, default="yolov8l.pt")
    ap.add_argument(
        "--crosswalk",
        type=str,
        default=str(
            ROOT
            / "runs/obb/runs/obb/cwnet_newdata_lr5e4_e50/weights/best.pt",
        ),
    )
    ap.add_argument(
        "-o",
        "--out-dir",
        type=str,
        default=str(ROOT / "runs" / "tensorrt"),
    )
    ap.add_argument(
        "--onnx-only",
        action="store_true",
        help="仅导出 ONNX，不尝试 TensorRT",
    )
    args = ap.parse_args()

    half = not args.no_half
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        from ultralytics import YOLO
    except ImportError:
        print("请先安装: pip install ultralytics", file=sys.stderr)
        sys.exit(1)

    if not Path(args.crosswalk).is_file():
        raise FileNotFoundError(f"未找到斑马线权重: {args.crosswalk}")

    def export_onnx(src: str, dst_name: str, task: str | None) -> Path:
        p = Path(src)
        if p.suffix.lower() in (".pt", ".yaml") and not p.is_file():
            if p.is_absolute() or "/" in src or "\\" in src:
                raise FileNotFoundError(str(src))
        print(f"\n>>> ONNX: {src}  task={task}  imgsz={args.imgsz}  half={half}")
        model = YOLO(src)
        kw = dict(
            format="onnx",
            imgsz=args.imgsz,
            half=half,
            simplify=True,
        )
        if task:
            kw["task"] = task
        path_str = model.export(**kw)
        out_path = out_dir / dst_name
        shutil.copy2(path_str, out_path)
        print(f"    -> {out_path}")
        return out_path

    def export_engine(src: str, dst_name: str, task: str | None) -> Path | None:
        p = Path(src)
        if p.suffix.lower() in (".pt", ".yaml") and not p.is_file():
            if p.is_absolute() or "/" in src or "\\" in src:
                raise FileNotFoundError(str(src))
        print(f"\n>>> TensorRT: {src}  task={task}  imgsz={args.imgsz}  half={half}")
        model = YOLO(src)
        kw = dict(
            format="engine",
            imgsz=args.imgsz,
            half=half,
            device=args.device,
            simplify=True,
        )
        if task:
            kw["task"] = task
        path_str = model.export(**kw)
        out_path = out_dir / dst_name
        shutil.copy2(path_str, out_path)
        print(f"    -> {out_path}")
        return out_path

    export_onnx(args.vehicle, "yolov8l.onnx", task="detect")
    export_onnx(args.crosswalk, "crosswalk_obb.onnx", task="obb")

    if args.onnx_only:
        print("\n仅 ONNX。若本机 TensorRT 环境就绪，可去掉 --onnx-only 再生成 .engine")
        print("或安装匹配 CUDA 的 TensorRT 后使用 trtexec 由 ONNX 编译引擎。")
        return

    for spec in (
        (args.vehicle, "yolov8l.engine", "detect"),
        (args.crosswalk, "crosswalk_obb.engine", "obb"),
    ):
        try:
            export_engine(spec[0], spec[1], spec[2])
        except Exception as e:
            print(f"\nTensorRT 引擎生成失败（可忽略，已保留 ONNX）: {e}", file=sys.stderr)

    eng_v = out_dir / "yolov8l.engine"
    eng_c = out_dir / "crosswalk_obb.engine"
    if eng_v.is_file() and eng_c.is_file():
        print("\nTensorRT 引擎已就绪，可在 default_config.yaml 中设置:")
        print(f'  vehicle_model: "{eng_v.as_posix()}"')
        print(f'  crosswalk_model: "{eng_c.as_posix()}"')
    else:
        print("\n未生成完整 .engine。已导出 ONNX，可换驱动/CUDA 环境后重试 engine，或暂用 PyTorch + half: true。")


if __name__ == "__main__":
    main()
