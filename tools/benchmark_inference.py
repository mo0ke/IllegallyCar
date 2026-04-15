"""
对比 Ultralytics YOLO：PyTorch .pt vs ONNX 推理延迟（同一输入、同一 imgsz/half/device）。

用法:
  python tools/benchmark_inference.py
  python tools/benchmark_inference.py --warmup 20 --runs 80
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _bench_one(model_path: str, imgsz: int, half: bool, device: str, runs: int, warmup: int) -> tuple[float, float]:
    from ultralytics import YOLO

    m = YOLO(model_path)
    # BGR uint8，与 OpenCV 一致
    im = np.zeros((1080, 1920, 3), dtype=np.uint8)
    im[:] = (114, 114, 114)

    for _ in range(warmup):
        m.predict(im, imgsz=imgsz, half=half, device=device, verbose=False)

    times: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        m.predict(im, imgsz=imgsz, half=half, device=device, verbose=False)
        times.append((time.perf_counter() - t0) * 1000.0)

    return statistics.mean(times), statistics.stdev(times) if len(times) > 1 else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", type=str, default="0")
    ap.add_argument("--half", action="store_true", default=True)
    ap.add_argument("--no-half", action="store_true")
    ap.add_argument("--warmup", type=int, default=15)
    ap.add_argument("--runs", type=int, default=50)
    args = ap.parse_args()
    half = not args.no_half

    vehicle_pt = ROOT / "yolov8l.pt"
    vehicle_onnx = ROOT / "runs" / "tensorrt" / "yolov8l.onnx"
    cw_pt = ROOT / "runs" / "obb" / "runs" / "obb" / "cwnet_newdata_lr5e4_e50" / "weights" / "best.pt"
    cw_onnx = ROOT / "runs" / "tensorrt" / "crosswalk_obb.onnx"

    missing = [p for p in (vehicle_pt, vehicle_onnx, cw_pt, cw_onnx) if not p.is_file()]
    if missing:
        print("缺少文件:", file=sys.stderr)
        for p in missing:
            print(f"  {p}", file=sys.stderr)
        sys.exit(1)

    print("=" * 60)
    print("环境（仅作参考）")
    try:
        import torch

        print(f"  torch {torch.__version__}  cuda: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"  GPU: {torch.cuda.get_device_name(0)}")
    except Exception as e:
        print(f"  torch: {e}")
    print(f"  imgsz={args.imgsz}  half={half}  device={args.device}")
    print(f"  warmup={args.warmup}  runs={args.runs}")
    print("=" * 60)

    rows: list[tuple[str, str, float, float]] = []

    for name, path in [
        ("车辆检测", str(vehicle_pt)),
        ("车辆检测", str(vehicle_onnx)),
    ]:
        mu, sd = _bench_one(path, args.imgsz, half, args.device, args.runs, args.warmup)
        rows.append((name, Path(path).suffix, mu, sd))

    for name, path in [
        ("斑马线 OBB", str(cw_pt)),
        ("斑马线 OBB", str(cw_onnx)),
    ]:
        mu, sd = _bench_one(path, args.imgsz, half, args.device, args.runs, args.warmup)
        rows.append((name, Path(path).suffix, mu, sd))

    print(f"\n{'任务':<12} {'格式':<6} {'平均 ms':>10} {'标准差 ms':>10} {'约 FPS':>10}")
    print("-" * 52)
    for name, suf, mu, sd in rows:
        suf = suf.lstrip(".")
        fps = 1000.0 / mu if mu > 0 else 0.0
        print(f"{name:<12} {suf:<6} {mu:>10.2f} {sd:>10.2f} {fps:>10.1f}")

    # 汇总：两路串行近似总延迟
    pt_total = rows[0][2] + rows[2][2]
    onnx_total = rows[1][2] + rows[3][2]
    print("-" * 52)
    print(
        f"{'两模型相加(近似)':<12} {'pt':<6} {pt_total:>10.2f} {'':>10} {1000.0/pt_total:>10.1f}",
    )
    print(
        f"{'两模型相加(近似)':<12} {'onnx':<6} {onnx_total:>10.2f} {'':>10} {1000.0/onnx_total:>10.1f}",
    )
    if onnx_total > 0 and pt_total > 0:
        if onnx_total < pt_total:
            pct = (pt_total - onnx_total) / pt_total * 100.0
            print(f"\n结论（本机本次）: ONNX 两路合计延迟更低，约比 PyTorch 快 {pct:.1f}%")
        else:
            pct = (onnx_total - pt_total) / pt_total * 100.0
            print(f"\n结论（本机本次）: PyTorch 两路合计延迟更低；ONNX 合计约慢 {pct:.1f}%（相对 PyTorch）")
        print("（单次串行相加，非流水线重叠；实际视频管线还含预处理/后处理/可视化）")
    print("=" * 60)


if __name__ == "__main__":
    main()
