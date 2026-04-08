"""
斑马线长期根治：二阶段分类 + 几何先验 + 时序确认

1) 几何：过滤明显不在「可行驶区域」的框（如画面上部屋顶），减轻误检。
2) 分类器：对检测框裁剪做二分类（真实斑马线 vs 条纹/反光等），需先训练。
3) 时序：同一目标需连续若干帧通过上述检查才输出，抑制单帧闪烁误检。

训练：python tools/train_crosswalk_verifier.py --data-dir data/crosswalk_verifier
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_TORCH = None


def _lazy_torch():
    global _TORCH
    if _TORCH is None:
        import torch

        _TORCH = torch
    return _TORCH


class CrosswalkVerifier:
    """ResNet18 二分类：class 0 = negative, class 1 = positive (真实斑马线)"""

    def __init__(
        self,
        model_path: str,
        device: str = "0",
        image_size: int = 224,
        positive_index: int = 1,
    ) -> None:
        torch = _lazy_torch()
        import torch.nn as nn
        from torchvision import models, transforms

        if not model_path or not os.path.isfile(model_path):
            raise FileNotFoundError(f"分类器权重不存在: {model_path}")

        dev = device
        if dev == "cpu" or not torch.cuda.is_available():
            self._device = torch.device("cpu")
        else:
            self._device = torch.device(f"cuda:{dev}" if dev.isdigit() else dev)

        self._image_size = int(image_size)
        self._positive_index = int(positive_index)

        net = models.resnet18(weights=None)
        net.fc = nn.Linear(net.fc.in_features, 2)
        try:
            ckpt = torch.load(model_path, map_location=self._device, weights_only=False)
        except TypeError:
            ckpt = torch.load(model_path, map_location=self._device)
        state = ckpt.get("model_state", ckpt.get("state_dict", ckpt))
        if isinstance(state, dict) and any(k.startswith("model.") for k in state):
            state = {k.replace("model.", ""): v for k, v in state.items() if k.startswith("model.")}
        net.load_state_dict(state, strict=True)
        self._model = net.to(self._device).eval()

        self._tfm = transforms.Compose(
            [
                transforms.ToPILImage(),
                transforms.Resize((self._image_size, self._image_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )
        logger.info("斑马线二阶段分类器已加载: %s", model_path)

    def predict_proba_positive(self, crop_bgr: np.ndarray) -> float:
        """返回 P(正类)。crop 为空或过小时返回 0.0。"""
        if crop_bgr is None or crop_bgr.size == 0:
            return 0.0
        h, w = crop_bgr.shape[:2]
        if h < 8 or w < 8:
            return 0.0

        torch = _lazy_torch()
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        t = self._tfm(rgb).unsqueeze(0).to(self._device)
        with torch.no_grad():
            logits = self._model(t)
            prob = torch.softmax(logits, dim=1)[0, self._positive_index].item()
        return float(prob)


class CrosswalkTemporalFilter:
    """IoU 匹配 + 连续命中帧数确认；连续丢失则删除。"""

    def __init__(
        self,
        iou_match_threshold: float = 0.35,
        confirm_frames: int = 5,
        max_miss_frames: int = 10,
        reset_hits_on_miss: bool = True,
    ) -> None:
        self.iou_match_threshold = float(iou_match_threshold)
        self.confirm_frames = int(confirm_frames)
        self.max_miss_frames = int(max_miss_frames)
        self.reset_hits_on_miss = bool(reset_hits_on_miss)
        self._tracks: List[Dict[str, Any]] = []

    def reset(self) -> None:
        self._tracks = []

    @staticmethod
    def _iou(a: List[int], b: List[int]) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        xa, ya = max(ax1, bx1), max(ay1, by1)
        xb, yb = min(ax2, bx2), min(ay2, by2)
        if xb <= xa or yb <= ya:
            return 0.0
        inter = (xb - xa) * (yb - ya)
        a1 = (ax2 - ax1) * (ay2 - ay1)
        b1 = (bx2 - bx1) * (by2 - by1)
        return inter / (a1 + b1 - inter + 1e-6)

    def update(self, detections: List[Dict[str, Any]], frame_shape: Tuple[int, ...]) -> List[Dict[str, Any]]:
        """输入本帧通过几何/分类后的检测；输出时序上已确认的检测列表。"""
        if not detections:
            for tr in self._tracks:
                tr["miss"] = tr.get("miss", 0) + 1
            self._tracks = [t for t in self._tracks if t["miss"] <= self.max_miss_frames]
            return []

        H, W = frame_shape[0], frame_shape[1]
        used_det = [False] * len(detections)

        for tr in self._tracks:
            best_j = -1
            best_iou = 0.0
            for j, det in enumerate(detections):
                if used_det[j]:
                    continue
                iou = self._iou(tr["bbox"], det["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_j = j
            if best_j >= 0 and best_iou >= self.iou_match_threshold:
                used_det[best_j] = True
                det = detections[best_j]
                tr["bbox"] = det["bbox"]
                tr["det"] = det
                tr["hits"] = tr.get("hits", 0) + 1
                tr["miss"] = 0
            else:
                tr["miss"] = tr.get("miss", 0) + 1
                if self.reset_hits_on_miss:
                    tr["hits"] = 0

        for j, det in enumerate(detections):
            if used_det[j]:
                continue
            self._tracks.append(
                {
                    "bbox": list(det["bbox"]),
                    "det": det,
                    "hits": 1,
                    "miss": 0,
                }
            )

        self._tracks = [t for t in self._tracks if t["miss"] <= self.max_miss_frames]

        out: List[Dict[str, Any]] = []
        for tr in self._tracks:
            if tr.get("hits", 0) >= self.confirm_frames and tr.get("miss", 0) == 0:
                d = dict(tr["det"])
                d["temporal_hits"] = tr["hits"]
                d["frame_h"] = H
                d["frame_w"] = W
                out.append(d)
        return out


def _filter_geometry(
    frame: np.ndarray,
    detections: List[Dict[str, Any]],
    geo: Dict[str, Any],
) -> List[Dict[str, Any]]:
    h, w = frame.shape[:2]
    area_img = float(h * w)
    y_min = float(geo.get("min_center_y_ratio", 0.0))
    y_max = float(geo.get("max_center_y_ratio", 1.0))
    ar_min = float(geo.get("min_bbox_area_ratio", 0.0))
    ar_max = float(geo.get("max_bbox_area_ratio", 1.0))

    out: List[Dict[str, Any]] = []
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        cx = (x1 + x2) * 0.5 / max(w, 1)
        cy = (y1 + y2) * 0.5 / max(h, 1)
        bw, bh = max(0, x2 - x1), max(0, y2 - y1)
        a_ratio = (bw * bh) / max(area_img, 1.0)
        if cy < y_min or cy > y_max:
            continue
        if a_ratio < ar_min or a_ratio > ar_max:
            continue
        out.append(det)
    return out


def _crop_bbox(frame: np.ndarray, bbox: List[int], pad_ratio: float) -> np.ndarray:
    x1, y1, x2, y2 = bbox
    h, w = frame.shape[:2]
    bw, bh = x2 - x1, y2 - y1
    px = int(bw * pad_ratio)
    py = int(bh * pad_ratio)
    nx1 = max(0, x1 - px)
    ny1 = max(0, y1 - py)
    nx2 = min(w, x2 + px)
    ny2 = min(h, y2 + py)
    return frame[ny1:ny2, nx1:nx2]


def filter_crosswalk_detections(
    frame: np.ndarray,
    detections: List[Dict[str, Any]],
    cfg: Dict[str, Any],
    verifier: Optional[CrosswalkVerifier],
    temporal: Optional[CrosswalkTemporalFilter],
) -> List[Dict[str, Any]]:
    """对斑马线检测结果做几何 → 分类器 → 时序过滤。"""
    if not cfg.get("enabled", False):
        return detections

    dets = list(detections)
    geo = cfg.get("geometry", {})
    if geo.get("enabled", True):
        dets = _filter_geometry(frame, dets, geo)

    clf_cfg = cfg.get("classifier", {})
    model_path = (clf_cfg.get("model_path") or "").strip()
    apply_names = set(
        clf_cfg.get(
            "apply_to_classes",
            ["crosswalk"],
        )
    )
    conf_thr = float(clf_cfg.get("confidence_threshold", 0.5))
    pad = float(clf_cfg.get("crop_padding_ratio", 0.12))

    if verifier is not None and model_path:
        kept: List[Dict[str, Any]] = []
        for det in dets:
            name = det.get("class_name", "")
            if name not in apply_names:
                kept.append(det)
                continue
            crop = _crop_bbox(frame, det["bbox"], pad)
            p = verifier.predict_proba_positive(crop)
            det["verify_prob"] = round(p, 4)
            if p >= conf_thr:
                det["confidence"] = float(det.get("confidence", 1.0)) * p
                kept.append(det)
        dets = kept
    elif clf_cfg.get("require_classifier", False) and not model_path:
        logger.warning(
            "crosswalk_verification.require_classifier 为真但未配置 model_path，将跳过斑马线输出",
        )
        return []

    tmp_cfg = cfg.get("temporal", {})
    if temporal is not None and tmp_cfg.get("enabled", False):
        return temporal.update(dets, frame.shape)
    return dets


def build_verifier_from_config(cfg: Dict[str, Any]) -> Optional[CrosswalkVerifier]:
    clf = cfg.get("classifier", {})
    path = (clf.get("model_path") or "").strip()
    if not path or not os.path.isfile(path):
        return None
    device = str(clf.get("device", "0"))
    size = int(clf.get("image_size", 224))
    pos_idx = int(clf.get("positive_class_index", 1))
    try:
        return CrosswalkVerifier(path, device=device, image_size=size, positive_index=pos_idx)
    except Exception as e:
        logger.error("加载斑马线分类器失败: %s", e)
        return None


def build_temporal_from_config(cfg: Dict[str, Any]) -> Optional[CrosswalkTemporalFilter]:
    if not cfg.get("enabled", False):
        return None
    tmp = cfg.get("temporal", {})
    if not tmp.get("enabled", False):
        return None
    return CrosswalkTemporalFilter(
        iou_match_threshold=float(tmp.get("iou_match_threshold", 0.35)),
        confirm_frames=int(tmp.get("confirm_frames", 5)),
        max_miss_frames=int(tmp.get("max_miss_frames", 10)),
        reset_hits_on_miss=bool(tmp.get("reset_hits_on_miss", True)),
    )
