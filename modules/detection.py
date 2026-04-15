"""
模块3：车辆检测与追踪 + 违停检测

- YOLOv8 目标检测（支持 OBB 定向边界框开关）
- IOU 多目标追踪（多参照物相对位移 + Homography 旋转补偿）
- 违停判定：相对位移 + 斑马线停留时间
"""

import hashlib
import math
from typing import Optional

import cv2
import numpy as np
import time
import os
import sys
import logging

logger = logging.getLogger(__name__)

try:
    from ultralytics import YOLO
except ImportError:
    logger.error("请安装 ultralytics: pip install ultralytics")
    sys.exit(1)


# ============================================================
# 检测坐标变换
# ============================================================
def transform_detections(detections, H):
    """用 Homography 变换检测框坐标（原始帧 → 稳像帧）"""
    if H is None or np.allclose(H, np.eye(3)):
        return detections

    out = []
    for det in detections:
        x1, y1, x2, y2 = det['bbox']
        corners = np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]).reshape(-1, 1, 2)
        warped = cv2.perspectiveTransform(corners, H).reshape(-1, 2)

        d = det.copy()
        d['bbox'] = [
            int(warped[:, 0].min()), int(warped[:, 1].min()),
            int(warped[:, 0].max()), int(warped[:, 1].max()),
        ]
        d['center'] = ((d['bbox'][0] + d['bbox'][2]) // 2,
                        (d['bbox'][1] + d['bbox'][3]) // 2)
        out.append(d)
    return out


# ============================================================
# YOLOv8 检测器
# ============================================================
class YOLODetector:
    """YOLOv8 通用检测器"""

    def __init__(self, model_path, conf_thresh=0.25, iou_thresh=0.45,
                 device='0', use_obb=False, half=False):
        try:
            self.model = YOLO(model_path)
        except Exception as e:
            raise FileNotFoundError(
                f"无法加载模型 {model_path}: {e}"
            ) from e
        self.conf = conf_thresh
        self.iou = iou_thresh
        self.device = device
        self.use_obb = use_obb
        self.half = bool(half)
        self.class_names = self.model.names
        logger.info(f"YOLO 模型已加载: {model_path} | 类别: {list(self.class_names.values())}")

    def detect(self, frame, filter_classes=None):
        results = self.model.predict(
            frame, conf=self.conf, iou=self.iou,
            device=self.device, verbose=False,
            half=self.half,
        )
        return self._parse(results, filter_classes)

    def track(self, frame, filter_classes=None, persist=True,
              tracker='bytetrack.yaml'):
        """使用 ultralytics 内置多目标跟踪（默认 ByteTrack）"""
        results = self.model.track(
            frame, conf=self.conf, iou=self.iou,
            device=self.device, verbose=False,
            persist=persist, tracker=tracker,
            half=self.half,
        )
        return self._parse_tracked(results, filter_classes)

    def infer_vehicles(
        self,
        frame,
        filter_classes=None,
        method='iou',
        yolov8_tracking_tracker='bytetrack.yaml',
    ):
        """车辆检测/关联：iou / yolov8_tracking。"""
        m = (method or 'iou').lower()
        if m == 'iou':
            return self.detect(frame, filter_classes)
        if m == 'yolov8_tracking':
            trk_yaml = yolov8_tracking_tracker or 'bytetrack.yaml'
            return self.track(
                frame, filter_classes, persist=True,
                tracker=trk_yaml,
            )
        raise ValueError(f"不支持的 tracking.method: {method}")

    # ---- 内部解析 ----
    @staticmethod
    def _parse(results, filter_classes):
        dets = []
        for r in results:
            if r.obb is not None and len(r.obb):
                dets.extend(YOLODetector._parse_obb(r, filter_classes))
            elif r.boxes is not None:
                for box in r.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    name = r.names[cls_id]
                    if filter_classes and name not in filter_classes:
                        continue
                    dets.append({
                        'bbox': [int(x1), int(y1), int(x2), int(y2)],
                        'confidence': conf,
                        'class_id': cls_id,
                        'class_name': name,
                        'center': ((int(x1) + int(x2)) // 2, (int(y1) + int(y2)) // 2),
                    })
        return dets

    @staticmethod
    def _parse_obb(r, filter_classes):
        """解析 OBB (旋转框) 结果，转为与 HBB 兼容的 bbox 格式"""
        dets = []
        for i in range(len(r.obb)):
            cls_id = int(r.obb.cls[i])
            conf = float(r.obb.conf[i])
            name = r.names[cls_id]
            if filter_classes and name not in filter_classes:
                continue

            # xyxyxyxy: 四个顶点像素坐标 shape (4, 2)
            pts = r.obb.xyxyxyxy[i].cpu().numpy().astype(int)
            x1, y1 = pts[:, 0].min(), pts[:, 1].min()
            x2, y2 = pts[:, 0].max(), pts[:, 1].max()

            dets.append({
                'bbox': [int(x1), int(y1), int(x2), int(y2)],
                'confidence': conf,
                'class_id': cls_id,
                'class_name': name,
                'center': ((int(x1) + int(x2)) // 2, (int(y1) + int(y2)) // 2),
                'obb_points': pts.tolist(),
            })
        return dets

    _track_id_fallback_logged = False

    @staticmethod
    def _synthetic_track_id_from_box(box) -> int:
        """ByteTrack 偶发无 id 时，用量化框生成弱稳定正整数 id（避免整帧丢检）。"""
        xy = box.xyxy[0].detach().cpu().numpy().ravel()
        q = tuple(int(round(float(x) / 12.0)) for x in xy[:4])
        h = int(hashlib.md5(repr(q).encode('utf-8')).hexdigest()[:12], 16)
        return (h % 900_000_000) + 1

    @classmethod
    def _parse_tracked(cls, results, filter_classes):
        tracked = []
        for r in results:
            if r.boxes is None or len(r.boxes) == 0:
                continue
            ids = r.boxes.id
            if ids is None:
                if not cls._track_id_fallback_logged:
                    logger.warning(
                        'ByteTrack 未返回 track id，本帧按框位置生成弱稳定 id；'
                        '若频繁出现请检查 persist=True 与 ultralytics 版本',
                    )
                    cls._track_id_fallback_logged = True
                for box in r.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    name = r.names[cls_id]
                    if filter_classes and name not in filter_classes:
                        continue
                    tid = cls._synthetic_track_id_from_box(box)
                    tracked.append({
                        'bbox': [int(x1), int(y1), int(x2), int(y2)],
                        'confidence': conf,
                        'class_id': cls_id,
                        'class_name': name,
                        'center': ((int(x1) + int(x2)) // 2, (int(y1) + int(y2)) // 2),
                        'track_id': tid,
                    })
                continue
            for box, tid in zip(r.boxes, r.boxes.id):
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                name = r.names[cls_id]
                if filter_classes and name not in filter_classes:
                    continue
                tracked.append({
                    'bbox': [int(x1), int(y1), int(x2), int(y2)],
                    'confidence': conf,
                    'class_id': cls_id,
                    'class_name': name,
                    'center': ((int(x1) + int(x2)) // 2, (int(y1) + int(y2)) // 2),
                    'track_id': int(tid),
                })
        return tracked


# ============================================================
# IOU 多目标追踪器 v5 — RANSAC 背景估计 + 多尺度 + 状态机
# ============================================================
class VehicleTracker:
    """基于 IOU 的车辆追踪器（v5：RANSAC + 光流 + 状态机）。

    核心：用 RANSAC 从所有追踪点位移中拟合全局仿射变换（相机运动），
    每辆车的残差 = 实际位移 − RANSAC 预测位移。
    残差 > 阈值 → MOVING，否则 → STOPPED。
    """

    def __init__(self, config: dict):
        from modules.motion_analysis import (
            OpticalFlowTracker, RANSACBackgroundEstimator,
            AdaptiveThreshold,
        )
        self._cfg_ref = config or {}

        self.max_age = config.get('max_age', 30)
        self.iou_thresh = config.get('iou_threshold', 0.3)
        self.traj_max = config.get('trajectory_max_length', 90)

        # 多尺度窗口
        self.enable_multiscale = config.get('enable_multiscale', True)
        self._multiscale_windows = {
            'short': config.get('window_short', 3),
            'medium': config.get('window_medium', 10),
            'long': config.get('window_long', 30),
        }
        self._multiscale_vote_min = config.get('multiscale_vote_min', 3)
        self._base_window = self._multiscale_windows['medium']
        self._min_flow_for_bg = config.get('min_flow_points_for_bg', 12)
        self._moving_threshold_scale = config.get('moving_threshold_scale', 1.25)
        self._min_abs_disp_px = config.get('min_displacement_px', 8.0)
        self._enable_median_rel = config.get('enable_median_relative_motion', True)
        self._median_surplus_px = config.get('median_surplus_px', 10.0)
        # 归一化后：abs_med / bbox_height 的“相对中位数”容差
        self._median_surplus_ratio = config.get('median_surplus_ratio', 0.2)
        self._min_vehicles_for_median = config.get('min_vehicles_for_median', 3)

        # RANSAC 背景估计
        self._bg_estimator = RANSACBackgroundEstimator(
            config.get('ransac', {}))

        # 光流角点追踪
        self._flow_tracker = OpticalFlowTracker(
            config.get('optical_flow', {}))
        self._flow_prev: Optional[np.ndarray] = None
        self._flow_cur: Optional[np.ndarray] = None

        # 自适应阈值
        self.adaptive = AdaptiveThreshold(config.get('adaptive_threshold', {}))

        # 状态机
        self._sm_moving_confirm = config.get('sm_moving_confirm', 3)
        self._sm_stopped_confirm = config.get('sm_stopped_confirm', 5)
        self._state_machines: dict = {}

        # 追踪状态
        self.next_id = 1
        self.tracks: dict = {}
        self._prev_crosswalk_centers: list = []
        self._frame_rotation_deg = 0.0
        self._rotation_center = None

        # 回退阈值
        self._fallback_rel_tol = config.get('relative_tolerance', 12.0)
        self._fallback_abs_tol = config.get('abs_tolerance', 8.0)

        # 关联方式：iou=项目内 IOU；yolov8_tracking=使用检测器给出的 track_id
        self._association_mode = (config.get('method') or 'iou').lower()
        if self._association_mode not in ('iou', 'yolov8_tracking'):
            logger.warning(
                "未知 tracking.method=%s，回退为 iou",
                self._association_mode,
            )
            self._association_mode = 'iou'
        logger.info("VehicleTracker 关联方式: %s", self._association_mode)

    # ---- 坐标系重置 ----
    def flush_trajectories(self):
        """坐标系跳变时调用：保留 track 身份但清空历史轨迹。"""
        for t in self.tracks.values():
            t['trajectory_data'] = t['trajectory_data'][-1:]
            t['is_moving'] = False
            t['rel_displacement'] = 0.0
            t['moving_start_time'] = None
        for sm in self._state_machines.values():
            sm.reset()
        self._prev_crosswalk_centers = []
        logger.info("轨迹历史已清空（坐标系重置）")

    # ---- 主更新 ----
    def update(self, detections, crosswalks, frame_time,
               homography=None, frame_shape=None,
               frame=None, altitude=None, fps=None,
               dynamic_mask=None):
        self._update_homography_state(homography, frame_shape)

        if altitude is not None:
            self.adaptive.update_altitude(altitude)
        if fps is not None:
            self.adaptive.update_fps(fps)

        if frame is not None:
            self._flow_prev, self._flow_cur = self._flow_tracker.update(
                frame, dynamic_mask,
            )

        if self._association_mode == 'yolov8_tracking':
            self._update_by_external_track_ids(detections, crosswalks, frame_time)
        else:
            matched, unmatched_dets, unmatched_trks = self._iou_match(detections)

            for tid, det in matched:
                self._update_track(tid, det, crosswalks, frame_time)
            for det in unmatched_dets:
                self._create_track(det, crosswalks, frame_time)

            to_del = []
            for tid in unmatched_trks:
                self.tracks[tid]['lost_frames'] += 1
                if self.tracks[tid]['lost_frames'] > self.max_age:
                    to_del.append(tid)
            for tid in to_del:
                del self.tracks[tid]
                self._state_machines.pop(tid, None)

        # 运动判定：yolov8_tracking 模式下按“有轨迹=移动”规则，其余保持原链路
        if self._association_mode == 'yolov8_tracking':
            self._compute_presence_motion()
        else:
            self._compute_ransac_motion()

        self._prev_crosswalk_centers = [
            ((cw['bbox'][0] + cw['bbox'][2]) / 2,
             (cw['bbox'][1] + cw['bbox'][3]) / 2)
            for cw in crosswalks
        ]

        return self.tracks

    def _compute_presence_motion(self):
        """yolov8_tracking 运动判定：
        A版=窗口位移+双阈值滞回；B版=A + 车群中位位移补偿。
        """
        y8 = self._cfg_ref.get("yolov8_tracking", {}) if isinstance(self._cfg_ref, dict) else {}
        variant = str(y8.get("motion_variant", "A")).upper()
        window = max(2, int(y8.get("window_frames", 10)))
        min_age = max(2, int(y8.get("min_track_age", 6)))
        start_px = float(y8.get("start_px", 10.0))
        stop_px = float(y8.get("stop_px", 5.0))
        b_margin = float(y8.get("b_median_margin_px", 2.0))
        b_min_tracks = max(1, int(y8.get("b_min_tracks_for_median", 4)))

        active = {}
        abs_disp_map = {}
        for tid, t in self.tracks.items():
            if t.get("lost_frames", 0) > 0:
                continue
            traj = t.get("trajectory_data", [])
            if len(traj) < 2:
                continue
            lb = min(window, len(traj))
            p0 = traj[-lb]["abs_center"]
            p1 = traj[-1]["abs_center"]
            disp = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
            active[tid] = t
            abs_disp_map[tid] = float(disp)

        frame_median = 0.0
        if variant == "B" and len(abs_disp_map) >= b_min_tracks:
            frame_median = float(np.median(list(abs_disp_map.values())))

        for tid, t in self.tracks.items():
            if t.get("lost_frames", 0) > 0:
                t["is_moving"] = False
                t["is_moving_raw"] = False
                t["rel_displacement"] = 0.0
                t["abs_displacement"] = 0.0
                t["state"] = "STOPPED"
                t["state_confidence"] = 1.0
                t["moving_start_time"] = None
                continue

            traj = t.get("trajectory_data", [])
            prev_is_moving = bool(t.get("is_moving", False))
            abs_disp = abs_disp_map.get(tid, 0.0)
            track_age = len(traj)
            if track_age < min_age:
                is_moving = False
                rel_disp = 0.0
            else:
                if variant == "B":
                    rel_disp = max(0.0, abs_disp - frame_median)
                    enter_th = start_px + b_margin
                    stay_th = stop_px + b_margin * 0.5
                    th = stay_th if prev_is_moving else enter_th
                    is_moving = rel_disp >= th
                else:
                    rel_disp = abs_disp
                    th = stop_px if prev_is_moving else start_px
                    is_moving = rel_disp >= th

            t["is_moving"] = is_moving
            t["is_moving_raw"] = is_moving
            t["rel_displacement"] = round(rel_disp, 2)
            t["abs_displacement"] = round(abs_disp, 2)
            t["state"] = "MOVING" if is_moving else "STOPPED"
            t["state_confidence"] = min(1.0, rel_disp / max(start_px, 1.0)) if is_moving else 1.0
            t["neighbor_count"] = len(active)
            t["frame_rotation_deg"] = 0.0
            now_ts = traj[-1].get("timestamp", None) if traj else None
            if is_moving and not prev_is_moving:
                t["moving_start_time"] = now_ts
            elif (not is_moving) and prev_is_moving:
                t["moving_start_time"] = None

    # ---- RANSAC 运动判定 ----
    def _compute_ransac_motion(self):
        """RANSAC 仅用「1 帧」位移拟合相机运动；与光流尺度一致。

        多尺度：对 w 帧窗口用 M^w 预测位置，与真实终点比较残差。
        """
        from modules.motion_analysis import (
            VehicleStateMachine, VehicleState, affine_forward_n,
            affine_point_residuals,
        )

        active = {tid: t for tid, t in self.tracks.items()
                  if t['lost_frames'] == 0
                  and len(t['trajectory_data']) >= 2}

        thresholds = self.adaptive.get_thresholds()
        medium_thresh = thresholds.get('medium', self._fallback_rel_tol)
        window = self._base_window
        ts = self._moving_threshold_scale
        per_frame_thresh = max(medium_thresh / max(window, 1), 1.5) * ts

        # 1 帧位移：车辆 traj[-2]→tr[-1]，光流 prev→cur（尺度一致）
        src_list, dst_list, tid_list = [], [], []
        for tid, t in active.items():
            traj = t['trajectory_data']
            if len(traj) < 2:
                continue
            old_c = traj[-2]['abs_center']
            new_c = traj[-1]['abs_center']
            src_list.append(old_c)
            dst_list.append(new_c)
            tid_list.append(tid)

        n_vehicle_pts = len(src_list)
        flow_contributed = 0
        if (self._flow_prev is not None and self._flow_cur is not None
                and len(self._flow_prev) >= 4):
            for i in range(len(self._flow_prev)):
                src_list.append(tuple(self._flow_prev[i]))
                dst_list.append(tuple(self._flow_cur[i]))
                tid_list.append(None)
            flow_contributed = len(self._flow_prev)

        if len(src_list) < 4:
            self._fallback_simple_motion(active, thresholds)
            return

        src_arr = np.array(src_list, dtype=np.float32)
        dst_arr = np.array(dst_list, dtype=np.float32)

        # 优先用光流点（路面/建筑）单独拟合背景，避免运动车辆拉偏 RANSAC
        M = None
        if flow_contributed >= self._min_flow_for_bg:
            src_f = src_arr[n_vehicle_pts:]
            dst_f = dst_arr[n_vehicle_pts:]
            M, _, _ = self._bg_estimator.estimate(src_f, dst_f)

        if M is None:
            M, residuals, _ = self._bg_estimator.estimate(src_arr, dst_arr)
            if M is None:
                self._fallback_simple_motion(active, thresholds)
                return
            veh_res = [float(residuals[i]) for i in range(n_vehicle_pts)]
        else:
            rv = affine_point_residuals(
                M, src_arr[:n_vehicle_pts], dst_arr[:n_vehicle_pts],
            )
            veh_res = rv.tolist()

        w_med_cfg = self._multiscale_windows['medium']

        abs_med_by_tid: dict = {}
        abs_med_norm_by_tid: dict = {}
        for tid in tid_list[:n_vehicle_pts]:
            if tid is None:
                continue
            traj = active[tid]['trajectory_data']
            if len(traj) >= w_med_cfg:
                lbm = min(w_med_cfg, len(traj))
                o0 = traj[-lbm]['abs_center']
                o1 = traj[-1]['abs_center']
                abs_med = math.hypot(
                    o1[0] - o0[0], o1[1] - o0[1],
                )
                abs_med_by_tid[tid] = abs_med

                bbox = active[tid].get('bbox', None)
                if bbox is not None and len(bbox) >= 4:
                    bh = max(float(bbox[3] - bbox[1]), 1.0)
                else:
                    bh = 1.0
                abs_med_norm_by_tid[tid] = abs_med / bh

        am_vals = list(abs_med_by_tid.values())
        an_vals = list(abs_med_norm_by_tid.values())
        min_vm = self._min_vehicles_for_median
        frame_med = (
            float(np.median(am_vals)) if len(am_vals) >= min_vm else 0.0)
        frame_med_norm = (
            float(np.median(an_vals)) if len(an_vals) >= min_vm else 0.0)

        for i, tid in enumerate(tid_list[:n_vehicle_pts]):
            if tid is None or tid not in active:
                continue
            t = active[tid]
            traj = t['trajectory_data']

            residual_1f = float(veh_res[i])

            if self.enable_multiscale:
                votes = 0
                total = 0
                for scale_name, w in self._multiscale_windows.items():
                    if len(traj) < w:
                        continue
                    total += 1
                    old_c = traj[-w]['abs_center']
                    new_c = traj[-1]['abs_center']
                    px, py = affine_forward_n(M, old_c, w)
                    res_w = math.sqrt((new_c[0] - px) ** 2 + (new_c[1] - py) ** 2)
                    scale_thresh = thresholds.get(scale_name, medium_thresh) * ts
                    if res_w > scale_thresh:
                        votes += 1

                if total == 0:
                    is_moving_raw = residual_1f > per_frame_thresh
                else:
                    need = min(self._multiscale_vote_min, total)
                    is_moving_raw = votes >= need
            else:
                is_moving_raw = residual_1f > per_frame_thresh

            lb = min(window, len(traj))
            old_w = traj[-lb]['abs_center']
            new_w = traj[-1]['abs_center']
            abs_disp = math.sqrt(
                (new_w[0] - old_w[0]) ** 2 + (new_w[1] - old_w[1]) ** 2)

            abs_med = abs_med_by_tid.get(tid, 0.0)
            abs_med_norm = abs_med_norm_by_tid.get(tid, 0.0)
            if len(traj) >= w_med_cfg:
                if abs_med < self._min_abs_disp_px:
                    is_moving_raw = False

            if (self._enable_median_rel and len(am_vals) >= min_vm
                    and len(an_vals) >= min_vm
                    and abs_med > frame_med + self._median_surplus_px
                    and abs_med_norm > frame_med_norm + self._median_surplus_ratio):
                is_moving_raw = True

            if tid not in self._state_machines:
                self._state_machines[tid] = VehicleStateMachine(
                    self._sm_moving_confirm, self._sm_stopped_confirm)
            sm = self._state_machines[tid]
            prev_is_moving = bool(t.get('is_moving', False))
            state = sm.update(is_moving_raw, residual_1f)
            is_moving = state == VehicleState.MOVING

            t['rel_displacement'] = round(residual_1f, 2)
            t['abs_displacement'] = round(abs_disp, 2)
            t['is_moving'] = is_moving
            t['is_moving_raw'] = is_moving_raw
            now_ts = traj[-1].get('timestamp', None)
            # moving 状态切换：更新起始时间（用于可视化轨迹裁剪）
            if is_moving and not prev_is_moving:
                t['moving_start_time'] = now_ts
            elif (not is_moving) and prev_is_moving:
                t['moving_start_time'] = None
            t['state'] = state.value
            t['state_confidence'] = round(sm.confidence, 2)
            t['neighbor_count'] = n_vehicle_pts + flow_contributed
            t['frame_rotation_deg'] = round(self._frame_rotation_deg, 3)

        for tid, t in self.tracks.items():
            if tid not in active:
                t['is_moving'] = False
                t['moving_start_time'] = None
                t['rel_displacement'] = 0.0
                t['state'] = 'UNCERTAIN'
                t['state_confidence'] = 0.0

    # ---- 简单回退（RANSAC 失败时） ----
    def _fallback_simple_motion(self, active, thresholds):
        from modules.motion_analysis import VehicleStateMachine, VehicleState

        abs_thresh = thresholds.get('abs', self._fallback_abs_tol)
        window = self._base_window

        for tid, t in active.items():
            traj = t['trajectory_data']
            lb = min(window, len(traj))
            if lb < 2:
                continue
            prev_is_moving = bool(t.get('is_moving', False))
            dx = traj[-1]['abs_center'][0] - traj[-lb]['abs_center'][0]
            dy = traj[-1]['abs_center'][1] - traj[-lb]['abs_center'][1]
            abs_disp = math.sqrt(dx ** 2 + dy ** 2)
            is_moving_raw = abs_disp > abs_thresh

            if tid not in self._state_machines:
                self._state_machines[tid] = VehicleStateMachine(
                    self._sm_moving_confirm, self._sm_stopped_confirm)
            sm = self._state_machines[tid]
            state = sm.update(is_moving_raw, abs_disp)

            t['rel_displacement'] = round(abs_disp, 2)
            t['abs_displacement'] = round(abs_disp, 2)
            t['is_moving'] = state == VehicleState.MOVING
            t['is_moving_raw'] = is_moving_raw
            now_ts = traj[-1].get('timestamp', None)
            # moving 状态切换：更新起始时间（用于可视化轨迹裁剪）
            if t['is_moving'] and not prev_is_moving:
                t['moving_start_time'] = now_ts
            elif (not t['is_moving']) and prev_is_moving:
                t['moving_start_time'] = None
            t['state'] = state.value
            t['state_confidence'] = round(sm.confidence, 2)
            t['neighbor_count'] = 0
            t['frame_rotation_deg'] = 0.0

    # ---- Homography 状态管理 ----
    def _update_homography_state(self, H, frame_shape):
        if H is None or np.allclose(H, np.eye(3)):
            self._frame_rotation_deg = 0.0
            return
        sin_t = H[1, 0]
        cos_t = H[0, 0]
        self._frame_rotation_deg = math.degrees(math.atan2(sin_t, cos_t))
        if frame_shape is not None:
            self._rotation_center = self._compute_rotation_center(
                H, frame_shape)

    @staticmethod
    def _compute_rotation_center(H, frame_shape):
        h, w = frame_shape[:2]
        fallback = (w / 2.0, h / 2.0)
        A = H - np.eye(3, dtype=np.float64)
        det = A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]
        if abs(det) < 1e-10:
            return fallback
        try:
            p = np.linalg.solve(A[:2, :2], -A[:2, 2])
            if -w <= p[0] <= w * 2 and -h <= p[1] <= h * 2:
                return (float(p[0]), float(p[1]))
        except np.linalg.LinAlgError:
            pass
        return fallback

    # ---- IOU 匹配 ----
    def _iou_match(self, detections):
        if not detections or not self.tracks:
            return [], detections, list(self.tracks.keys())

        track_ids = list(self.tracks.keys())
        iou_mat = np.zeros((len(track_ids), len(detections)))

        for i, tid in enumerate(track_ids):
            for j, det in enumerate(detections):
                iou_mat[i, j] = self._iou(self.tracks[tid]['bbox'], det['bbox'])

        matched = []
        used_t, used_d = set(), set()

        while True:
            val = iou_mat.max()
            if val < self.iou_thresh:
                break
            idx = int(np.argmax(iou_mat))
            i, j = divmod(idx, iou_mat.shape[1])
            matched.append((track_ids[i], detections[j]))
            used_t.add(i)
            used_d.add(j)
            iou_mat[i, :] = -1
            iou_mat[:, j] = -1

        unmatched_dets = [detections[j] for j in range(len(detections)) if j not in used_d]
        unmatched_trks = [track_ids[i] for i in range(len(track_ids)) if i not in used_t]
        return matched, unmatched_dets, unmatched_trks

    @staticmethod
    def _iou(b1, b2):
        xa, ya = max(b1[0], b2[0]), max(b1[1], b2[1])
        xb, yb = min(b1[2], b2[2]), min(b1[3], b2[3])
        if xb <= xa or yb <= ya:
            return 0.0
        inter = (xb - xa) * (yb - ya)
        a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
        a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
        return inter / (a1 + a2 - inter + 1e-6)

    def _update_by_external_track_ids(self, detections, crosswalks, frame_time):
        """ByteTrack / DeepSORT 已给出 track_id，只做轨迹维护与丢失计数。"""
        seen = set()
        for det in detections:
            tid = det.get('track_id')
            if tid is None:
                logger.warning("外部跟踪模式下列缺少 track_id，已跳过该框")
                continue
            tid = int(tid)
            seen.add(tid)
            if tid in self.tracks:
                self._update_track(tid, det, crosswalks, frame_time)
            else:
                self._create_track_with_id(tid, det, crosswalks, frame_time)

        to_del = []
        for tid in self.tracks:
            if tid not in seen:
                self.tracks[tid]['lost_frames'] += 1
                if self.tracks[tid]['lost_frames'] > self.max_age:
                    to_del.append(tid)
        for tid in to_del:
            del self.tracks[tid]
            self._state_machines.pop(tid, None)

    def _create_track_with_id(self, tid, det, crosswalks, ts):
        center = det['center']
        pt, in_cw, info = self._make_traj_point(center, det['bbox'], crosswalks, ts)
        self.tracks[tid] = {
            'bbox': det['bbox'],
            'confidence': det['confidence'],
            'class_name': det['class_name'],
            'trajectory_data': [pt],
            'last_update': ts,
            'lost_frames': 0,
            'creation_time': ts,
            'in_crosswalk': in_cw,
            'current_crosswalk': info.get('crosswalk'),
            'crosswalk_enter_time': ts if in_cw else None,
            'violation_reported': False,
            'is_moving': False,
            'moving_start_time': None,
            'rel_displacement': 0.0,
        }

    # ---- 斑马线检查 ----
    @staticmethod
    def _check_crosswalk(center, bbox, crosswalks):
        bx1, by1, bx2, by2 = bbox
        for cw in crosswalks:
            x1, y1, x2, y2 = cw['bbox']
            # 车辆框与斑马线框有交集即判定“在斑马线区域”
            ix1, iy1 = max(bx1, x1), max(by1, y1)
            ix2, iy2 = min(bx2, x2), min(by2, y2)
            if ix2 > ix1 and iy2 > iy1:
                cw_cx = (x1 + x2) // 2
                cw_cy = (y1 + y2) // 2
                return True, {
                    'crosswalk': cw,
                    'cw_center': (cw_cx, cw_cy),
                    'rel_offset': (center[0] - cw_cx, center[1] - cw_cy),
                }
        return False, {}

    # ---- 内部 ----
    def _make_traj_point(self, center, bbox, crosswalks, ts):
        in_cw, info = self._check_crosswalk(center, bbox, crosswalks)
        return {
            'abs_center': center,
            'rel_offset': info.get('rel_offset'),
            'crosswalk_center': info.get('cw_center'),
            'timestamp': ts,
        }, in_cw, info

    def _update_track(self, tid, det, crosswalks, ts):
        t = self.tracks[tid]
        center = det['center']
        t['bbox'] = det['bbox']
        t['confidence'] = det['confidence']
        t['class_name'] = det['class_name']
        t['last_update'] = ts
        t['lost_frames'] = 0

        pt, in_cw, info = self._make_traj_point(center, det['bbox'], crosswalks, ts)
        t['trajectory_data'].append(pt)
        t['in_crosswalk'] = in_cw
        t['current_crosswalk'] = info.get('crosswalk')

        if in_cw:
            if t.get('crosswalk_enter_time') is None:
                t['crosswalk_enter_time'] = ts
        else:
            t['crosswalk_enter_time'] = None

        if len(t['trajectory_data']) > self.traj_max:
            t['trajectory_data'] = t['trajectory_data'][-self.traj_max:]

    def _create_track(self, det, crosswalks, ts):
        center = det['center']
        pt, in_cw, info = self._make_traj_point(center, det['bbox'], crosswalks, ts)

        tid = self.next_id
        self.next_id += 1
        self.tracks[tid] = {
            'bbox': det['bbox'],
            'confidence': det['confidence'],
            'class_name': det['class_name'],
            'trajectory_data': [pt],
            'last_update': ts,
            'lost_frames': 0,
            'creation_time': ts,
            'in_crosswalk': in_cw,
            'current_crosswalk': info.get('crosswalk'),
            'crosswalk_enter_time': ts if in_cw else None,
            'violation_reported': False,
            'is_moving': False,
            # 从首次判定 MOVING 的那一帧开始绘制轨迹
            'moving_start_time': None,
            'rel_displacement': 0.0,
        }


# ============================================================
# 违停检测器（多参照物相对位移 + 时间）
# ============================================================
class ViolationDetector:
    """基于相对位移判断违停。

    利用 VehicleTracker 计算出的 is_moving / rel_displacement 状态,
    结合斑马线停留时间进行违停判定。

    行驶中（is_moving）驶过斑马线：不按「在斑马线停留满 min_stay_time」
    来计时或判违停；仅当车辆静止停在斑马线上时，才累计停留时间并判定。

    relative_movement_threshold（像素）: 对 RANSAC 残差 rel_displacement 的上限；
    静止状态下若残差仍大于该值，视为相对背景仍有明显抖动，不触发违停（≤0 表示关闭此条件）。
    """

    def __init__(self, config: dict):
        self.min_stay = config.get('min_stay_time', 5.0)
        self.rel_thresh = float(config.get('relative_movement_threshold', 20))
        self.violations: list = []
        self.stats = {'total_violations': 0, 'current_violations': 0}

    def update(self, tracks, frame_id):
        now = time.time()
        new_vios = []

        for tid, t in tracks.items():
            if not t.get('in_crosswalk', False):
                t['violation_reported'] = False
                t['stay_duration'] = 0
                continue

            # 行驶中过斑马线：不参与「停留满 N 秒」判定，避免驶过也被累计停留
            if t.get('is_moving', True):
                t['crosswalk_enter_time'] = None
                t['stay_duration'] = 0.0
                continue

            enter = t.get('crosswalk_enter_time')
            if enter is None:
                continue

            stay = now - enter
            t['stay_duration'] = stay

            is_stopped = not t.get('is_moving', True)
            rel_disp = float(t.get('rel_displacement', 0.0))
            t['rel_movement'] = rel_disp

            rel_ok = True
            if self.rel_thresh > 0:
                rel_ok = abs(rel_disp) <= self.rel_thresh

            if (stay >= self.min_stay
                    and is_stopped
                    and rel_ok
                    and not t.get('violation_reported', False)):
                t['violation_reported'] = True

                traj = t.get('trajectory_data', [])
                last_center = traj[-1]['abs_center'] if traj else (0, 0)

                v = {
                    'track_id': tid,
                    'vehicle_type': t['class_name'],
                    'start_time': enter,
                    'detection_time': now,
                    'duration': stay,
                    'position': last_center,
                    'bbox': t['bbox'],
                    'frame_id': frame_id,
                    'crosswalk': t.get('current_crosswalk'),
                    'rel_displacement': rel_disp,
                    'neighbor_count': t.get('neighbor_count', 0),
                }
                self.violations.append(v)
                new_vios.append(v)
                self.stats['total_violations'] += 1

        self.stats['current_violations'] = len(new_vios)
        return new_vios


# ============================================================
# [LEGACY v2] 多参照物相对位移判定（无旋转补偿）
# ============================================================
#
# class VehicleTracker_V2:
#     """v2: 多参照物相对位移，但不处理无人机旋转。
#     update() 签名: update(detections, crosswalks, frame_time)
#     _compute_relative_motion() 在像素坐标系中直接计算位移差分。
#     """
#     # （代码结构与当前 v3 相同，但 update() 不接收 homography/frame_shape,
#     #   _compute_relative_motion() 中无 _to_ref_coords / 旋转补偿逻辑。
#     #   完整代码见 git history 或上一轮对话。）
#     pass
#
#
# ============================================================
# [LEGACY v1] 旧版追踪器与违停检测器 — 仅以斑马线绝对相对偏移判定
# ============================================================
#
# class VehicleTracker_Legacy:
#     """旧版：仅以斑马线中心为参照物计算相对偏移"""
#
#     def __init__(self, config: dict):
#         self.max_age = config.get('max_age', 30)
#         self.iou_thresh = config.get('iou_threshold', 0.3)
#         self.traj_max = config.get('trajectory_max_length', 60)
#         self.next_id = 1
#         self.tracks: dict = {}
#
#     def update(self, detections, crosswalks, frame_time):
#         matched, unmatched_dets, unmatched_trks = self._iou_match(detections)
#         for tid, det in matched:
#             self._update_track(tid, det, crosswalks, frame_time)
#         for det in unmatched_dets:
#             self._create_track(det, crosswalks, frame_time)
#         to_del = []
#         for tid in unmatched_trks:
#             self.tracks[tid]['lost_frames'] += 1
#             if self.tracks[tid]['lost_frames'] > self.max_age:
#                 to_del.append(tid)
#         for tid in to_del:
#             del self.tracks[tid]
#         return self.tracks
#
#     def _iou_match(self, detections):
#         if not detections or not self.tracks:
#             return [], detections, list(self.tracks.keys())
#         track_ids = list(self.tracks.keys())
#         iou_mat = np.zeros((len(track_ids), len(detections)))
#         for i, tid in enumerate(track_ids):
#             for j, det in enumerate(detections):
#                 iou_mat[i, j] = self._iou(self.tracks[tid]['bbox'], det['bbox'])
#         matched, used_t, used_d = [], set(), set()
#         while True:
#             val = iou_mat.max()
#             if val < self.iou_thresh:
#                 break
#             idx = int(np.argmax(iou_mat))
#             i, j = divmod(idx, iou_mat.shape[1])
#             matched.append((track_ids[i], detections[j]))
#             used_t.add(i); used_d.add(j)
#             iou_mat[i, :] = -1; iou_mat[:, j] = -1
#         unmatched_dets = [detections[j] for j in range(len(detections)) if j not in used_d]
#         unmatched_trks = [track_ids[i] for i in range(len(track_ids)) if i not in used_t]
#         return matched, unmatched_dets, unmatched_trks
#
#     @staticmethod
#     def _iou(b1, b2):
#         xa, ya = max(b1[0], b2[0]), max(b1[1], b2[1])
#         xb, yb = min(b1[2], b2[2]), min(b1[3], b2[3])
#         if xb <= xa or yb <= ya: return 0.0
#         inter = (xb - xa) * (yb - ya)
#         a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
#         a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
#         return inter / (a1 + a2 - inter + 1e-6)
#
#     @staticmethod
#     def _check_crosswalk(center, crosswalks):
#         for cw in crosswalks:
#             x1, y1, x2, y2 = cw['bbox']
#             if x1 <= center[0] <= x2 and y1 <= center[1] <= y2:
#                 cw_cx = (x1 + x2) // 2
#                 cw_cy = (y1 + y2) // 2
#                 return True, {
#                     'crosswalk': cw, 'cw_center': (cw_cx, cw_cy),
#                     'rel_offset': (center[0] - cw_cx, center[1] - cw_cy),
#                 }
#         return False, {}
#
#     def _make_traj_point(self, center, crosswalks, ts):
#         in_cw, info = self._check_crosswalk(center, crosswalks)
#         return {
#             'abs_center': center,
#             'rel_offset': info.get('rel_offset'),
#             'crosswalk_center': info.get('cw_center'),
#             'timestamp': ts,
#         }, in_cw, info
#
#     def _update_track(self, tid, det, crosswalks, ts):
#         t = self.tracks[tid]
#         center = det['center']
#         t['bbox'] = det['bbox']
#         t['confidence'] = det['confidence']
#         t['class_name'] = det['class_name']
#         t['last_update'] = ts
#         t['lost_frames'] = 0
#         pt, in_cw, info = self._make_traj_point(center, crosswalks, ts)
#         t['trajectory_data'].append(pt)
#         t['in_crosswalk'] = in_cw
#         t['current_crosswalk'] = info.get('crosswalk')
#         if in_cw:
#             if t.get('crosswalk_enter_time') is None:
#                 t['crosswalk_enter_time'] = ts
#         else:
#             t['crosswalk_enter_time'] = None
#         if len(t['trajectory_data']) > self.traj_max:
#             t['trajectory_data'] = t['trajectory_data'][-self.traj_max:]
#
#     def _create_track(self, det, crosswalks, ts):
#         center = det['center']
#         pt, in_cw, info = self._make_traj_point(center, crosswalks, ts)
#         tid = self.next_id; self.next_id += 1
#         self.tracks[tid] = {
#             'bbox': det['bbox'], 'confidence': det['confidence'],
#             'class_name': det['class_name'], 'trajectory_data': [pt],
#             'last_update': ts, 'lost_frames': 0, 'creation_time': ts,
#             'in_crosswalk': in_cw, 'current_crosswalk': info.get('crosswalk'),
#             'crosswalk_enter_time': ts if in_cw else None,
#             'violation_reported': False,
#         }
#
#
# class ViolationDetector_Legacy:
#     """旧版：仅以斑马线偏移 + 时间判定违停"""
#
#     def __init__(self, config: dict):
#         self.min_stay = config.get('min_stay_time', 5.0)
#         self.rel_thresh = config.get('relative_movement_threshold', 20)
#         self.violations: list = []
#         self.stats = {'total_violations': 0, 'current_violations': 0}
#
#     def update(self, tracks, frame_id):
#         now = time.time()
#         new_vios = []
#         for tid, t in tracks.items():
#             if not t.get('in_crosswalk', False):
#                 t['violation_reported'] = False; t['stay_duration'] = 0
#                 continue
#             enter = t.get('crosswalk_enter_time')
#             if enter is None: continue
#             stay = now - enter
#             traj = t.get('trajectory_data', [])
#             cw_pts = [p for p in traj
#                        if p['rel_offset'] is not None and p['timestamp'] >= enter]
#             if len(cw_pts) >= 2:
#                 f, l = cw_pts[0]['rel_offset'], cw_pts[-1]['rel_offset']
#                 rel_mov = np.sqrt((l[0]-f[0])**2 + (l[1]-f[1])**2)
#             else:
#                 rel_mov = 0.0
#             t['stay_duration'] = stay; t['rel_movement'] = rel_mov
#             if (stay >= self.min_stay and rel_mov < self.rel_thresh
#                     and not t.get('violation_reported', False)):
#                 t['violation_reported'] = True
#                 v = {
#                     'track_id': tid, 'vehicle_type': t['class_name'],
#                     'start_time': enter, 'detection_time': now,
#                     'duration': stay,
#                     'position': cw_pts[-1]['abs_center'] if cw_pts else (0,0),
#                     'bbox': t['bbox'], 'frame_id': frame_id,
#                     'crosswalk': t.get('current_crosswalk'),
#                 }
#                 self.violations.append(v); new_vios.append(v)
#                 self.stats['total_violations'] += 1
#         self.stats['current_violations'] = len(new_vios)
#         return new_vios
