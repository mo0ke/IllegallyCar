"""
运动分析模块 — RANSAC 背景运动估计 + 自适应阈值 + 状态机
============================================================

核心思路:
  用 RANSAC 从所有追踪点位移中拟合全局仿射变换（相机运动）。
  每辆车的"残差" = 实际位移 − RANSAC 预测位移。
  残差大 → MOVING，残差小 → STOPPED。

包含：
- OpticalFlowTracker      : 光流角点追踪（持久跟踪静态特征点）
- RANSACBackgroundEstimator: RANSAC 全局仿射估计 + 残差计算
- AdaptiveThreshold        : 基于 GSD 的自适应阈值
- VehicleStateMachine      : 三态状态机，防止判定跳变
"""

import math
import logging
from enum import Enum
from typing import List, Tuple, Dict, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def affine_point_residuals(
        M: np.ndarray,
        src_pts: np.ndarray,
        dst_pts: np.ndarray,
        ) -> np.ndarray:
    """逐点残差 ‖dst - M·src‖（src/dst 为 N×2）。"""
    pred = (M[:, :2] @ src_pts.T + M[:, 2:3]).T
    return np.sqrt(np.sum((dst_pts - pred) ** 2, axis=1))


def affine_forward_n(M: np.ndarray, xy: Tuple[float, float], n: int) -> Tuple[float, float]:
    """将 1 帧仿射 M 复合 n 次，得到从 p0 出发 n 帧后的预测位置。"""
    if n <= 0:
        return float(xy[0]), float(xy[1])
    M3 = np.vstack([M.astype(np.float64), [0.0, 0.0, 1.0]])
    Mp = np.linalg.matrix_power(M3, n)
    p = np.array([xy[0], xy[1], 1.0], dtype=np.float64)
    out = Mp @ p
    return float(out[0]), float(out[1])


# ============================================================
# 1. 光流角点追踪器
# ============================================================
class OpticalFlowTracker:
    """使用 LK 光流持续追踪静态特征点。

    每 redetect_interval 帧用 Shi-Tomasi 重新检测角点补充丢失的。
    输出多帧累积的 (old_pts, new_pts) 对，用于 RANSAC。
    """

    def __init__(self, config: dict):
        self._max_corners: int = config.get('max_corners', 200)
        self._quality: float = config.get('quality_level', 0.01)
        self._min_dist: float = config.get('min_distance', 20)
        self._redetect_interval: int = config.get('redetect_interval', 5)
        self._min_points: int = config.get('min_points', 20)

        self._lk_params = dict(
            winSize=(21, 21), maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )

        self._prev_gray: Optional[np.ndarray] = None
        self._tracked_pts: Optional[np.ndarray] = None
        self._frame_count: int = 0

        # 多帧历史：为每个追踪点保存 N 帧前的位置
        self._pts_history: Dict[int, List[np.ndarray]] = {}
        self._max_history: int = config.get('max_history', 30)

    def update(self, frame: np.ndarray,
               dynamic_mask: Optional[np.ndarray] = None,
               ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """返回 (prev_pts, cur_pts) — 从上一帧到当前帧的光流追踪对。

        也可调用 get_multiframe_pairs(window) 获取多帧位移。
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self._frame_count += 1

        if self._prev_gray is None:
            self._prev_gray = gray
            self._detect_new_points(gray, dynamic_mask)
            return None, None

        if self._tracked_pts is None or len(self._tracked_pts) < self._min_points:
            self._detect_new_points(gray, dynamic_mask)
            if self._tracked_pts is None or len(self._tracked_pts) < 4:
                self._prev_gray = gray
                return None, None

        cur_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            self._prev_gray, gray,
            self._tracked_pts, None, **self._lk_params,
        )
        good = status.ravel() == 1

        if good.sum() < 4:
            self._prev_gray = gray
            self._tracked_pts = None
            return None, None

        prev_good = self._tracked_pts[good]
        cur_good = cur_pts[good]

        # 每 N 帧补充新点
        if (self._frame_count % self._redetect_interval == 0
                or len(cur_good) < self._min_points):
            self._add_new_points(gray, cur_good, dynamic_mask)
        else:
            self._tracked_pts = cur_good.reshape(-1, 1, 2)

        self._prev_gray = gray
        return prev_good.reshape(-1, 2), cur_good.reshape(-1, 2)

    def _detect_new_points(self, gray, mask=None):
        static_mask = None
        if mask is not None:
            static_mask = cv2.bitwise_not(mask)

        pts = cv2.goodFeaturesToTrack(
            gray, maxCorners=self._max_corners,
            qualityLevel=self._quality,
            minDistance=self._min_dist,
            mask=static_mask,
        )
        self._tracked_pts = pts

    def _add_new_points(self, gray, existing, mask=None):
        """在已有点稀疏的区域补充新检测的角点。"""
        static_mask = None
        if mask is not None:
            static_mask = cv2.bitwise_not(mask)

        new_pts = cv2.goodFeaturesToTrack(
            gray, maxCorners=self._max_corners,
            qualityLevel=self._quality,
            minDistance=self._min_dist,
            mask=static_mask,
        )
        if new_pts is None:
            self._tracked_pts = existing.reshape(-1, 1, 2)
            return

        new_flat = new_pts.reshape(-1, 2)
        combined = list(existing.reshape(-1, 2))

        for p in new_flat:
            if len(combined) >= self._max_corners:
                break
            dists = np.sqrt(np.sum((np.array(combined) - p) ** 2, axis=1))
            if dists.min() >= self._min_dist:
                combined.append(p)

        self._tracked_pts = np.array(combined, dtype=np.float32).reshape(-1, 1, 2)


# ============================================================
# 2. RANSAC 背景运动估计器
# ============================================================
class RANSACBackgroundEstimator:
    """用 RANSAC 从点位移中估计全局仿射变换（相机运动）。

    输入：一组 (src, dst) 点对（来自车辆追踪 + 光流角点）
    输出：仿射矩阵 M, 每个点的残差, 内点掩码
    """

    def __init__(self, config: dict):
        self._ransac_thresh: float = config.get('ransac_residual_threshold', 8.0)
        self._min_inliers: int = config.get('ransac_min_inliers', 6)
        self._last_M: Optional[np.ndarray] = None

    def estimate(self,
                 src_pts: np.ndarray,
                 dst_pts: np.ndarray,
                 ) -> Tuple[Optional[np.ndarray], np.ndarray, np.ndarray]:
        """估计背景仿射变换。

        Args:
            src_pts: (N, 2) 旧帧坐标
            dst_pts: (N, 2) 新帧坐标

        Returns:
            M:        2x3 仿射矩阵（None 表示失败）
            residuals: (N,) 每个点的残差（像素）
            inlier_mask: (N,) bool, True=内点（背景/静止）
        """
        n = len(src_pts)
        if n < 4:
            return None, np.zeros(n), np.zeros(n, dtype=bool)

        M, inlier_mask = cv2.estimateAffinePartial2D(
            src_pts.reshape(-1, 1, 2).astype(np.float32),
            dst_pts.reshape(-1, 1, 2).astype(np.float32),
            method=cv2.RANSAC,
            ransacReprojThreshold=self._ransac_thresh,
        )

        if M is None:
            return None, np.zeros(n), np.zeros(n, dtype=bool)

        inlier_mask = inlier_mask.ravel().astype(bool)

        predicted = (M[:, :2] @ src_pts.T + M[:, 2:3]).T
        residuals = np.sqrt(np.sum((dst_pts - predicted) ** 2, axis=1))

        if inlier_mask.sum() < self._min_inliers:
            return None, residuals, inlier_mask

        self._last_M = M
        return M, residuals, inlier_mask

    def predict_displacement(self, M: np.ndarray,
                             point: Tuple[float, float],
                             ) -> Tuple[float, float]:
        """用仿射矩阵预测一个点的位移。"""
        src = np.array([[point[0]], [point[1]]], dtype=np.float64)
        dst = M[:, :2] @ src + M[:, 2:3]
        return (float(dst[0, 0] - point[0]), float(dst[1, 0] - point[1]))

    @property
    def last_transform(self) -> Optional[np.ndarray]:
        return self._last_M


# ============================================================
# 3. 自适应阈值
# ============================================================
class AdaptiveThreshold:
    """根据无人机高度 / GSD 动态调整运动判定阈值。"""

    def __init__(self, config: dict):
        self.fov_deg: float = config.get('camera_fov', 84.0)
        self.image_width: int = config.get('image_width', 1920)
        self.image_height: int = config.get('image_height', 1080)
        self.fps: float = config.get('fps', 30.0)
        self.target_speed: float = config.get('target_speed_ms', 1.0)
        self.min_threshold: float = config.get('min_threshold', 3.0)
        self.max_threshold: float = config.get('max_threshold', 50.0)

        self._altitude: float = config.get('altitude', 50.0)
        self._gsd: float = 0.0
        self._thresholds: Dict[str, float] = {}
        self._recalculate()

    def update_altitude(self, altitude: float):
        if altitude > 0:
            self._altitude = altitude
            self._recalculate()

    def update_fps(self, fps: float):
        if fps > 0:
            self.fps = fps
            self._recalculate()

    def get_thresholds(self) -> Dict[str, float]:
        return self._thresholds.copy()

    @property
    def gsd(self) -> float:
        return self._gsd

    @property
    def altitude(self) -> float:
        return self._altitude

    def _recalculate(self):
        half_fov = math.radians(self.fov_deg / 2)
        self._gsd = (2.0 * self._altitude * math.tan(half_fov)) / self.image_width
        if self._gsd < 1e-6:
            self._gsd = 0.01

        px_per_sec = self.target_speed / self._gsd

        windows = {'short': 3, 'medium': 10, 'long': 30}
        self._thresholds = {}
        for name, frames in windows.items():
            raw = px_per_sec * frames / max(self.fps, 1.0)
            self._thresholds[name] = float(np.clip(
                raw, self.min_threshold, self.max_threshold))

        self._thresholds['abs'] = self._thresholds['medium'] * 1.5

        diag = math.sqrt(self.image_width ** 2 + self.image_height ** 2)
        scale = 50.0 / max(self._altitude, 1.0)
        adaptive = 500.0 * scale
        self._thresholds['neighbor_radius'] = float(
            np.clip(adaptive, 200, diag * 0.3))

        logger.debug(
            f"自适应阈值: alt={self._altitude:.0f}m GSD={self._gsd:.4f}m/px "
            f"thresh={self._thresholds}"
        )


# ============================================================
# 4. 车辆状态机
# ============================================================
class VehicleState(Enum):
    UNCERTAIN = 'UNCERTAIN'
    STOPPED = 'STOPPED'
    MOVING = 'MOVING'


class VehicleStateMachine:
    """三态状态机，通过帧计数器防止判定跳变。"""

    def __init__(self, moving_confirm: int = 3, stopped_confirm: int = 5):
        self.state: VehicleState = VehicleState.UNCERTAIN
        self.confidence: float = 0.0
        self.moving_frames: int = 0
        self.stopped_frames: int = 0
        self._moving_confirm = moving_confirm
        self._stopped_confirm = stopped_confirm

    def update(self, is_moving_raw: bool, rel_disp: float = 0.0) -> VehicleState:
        if is_moving_raw:
            self.moving_frames += 1
            self.stopped_frames = 0
        else:
            self.stopped_frames += 1
            self.moving_frames = 0

        if self.state == VehicleState.UNCERTAIN:
            if self.moving_frames >= 2:
                self.state = VehicleState.MOVING
                self.confidence = 0.7
            elif self.stopped_frames >= 2:
                self.state = VehicleState.STOPPED
                self.confidence = 0.7
            else:
                self.confidence = 0.3

        elif self.state == VehicleState.STOPPED:
            if self.moving_frames >= self._moving_confirm:
                self.state = VehicleState.MOVING
                self.confidence = min(1.0, 0.5 + self.moving_frames * 0.1)
            else:
                self.confidence = min(1.0, 0.5 + self.stopped_frames * 0.05)

        elif self.state == VehicleState.MOVING:
            if self.stopped_frames >= self._stopped_confirm:
                self.state = VehicleState.STOPPED
                self.confidence = min(1.0, 0.5 + self.stopped_frames * 0.1)
            else:
                self.confidence = min(1.0, 0.5 + self.moving_frames * 0.05)

        return self.state

    def get_state(self) -> VehicleState:
        return self.state

    def reset(self):
        self.state = VehicleState.UNCERTAIN
        self.confidence = 0.0
        self.moving_frames = 0
        self.stopped_frames = 0
