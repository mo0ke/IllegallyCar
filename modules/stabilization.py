"""
模块2：视频稳像 (Stabilo 核心)

优先使用 stabilo 库；若不可用则回退到 OpenCV 特征匹配稳像。
输出：稳像后的帧 + 变换矩阵（Homography）
"""

import math
from typing import Optional

import cv2
import numpy as np
import logging

logger = logging.getLogger(__name__)

try:
    from stabilo import Stabilizer as _StabiloEngine
    _HAS_STABILO = True
except ImportError:
    _HAS_STABILO = False


class VideoStabilizer:
    """视频稳像器"""

    def __init__(self, config: dict):
        self.enabled = config.get('enabled', True)
        self._config = config
        self._ref_frame = None
        self._transform_matrices: list = []
        self._bad_frame_count = 0
        self._ref_update_after = config.get('ref_update_after_bad', 3)
        self.ref_just_reset = False

        # 时序平滑：抑制每帧 H 抖动（config smooth_window 越大越稳、越跟手慢）
        sw = float(config.get('smooth_window', 15))
        sm = config.get('smoothing')
        if sm is not None:
            self._smooth_alpha = float(sm)
        else:
            self._smooth_alpha = min(0.92, 1.0 - 1.0 / max(sw, 3.0))
        self._H_ema: Optional[np.ndarray] = None
        self._H_last_good: Optional[np.ndarray] = None
        self._use_affine = config.get('use_affine', True)

        if not self.enabled:
            logger.info("视频稳像已禁用")
            return

        if _HAS_STABILO:
            self._engine = 'stabilo'
            self._stabilo = _StabiloEngine()
        else:
            self._engine = 'opencv'
            self._init_opencv(config)

        logger.info(f"稳像器初始化完成 (引擎: {self._engine})")

    # ---- OpenCV fallback 初始化 ----
    def _init_opencv(self, cfg):
        det_name = cfg.get('feature_detector', 'ORB').upper()
        factories = {
            'ORB':   lambda: cv2.ORB_create(nfeatures=2000),
            'SIFT':  cv2.SIFT_create,
            'BRISK': cv2.BRISK_create,
            'KAZE':  cv2.KAZE_create,
        }
        self._detector = factories.get(det_name, factories['ORB'])()

        norm = cv2.NORM_L2 if det_name in ('SIFT', 'KAZE') else cv2.NORM_HAMMING
        self._matcher = cv2.BFMatcher(norm)

        self._ransac_thresh = cfg.get('ransac_reproj_threshold', 5.0)
        self._ransac_iters = cfg.get('ransac_max_iters', 2000)
        self._ransac_conf = cfg.get('ransac_confidence', 0.995)
        self._ref_kp = None
        self._ref_desc = None

    # ---- 公开 API ----
    def set_reference_frame(self, frame, static_mask=None):
        """设置参考帧（+ 可选静态掩码）"""
        self._ref_frame = frame.copy()

        if not self.enabled:
            return

        if self._engine == 'stabilo':
            mask = static_mask if static_mask is not None else np.ones(frame.shape[:2], np.uint8) * 255
            self._stabilo.set_ref_frame(frame, mask)
        else:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            self._ref_kp, self._ref_desc = self._detector.detectAndCompute(gray, mask=static_mask)

        self._H_ema = None
        self._H_last_good = None
        logger.info("参考帧已设置")

    def stabilize_frame(self, frame, dynamic_mask=None):
        """
        对当前帧执行稳像。

        Returns:
            (stabilized_frame, homography_3x3)
        """
        identity = np.eye(3, dtype=np.float64)

        if not self.enabled or self._ref_frame is None:
            self._transform_matrices.append(identity)
            return frame, identity

        if self._engine == 'stabilo':
            _, H_raw = self._stabilize_stabilo(frame, dynamic_mask)
        else:
            H_raw = self._compute_homography_opencv(frame, dynamic_mask)

        self.ref_just_reset = False
        h, w = frame.shape[:2]

        if not self._is_homography_valid(H_raw, frame.shape):
            self._bad_frame_count += 1
            if self._bad_frame_count >= self._ref_update_after:
                logger.info("参考帧偏移过大，自动更新参考帧")
                static_mask = (cv2.bitwise_not(dynamic_mask)
                               if dynamic_mask is not None else None)
                self.set_reference_frame(frame, static_mask)
                self._bad_frame_count = 0
                self.ref_just_reset = True
            if self._H_last_good is not None:
                H_use = self._H_last_good
                result = cv2.warpPerspective(
                    frame, H_use, (w, h), borderMode=cv2.BORDER_REPLICATE,
                )
                self._transform_matrices.append(H_use.copy())
                return result, H_use
            self._transform_matrices.append(identity)
            return frame, identity

        self._bad_frame_count = 0
        H_smooth = self._smooth_homography(H_raw)
        self._H_last_good = H_smooth.copy()
        result = cv2.warpPerspective(
            frame, H_smooth, (w, h), borderMode=cv2.BORDER_REPLICATE,
        )
        self._transform_matrices.append(H_smooth.copy())
        return result, H_smooth

    def _smooth_homography(self, H: np.ndarray) -> np.ndarray:
        """对单应性做指数滑动平均，减轻帧间抖动。"""
        if self._H_ema is None:
            self._H_ema = H.astype(np.float64).copy()
        else:
            a = self._smooth_alpha
            self._H_ema = a * self._H_ema + (1.0 - a) * H.astype(np.float64)
            if abs(self._H_ema[2, 2]) > 1e-9:
                self._H_ema /= self._H_ema[2, 2]
        return self._H_ema.copy()

    def _is_homography_valid(self, H, frame_shape):
        """检查 Homography 是否产生合理的变换（严格版）。"""
        if H is None:
            return False
        h, w = frame_shape[:2]
        corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        try:
            warped = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
        except cv2.error:
            return False

        orig = corners.reshape(-1, 2)
        max_shift = np.max(np.linalg.norm(warped - orig, axis=1))
        diag = math.sqrt(w * w + h * h)
        if max_shift > diag * 0.10:
            return False

        area_orig = float(w * h)
        area_warped = float(cv2.contourArea(warped.astype(np.float32)))
        if area_warped < area_orig * 0.70 or area_warped > area_orig * 1.30:
            return False

        det = np.linalg.det(H[:2, :2])
        if det < 0.65 or det > 1.45:
            return False

        return True

    def get_transform_matrices(self):
        return self._transform_matrices

    @staticmethod
    def extract_rotation_deg(H):
        """从 3x3 Homography 矩阵中提取近似旋转角度（度）。

        对仿射近似 H ≈ [[cosθ, -sinθ, tx],
                         [sinθ,  cosθ, ty],
                         [0,     0,     1]]
        取 H[1,0] 和 H[0,0] 计算 atan2 得到旋转角。
        """
        if H is None:
            return 0.0
        sin_t = H[1, 0]
        cos_t = H[0, 0]
        return math.degrees(math.atan2(sin_t, cos_t))

    @staticmethod
    def compute_rotation_center(H, frame_shape):
        """求 Homography 的不动点作为旋转中心。

        不动点满足 Hp = p，即 (H - I)p = 0。
        若 H 接近单位阵或无解则回退到画面中心。
        """
        h, w = frame_shape[:2]
        fallback = (w / 2.0, h / 2.0)

        if H is None:
            return fallback

        A = H - np.eye(3, dtype=np.float64)
        if abs(np.linalg.det(A)) < 1e-10:
            return fallback

        try:
            p = np.linalg.solve(A[:2, :2], -A[:2, 2])
            if 0 <= p[0] <= w * 2 and 0 <= p[1] <= h * 2:
                return (float(p[0]), float(p[1]))
        except np.linalg.LinAlgError:
            pass

        return fallback

    # ---- stabilo 稳像 ----
    def _stabilize_stabilo(self, frame, dynamic_mask):
        cur_mask = dynamic_mask if dynamic_mask is not None else np.zeros(frame.shape[:2], np.uint8)
        self._stabilo.stabilize(frame, cur_mask)
        stabilized = self._stabilo.warp_cur_frame()
        H = getattr(self._stabilo, 'homography', None)
        if H is None or not isinstance(H, np.ndarray):
            H = np.eye(3, dtype=np.float64)
        return stabilized, H

    # ---- OpenCV：估计当前帧→参考帧对齐的单应性（不在这里 warp）----
    def _compute_homography_opencv(self, frame, dynamic_mask):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        static_mask = cv2.bitwise_not(dynamic_mask) if dynamic_mask is not None else None
        cur_kp, cur_desc = self._detector.detectAndCompute(gray, mask=static_mask)

        if cur_desc is None or self._ref_desc is None or len(cur_kp) < 4:
            return None

        raw_matches = self._matcher.knnMatch(self._ref_desc, cur_desc, k=2)
        good = [m for m, n in raw_matches if len((m, n)) == 2 and m.distance < 0.75 * n.distance]

        if len(good) < 4:
            return None

        src = np.float32([self._ref_kp[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([cur_kp[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

        if self._use_affine:
            M, inliers = cv2.estimateAffinePartial2D(
                dst, src,
                method=cv2.RANSAC,
                ransacReprojThreshold=self._ransac_thresh,
                maxIters=int(self._ransac_iters),
            )
            if M is None:
                return None
            return np.vstack([M.astype(np.float64), [0.0, 0.0, 1.0]])

        H, _ = cv2.findHomography(
            dst, src, cv2.RANSAC,
            self._ransac_thresh,
            maxIters=self._ransac_iters,
            confidence=self._ransac_conf,
        )
        return H if H is not None else None
