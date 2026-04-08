"""
模块1：视频预处理与静态参照物提取

- 读取无人机视频流，提取关键帧
- 生成动态掩码（车辆区域）
- 在静态区域提取 SIFT/ORB 等特征点（车道线、路标、建筑角点）
"""

import cv2
import numpy as np
import logging

logger = logging.getLogger(__name__)

_DETECTOR_FACTORIES = {
    'ORB':   lambda n: cv2.ORB_create(nfeatures=n),
    'SIFT':  lambda n: cv2.SIFT_create(nfeatures=n),
    'BRISK': lambda _: cv2.BRISK_create(),
    'KAZE':  lambda _: cv2.KAZE_create(),
}


class VideoPreprocessor:
    """视频预处理器：动态掩码生成 + 静态特征提取"""

    def __init__(self, config: dict):
        det_name = config.get('feature_detector', 'ORB').upper()
        max_feat = config.get('max_features', 1000)
        self.mask_expansion = config.get('dynamic_mask_expansion', 10)

        if det_name not in _DETECTOR_FACTORIES:
            raise ValueError(f"不支持的特征检测器: {det_name}，可选: {list(_DETECTOR_FACTORIES)}")

        self.detector = _DETECTOR_FACTORIES[det_name](max_feat)
        self._det_name = det_name
        logger.info(f"预处理器初始化完成 (特征检测器: {det_name}, 最大特征点: {max_feat})")

    # ----------------------------------------------------------
    def generate_dynamic_mask(self, frame, vehicle_detections):
        """生成动态掩码：车辆区域=255，其余=0"""
        h, w = frame.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        ex = self.mask_expansion

        for det in vehicle_detections:
            x1, y1, x2, y2 = det['bbox']
            mask[max(0, y1 - ex): min(h, y2 + ex),
                 max(0, x1 - ex): min(w, x2 + ex)] = 255

        return mask

    def get_static_mask(self, frame, vehicle_detections):
        """获取静态区域掩码（动态掩码取反）"""
        return cv2.bitwise_not(self.generate_dynamic_mask(frame, vehicle_detections))

    # ----------------------------------------------------------
    def extract_static_features(self, frame, static_mask):
        """在静态区域检测特征点并计算描述子"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        keypoints, descriptors = self.detector.detectAndCompute(gray, mask=static_mask)
        logger.debug(f"静态特征点数量: {len(keypoints) if keypoints else 0}")
        return keypoints, descriptors

    # ----------------------------------------------------------
    @staticmethod
    def open_video(video_path):
        """打开视频并返回 (cap, width, height, fps, total_frames)"""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise IOError(f"无法打开视频: {video_path}")

        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        logger.info(f"视频已打开: {w}x{h}, {fps}FPS, 共{total}帧")
        return cap, w, h, fps, total
