"""
模块4：地理配准与轨迹输出

- 正射影像配准（Homography）
- 地面控制点 (GCP) 导入
- 像素坐标 → 经纬度转换
- 轨迹 CSV 导出（含速度 / 加速度）
"""

import csv
import os
import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class GeoReferencer:
    """地理配准模块"""

    def __init__(self, config: dict):
        self.enabled = config.get('enabled', False)
        self._H = None          # 像素 → 地理 Homography
        self._gcps: list = []
        self._ortho = None

        if not self.enabled:
            logger.info("地理配准模块已禁用")
            return

        ortho_path = config.get('orthoimage_path', '')
        if ortho_path and os.path.exists(ortho_path):
            self._ortho = cv2.imread(ortho_path)
            logger.info(f"正射影像已加载: {ortho_path}")

        gcp_file = config.get('gcp_file', '')
        if gcp_file and os.path.exists(gcp_file):
            self._load_gcps(gcp_file)

    # ----------------------------------------------------------
    # GCP
    # ----------------------------------------------------------
    def _load_gcps(self, path):
        """加载 CSV 格式的地面控制点: pixel_x, pixel_y, longitude, latitude"""
        try:
            with open(path, 'r', encoding='utf-8-sig') as f:
                reader = csv.reader(f)
                next(reader, None)
                for row in reader:
                    if len(row) >= 4:
                        self._gcps.append({
                            'pixel': (float(row[0]), float(row[1])),
                            'geo':   (float(row[2]), float(row[3])),
                        })
            if len(self._gcps) >= 4:
                self._compute_transform()
                logger.info(f"已加载 {len(self._gcps)} 个控制点，变换矩阵已计算")
            else:
                logger.warning(f"控制点仅 {len(self._gcps)} 个，至少需要 4 个")
        except Exception as e:
            logger.error(f"加载 GCP 文件失败: {e}")

    def _compute_transform(self):
        src = np.float32([g['pixel'] for g in self._gcps])
        dst = np.float32([g['geo'] for g in self._gcps])
        self._H, _ = cv2.findHomography(src, dst)

    # ----------------------------------------------------------
    # 正射影像配准
    # ----------------------------------------------------------
    def register_frame(self, frame, H_stab=None):
        """将稳像帧与正射影像配准，更新内部变换矩阵"""
        if self._ortho is None or frame is None:
            return

        gray_f = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_o = cv2.cvtColor(self._ortho, cv2.COLOR_BGR2GRAY)

        orb = cv2.ORB_create(3000)
        kp1, des1 = orb.detectAndCompute(gray_f, None)
        kp2, des2 = orb.detectAndCompute(gray_o, None)

        if des1 is None or des2 is None:
            return

        bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        matches = bf.knnMatch(des1, des2, k=2)
        good = [m for m, n in matches if m.distance < 0.75 * n.distance]

        if len(good) < 4:
            return

        src = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        H_reg, _ = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)

        if H_reg is not None and self._H is not None:
            self._H = self._H @ H_reg
            logger.debug("正射影像配准更新")

    # ----------------------------------------------------------
    # 坐标转换
    # ----------------------------------------------------------
    def pixel_to_geo(self, x, y):
        """像素坐标 → (longitude, latitude)"""
        if self._H is None:
            return None, None
        pt = np.float32([[[x, y]]])
        geo = cv2.perspectiveTransform(pt, self._H)
        return float(geo[0][0][0]), float(geo[0][0][1])

    # ----------------------------------------------------------
    # 导出
    # ----------------------------------------------------------
    def export_pixel_trajectories(self, tracks, output_path):
        """导出像素坐标轨迹 CSV"""
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        with open(output_path, 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['frame_id', 'track_id', 'x1', 'y1', 'x2', 'y2',
                         'center_x', 'center_y', 'confidence', 'class_name'])
            for tid, t in tracks.items():
                for i, pt in enumerate(t.get('trajectory_data', [])):
                    cx, cy = pt['abs_center']
                    bbox = t['bbox']
                    w.writerow([
                        i, tid,
                        bbox[0], bbox[1], bbox[2], bbox[3],
                        cx, cy,
                        f"{t.get('confidence', 0):.3f}",
                        t.get('class_name', ''),
                    ])
        logger.info(f"像素轨迹已导出: {output_path}")

    def export_geo_trajectories(self, tracks, output_path, fps=30):
        """导出地理坐标轨迹 CSV（含速度 / 加速度）"""
        if self._H is None:
            logger.warning("变换矩阵未就绪，跳过地理轨迹导出")
            return

        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        with open(output_path, 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['track_id', 'timestamp', 'longitude', 'latitude',
                         'speed', 'acceleration'])

            for tid, t in tracks.items():
                prev_speed = 0.0
                prev_lon, prev_lat, prev_ts = None, None, None

                for pt in t.get('trajectory_data', []):
                    cx, cy = pt['abs_center']
                    lon, lat = self.pixel_to_geo(cx, cy)
                    if lon is None:
                        continue

                    speed, accel = 0.0, 0.0
                    if prev_lon is not None:
                        dt = pt['timestamp'] - prev_ts
                        if dt > 0:
                            dlat = lat - prev_lat
                            dlon = lon - prev_lon
                            dist = np.sqrt(dlat ** 2 + dlon ** 2) * 111_320
                            speed = dist / dt
                            accel = (speed - prev_speed) / dt

                    w.writerow([
                        tid, f"{pt['timestamp']:.4f}",
                        f"{lon:.8f}", f"{lat:.8f}",
                        f"{speed:.3f}", f"{accel:.3f}",
                    ])

                    prev_lon, prev_lat, prev_ts = lon, lat, pt['timestamp']
                    prev_speed = speed

        logger.info(f"地理轨迹已导出: {output_path}")
