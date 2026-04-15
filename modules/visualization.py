"""
可视化模块

- 行驶方向 → HSV 色轮颜色映射（不同方向不同颜色）
- 以斑马线为静态参照物绘制轨迹
- 实时统计 HUD
- 方向图例 (compass legend)
"""

import cv2
import math
import time
import numpy as np
from collections import deque
import logging

logger = logging.getLogger(__name__)

_COLORS = {
    'vehicle':   (0, 255, 0),
    'violation': (0, 0, 255),
    'crosswalk': (255, 255, 0),
    'warning':   (0, 200, 255),
    'text':      (255, 255, 255),
    'info_bg':   (50, 50, 50),
}

_FONT = cv2.FONT_HERSHEY_SIMPLEX


# ============================================================
# 方向 → 颜色
# ============================================================
def direction_to_color(angle_deg: float):
    """将行驶方向 (0-360°) 映射为 BGR 颜色（HSV 色轮）"""
    hue = int(angle_deg / 2) % 180
    hsv = np.uint8([[[hue, 255, 220]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return tuple(int(c) for c in bgr[0][0])


def compute_direction(trajectory_data, window=5):
    """计算最近 window 帧的行驶方向角 (0-360)"""
    pts = trajectory_data[-window:]
    if len(pts) < 2:
        return 0.0
    s, e = pts[0]['abs_center'], pts[-1]['abs_center']
    dx, dy = e[0] - s[0], -(e[1] - s[1])   # 图像 y 轴翻转
    ang = math.degrees(math.atan2(dy, dx))
    return ang % 360


# ============================================================
# 轨迹平滑工具
# ============================================================
def _smooth_points(pts, window: int):
    """对轨迹点做移动平均平滑，保留首尾"""
    if window < 2 or len(pts) <= window:
        return list(pts)
    arr = np.array(pts, dtype=np.float64)
    kernel = np.ones(window) / window
    sx = np.convolve(arr[:, 0], kernel, mode='valid')
    sy = np.convolve(arr[:, 1], kernel, mode='valid')
    return list(zip(sx.tolist(), sy.tolist()))


def _catmull_rom(p0, p1, p2, p3, steps: int, alpha: float = 0.5):
    """Centripetal Catmull-Rom 样条：在 p1-p2 之间插值 steps 个点"""

    def _tj(ti, pi, pj):
        dx, dy = pj[0] - pi[0], pj[1] - pi[1]
        return ti + (dx * dx + dy * dy) ** (alpha / 2)

    t0 = 0.0
    t1 = _tj(t0, p0, p1)
    t2 = _tj(t1, p1, p2)
    t3 = _tj(t2, p2, p3)

    if abs(t1 - t0) < 1e-9 or abs(t2 - t1) < 1e-9 or abs(t3 - t2) < 1e-9:
        return [(p1[0] + (p2[0] - p1[0]) * i / steps,
                 p1[1] + (p2[1] - p1[1]) * i / steps) for i in range(steps)]

    out = []
    for s in range(steps):
        t = t1 + (t2 - t1) * s / steps
        a1x = (t1 - t) / (t1 - t0) * p0[0] + (t - t0) / (t1 - t0) * p1[0]
        a1y = (t1 - t) / (t1 - t0) * p0[1] + (t - t0) / (t1 - t0) * p1[1]
        a2x = (t2 - t) / (t2 - t1) * p1[0] + (t - t1) / (t2 - t1) * p2[0]
        a2y = (t2 - t) / (t2 - t1) * p1[1] + (t - t1) / (t2 - t1) * p2[1]
        a3x = (t3 - t) / (t3 - t2) * p2[0] + (t - t2) / (t3 - t2) * p3[0]
        a3y = (t3 - t) / (t3 - t2) * p2[1] + (t - t2) / (t3 - t2) * p3[1]

        b1x = (t2 - t) / (t2 - t0) * a1x + (t - t0) / (t2 - t0) * a2x
        b1y = (t2 - t) / (t2 - t0) * a1y + (t - t0) / (t2 - t0) * a2y
        b2x = (t3 - t) / (t3 - t1) * a2x + (t - t1) / (t3 - t1) * a3x
        b2y = (t3 - t) / (t3 - t1) * a2y + (t - t1) / (t3 - t1) * a3y

        cx = (t2 - t) / (t2 - t1) * b1x + (t - t1) / (t2 - t1) * b2x
        cy = (t2 - t) / (t2 - t1) * b1y + (t - t1) / (t2 - t1) * b2y
        out.append((cx, cy))
    return out


def _catmull_rom_chain(pts, steps_per_seg: int = 6):
    """将一系列点用 Catmull-Rom 样条串连，返回密集点列表"""
    if len(pts) < 2:
        return list(pts)
    if len(pts) == 2:
        return list(pts)

    padded = [pts[0]] + list(pts) + [pts[-1]]
    curve = []
    for i in range(len(padded) - 3):
        seg = _catmull_rom(padded[i], padded[i + 1],
                           padded[i + 2], padded[i + 3], steps_per_seg)
        curve.extend(seg)
    curve.append(pts[-1])
    return curve


# ============================================================
# 可视化器
# ============================================================
class TrajectoryVisualizer:
    """带方向着色的轨迹可视化器"""

    def __init__(self, config: dict):
        self.use_direction_colors = config.get('direction_colors', True)
        self.show_duration = config.get('show_stay_duration', True)
        # 中和策略：允许短时丢检继续显示，超过阈值再隐藏，兼顾闪烁与拖尾
        self.show_lost_tracks = config.get('show_lost_tracks', True)
        self.max_lost_display_frames = int(config.get('max_lost_display_frames', 2))
        self._smooth_window = config.get('smooth_window', 3)
        self._spline_steps = config.get('spline_steps', 6)
        self._ft = deque(maxlen=30)
        self._last_t = time.time()

    # ---- 主入口 ----
    def draw_frame(self, frame, tracks, crosswalks, violations,
                   stats, frame_count, inference_ms):
        vis = frame.copy()
        self._draw_crosswalks(vis, crosswalks)
        self._draw_vehicles(vis, tracks, violations)
        self._draw_hud(vis, stats, frame_count, inference_ms)
        if self.use_direction_colors:
            self._draw_compass(vis)
        return vis

    # ---- 斑马线 ----
    @staticmethod
    def _draw_crosswalks(img, crosswalks):
        for cw in crosswalks:
            x1, y1, x2, y2 = cw['bbox']
            obb_pts = cw.get('obb_points')
            ov = img.copy()

            # OBB 检测优先按旋转四边形绘制，避免被水平 bbox 拉歪。
            if obb_pts and len(obb_pts) >= 4:
                pts = np.array(obb_pts, dtype=np.int32).reshape(-1, 1, 2)
                cv2.fillPoly(ov, [pts], _COLORS['crosswalk'])
                cv2.addWeighted(ov, 0.15, img, 0.85, 0, img)
                cv2.polylines(img, [pts], True, _COLORS['crosswalk'], 2)
                label_x = int(np.min(pts[:, 0, 0]))
                label_y = int(np.min(pts[:, 0, 1])) - 5
            else:
                cv2.rectangle(ov, (x1, y1), (x2, y2), _COLORS['crosswalk'], -1)
                cv2.addWeighted(ov, 0.15, img, 0.85, 0, img)
                cv2.rectangle(img, (x1, y1), (x2, y2), _COLORS['crosswalk'], 2)
                for y in range(y1, y2, 20):
                    cv2.rectangle(img, (x1, y), (x2, min(y + 10, y2)),
                                  _COLORS['crosswalk'], -1)
                label_x, label_y = x1, y1 - 5

            name = cw.get('class_name', 'crosswalk')
            cv2.putText(img, f"{name} {cw.get('confidence',0):.2f}",
                        (label_x, label_y), _FONT, 0.4, _COLORS['text'], 1)

    # ---- 车辆 + 轨迹 ----
    def _draw_vehicles(self, img, tracks, violations):
        vio_ids = {v['track_id'] for v in violations}

        for tid, t in tracks.items():
            lost = int(t.get('lost_frames', 0))
            if (not self.show_lost_tracks) and lost > 0:
                continue
            if self.show_lost_tracks and lost > self.max_lost_display_frames:
                continue
            x1, y1, x2, y2 = t['bbox']
            in_cw = t.get('in_crosswalk', False)
            stay = t.get('stay_duration', 0)
            is_moving = t.get('is_moving', True)
            rel_disp = t.get('rel_displacement', 0.0)

            if tid in vio_ids or t.get('violation_reported', False):
                color, thick = _COLORS['violation'], 3
                status = f"VIOLATION {stay:.1f}s"
            elif in_cw:
                color, thick = _COLORS['warning'], 2
                motion_tag = "MOVING" if is_moving else "STOPPED"
                status = f"ON CW {stay:.1f}s [{motion_tag}]"
            else:
                if is_moving:
                    color, thick = _COLORS['vehicle'], 1
                else:
                    color, thick = (180, 180, 0), 2
                status = "MOVING" if is_moving else "STOPPED"

            cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            cv2.circle(img, (cx, cy), 3, (255, 0, 0), -1)

            label = f"ID:{tid} {t.get('class_name','vehicle')} {status}"
            cv2.putText(img, label, (x1, y1 - 10), _FONT, 0.5, color, 1)

            n_count = t.get('neighbor_count', 0)
            abs_disp = t.get('abs_displacement', 0.0)
            conf = t.get('state_confidence', 0.0)
            # 与框上 MOVING/STOPPED 一致（避免 state 字符串与 is_moving 短暂不一致）
            motion_txt = "MOVING" if is_moving else "STOPPED"
            cv2.putText(img, f"r={rel_disp:.1f} a={abs_disp:.1f} n={n_count} {motion_txt}({conf:.0%})",
                        (x1, y2 + 15), _FONT, 0.35, (180, 180, 180), 1)

            # 轨迹绘制已禁用（按需求注释）
            # if is_moving:
            #     self._draw_trajectory(img, t)

    def _draw_trajectory(self, img, track):
        # 轨迹绘制逻辑已全部注释（禁用该功能以便排查/对比）。
        return
        # traj_all = track.get('trajectory_data', [])
        # start_ts = track.get('moving_start_time', None)
        # # 只从首次判定 MOVING 的时间点开始画轨迹
        # if start_ts is not None:
        #     traj = [
        #         p for p in traj_all
        #         if p.get('timestamp', None) is None or p.get('timestamp') >= start_ts
        #     ]
        # else:
        #     traj = traj_all
        #
        # if len(traj) < 2:
        #     return
        #
        # cur_cw = track.get('current_crosswalk')
        #
        # raw_pts = []
        # for p in traj:
        #     if (cur_cw is not None
        #             and p['rel_offset'] is not None):
        #         cw_cx = (cur_cw['bbox'][0] + cur_cw['bbox'][2]) // 2
        #         cw_cy = (cur_cw['bbox'][1] + cur_cw['bbox'][3]) // 2
        #         raw_pts.append((cw_cx + p['rel_offset'][0],
        #                         cw_cy + p['rel_offset'][1]))
        #     else:
        #         raw_pts.append(p['abs_center'])
        #
        # # 裁剪后点数太少时，Catmull-Rom 样条容易“过拟合/过冲”
        # # 直接折线连接更稳定（尤其是 id49 这类短段移动）。
        # if len(raw_pts) < 4:
        #     direction = compute_direction(traj)
        #     base_color = (direction_to_color(direction)
        #                    if self.use_direction_colors else (0, 165, 255))
        #     n = len(raw_pts)
        #     for i in range(1, n):
        #         t = i / max(n - 1, 1)
        #         brightness = 0.3 + 0.7 * t
        #         c = tuple(int(v * brightness) for v in base_color)
        #         thick = max(1, int(1 + 2 * t))
        #         pt1 = (int(round(raw_pts[i - 1][0])), int(round(raw_pts[i - 1][1])))
        #         pt2 = (int(round(raw_pts[i][0])), int(round(raw_pts[i][1])))
        #         cv2.line(img, pt1, pt2, c, thick, cv2.LINE_AA)
        #     return
        #
        # smoothed = _smooth_points(raw_pts, self._smooth_window)
        # curve = _catmull_rom_chain(smoothed, self._spline_steps)
        #
        # if len(curve) < 2:
        #     return
        #
        # direction = compute_direction(traj)
        # base_color = (direction_to_color(direction)
        #               if self.use_direction_colors else (0, 165, 255))
        #
        # n = len(curve)
        # for i in range(1, n):
        #     t = i / n
        #     brightness = 0.3 + 0.7 * t
        #     c = tuple(int(v * brightness) for v in base_color)
        #     thick = max(1, int(1 + 2 * t))
        #     pt1 = (int(round(curve[i - 1][0])), int(round(curve[i - 1][1])))
        #     pt2 = (int(round(curve[i][0])), int(round(curve[i][1])))
        #     cv2.line(img, pt1, pt2, c, thick, cv2.LINE_AA)

    # ---- HUD ----
    def _draw_hud(self, img, stats, frame_count, inference_ms):
        now = time.time()
        self._ft.append(now - self._last_t)
        self._last_t = now
        fps = 1.0 / np.mean(self._ft) if self._ft else 0

        mv = stats.get('moving_count', 0)
        st = stats.get('stopped_count', 0)
        lines = [
            f"Drone Parking Detection",
            f"FPS: {fps:.1f} | Frame: {frame_count}",
            f"Vehicles: {stats.get('vehicle_count', 0)} (M:{mv} S:{st})",
            f"Crosswalks: {stats.get('crosswalk_count', 0)}",
            f"Violations: {stats.get('violation_count', 0)}",
            f"Inference: {inference_ms:.0f}ms",
        ]
        h = len(lines) * 25 + 10
        ov = img.copy()
        cv2.rectangle(ov, (10, 10), (310, h), _COLORS['info_bg'], -1)
        cv2.addWeighted(ov, 0.7, img, 0.3, 0, img)
        for i, ln in enumerate(lines):
            cv2.putText(img, ln, (20, 35 + i * 25), _FONT, 0.5,
                        _COLORS['text'], 1)

    # ---- 方向图例 ----
    @staticmethod
    def _draw_compass(img):
        h, w = img.shape[:2]
        lx, ly = w - 140, 15
        sz = 120

        ov = img.copy()
        cv2.rectangle(ov, (lx, ly), (lx + sz, ly + sz), _COLORS['info_bg'], -1)
        cv2.addWeighted(ov, 0.7, img, 0.3, 0, img)

        cv2.putText(img, "Direction", (lx + 18, ly + 15), _FONT, 0.4,
                    _COLORS['text'], 1)

        cx, cy = lx + sz // 2, ly + 18 + (sz - 18) // 2
        r = 32
        for a in range(0, 360, 8):
            c = direction_to_color(a)
            rad = math.radians(a)
            ex = int(cx + r * math.cos(rad))
            ey = int(cy - r * math.sin(rad))
            cv2.circle(img, (ex, ey), 3, c, -1)

        for txt, ang in [("E", 0), ("N", 90), ("W", 180), ("S", 270)]:
            rad = math.radians(ang)
            tx = int(cx + (r + 14) * math.cos(rad)) - 5
            ty = int(cy - (r + 14) * math.sin(rad)) + 5
            cv2.putText(img, txt, (tx, ty), _FONT, 0.35, _COLORS['text'], 1)
