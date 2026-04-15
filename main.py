"""
无人机视频斑马线违停检测系统
=============================
四模块架构：
  1. 视频预处理与静态参照物提取
  2. 视频稳像 (Stabilo / OpenCV)
  3. 车辆检测与追踪 (YOLOv8 + IOU Tracker)
  4. 地理配准与轨迹输出

用法:
  python main.py --video input.mp4 --crosswalk-model best.pt
  python main.py --video videos/ --batch --config my_config.yaml
"""

import argparse
import glob
import json
import logging
import os
import sys
import time

import cv2
import numpy as np
import yaml
from datetime import datetime

from modules.preprocessing import VideoPreprocessor
from modules.stabilization import VideoStabilizer
from modules.detection import (
    YOLODetector, VehicleTracker, ViolationDetector, transform_detections,
)
from modules.georeferencing import GeoReferencer
from modules.visualization import TrajectoryVisualizer
from modules.crosswalk_verification import (
    build_temporal_from_config,
    build_verifier_from_config,
    filter_crosswalk_detections,
)


def _safe_cv2_destroy_all_windows() -> None:
    """headless OpenCV（无 highgui）上 destroyAllWindows 会抛错，需吞掉。"""
    try:
        cv2.destroyAllWindows()
    except cv2.error:
        pass


# ============================================================
# 日志
# ============================================================
def setup_logging(output_dir, level=logging.INFO):
    os.makedirs(output_dir, exist_ok=True)
    log_file = os.path.join(output_dir, 'system.log')

    fmt = '%(asctime)s [%(name)s] %(levelname)s: %(message)s'
    logging.basicConfig(
        level=level,
        format=fmt,
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler(sys.stdout),
        ],
    )
    return logging.getLogger('DroneParking')


# ============================================================
# 配置
# ============================================================
def load_config(user_path=None):
    default_path = os.path.join(os.path.dirname(__file__), 'config', 'default_config.yaml')

    cfg = {}
    if os.path.exists(default_path):
        with open(default_path, 'r', encoding='utf-8') as f:
            cfg = yaml.safe_load(f) or {}

    if user_path and os.path.exists(user_path):
        with open(user_path, 'r', encoding='utf-8') as f:
            _deep_merge(cfg, yaml.safe_load(f) or {})

    return cfg


def _deep_merge(base, override):
    for k, v in override.items():
        if k in base and isinstance(base[k], dict) and isinstance(v, dict):
            _deep_merge(base[k], v)
        else:
            base[k] = v


# ============================================================
# 主处理管线
# ============================================================
class DroneParkingPipeline:
    """端到端无人机违停检测管线"""

    def __init__(self, config: dict, logger: logging.Logger):
        self.cfg = config
        self.log = logger

        self.log.info("=" * 60)
        self.log.info("初始化系统组件")
        self.log.info("=" * 60)

        det_cfg = config.get('detection', {})
        vehicle_classes = set(det_cfg.get('vehicle_classes',
                                          ['car']))
        crosswalk_classes = set(det_cfg.get('crosswalk_classes',
                                            ['crosswalk', 'guide_arrows']))
        self._v_cls = vehicle_classes
        self._c_cls = crosswalk_classes

        # Module 1
        self.preprocessor = VideoPreprocessor(config.get('preprocessing', {}))

        # Module 2
        self.stabilizer = VideoStabilizer(config.get('stabilization', {}))

        # Module 3 — 检测器
        self.vehicle_detector = YOLODetector(
            det_cfg.get('vehicle_model', 'yolov8s.pt'),
            conf_thresh=det_cfg.get('conf_threshold', 0.25),
            iou_thresh=det_cfg.get('iou_threshold', 0.45),
            device=det_cfg.get('device', '0'),
            use_obb=det_cfg.get('use_obb', False),
            half=det_cfg.get('half', False),
        )

        cw_model = det_cfg.get('crosswalk_model', '')
        if cw_model and os.path.exists(cw_model):
            self.crosswalk_detector = YOLODetector(
                cw_model,
                conf_thresh=det_cfg.get('conf_threshold', 0.25),
                device=det_cfg.get('device', '0'),
                use_obb=det_cfg.get('use_obb', False),
                half=det_cfg.get('half', False),
            )
        else:
            self.crosswalk_detector = None
            self.log.warning("未配置斑马线检测模型，将跳过斑马线检测")

        self._crosswalk_verify_cfg = config.get("crosswalk_verification", {})
        self.crosswalk_verifier = build_verifier_from_config(self._crosswalk_verify_cfg)
        self.crosswalk_temporal = build_temporal_from_config(self._crosswalk_verify_cfg)
        if self._crosswalk_verify_cfg.get("enabled"):
            self.log.info(
                "斑马线后处理: enabled | verifier=%s | temporal=%s",
                self.crosswalk_verifier is not None,
                self.crosswalk_temporal is not None,
            )

        # Module 3 — 追踪 + 违停
        self.tracker = VehicleTracker(config.get('tracking', {}))
        self.violation_det = ViolationDetector(config.get('violation', {}))

        # Module 4
        self.georef = GeoReferencer(config.get('georeferencing', {}))

        # 可视化
        self.visualizer = TrajectoryVisualizer(config.get('visualization', {}))

        self.log.info("所有组件初始化完成")

    def infer_vehicles(self, frame):
        """按 tracking.method 选择：iou / yolov8_tracking。"""
        trk = self.cfg.get('tracking', {})
        method = str(trk.get('method', 'iou')).lower()
        return self.vehicle_detector.infer_vehicles(
            frame,
            self._v_cls,
            method=method,
            yolov8_tracking_tracker=trk.get('yolov8_tracking', {}).get('tracker', 'bytetrack.yaml'),
        )

    def reset_crosswalk_session(self) -> None:
        if self.crosswalk_temporal is not None:
            self.crosswalk_temporal.reset()

    def _postprocess_crosswalks(self, frame, crosswalks):
        return filter_crosswalk_detections(
            frame,
            crosswalks,
            self._crosswalk_verify_cfg,
            self.crosswalk_verifier,
            self.crosswalk_temporal,
        )

    # ----------------------------------------------------------
    # 单视频处理
    # ----------------------------------------------------------
    def process_video(self, video_path: str, output_dir: str):
        self.log.info(f"开始处理: {video_path}")
        os.makedirs(output_dir, exist_ok=True)

        cap, w, h, fps, total = VideoPreprocessor.open_video(video_path)
        fps_override = self.cfg.get('video', {}).get('fps_override')
        if fps_override:
            fps = int(fps_override)

        vis_cfg = self.cfg.get('visualization', {})
        out_cfg = self.cfg.get('output', {})
        stab_enabled = self.cfg.get('stabilization', {}).get('enabled', False)

        # 输出视频
        result_writer = self._make_writer(
            output_dir, 'result', w, h, fps, vis_cfg,
        ) if vis_cfg.get('save_video', True) else None

        stab_writer = self._make_writer(
            output_dir, 'stabilized', w, h, fps, vis_cfg,
        ) if out_cfg.get('save_stabilized_video', True) and stab_enabled else None

        # 重置追踪器状态
        self.tracker = VehicleTracker(self.cfg.get('tracking', {}))
        self.violation_det = ViolationDetector(self.cfg.get('violation', {}))
        self.reset_crosswalk_session()

        frame_count = 0
        t_start = time.time()
        ref_set = False
        violation_records = []
        gui_preview = True

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    self.log.info("视频结束")
                    break

                t0 = time.time()
                frame_time = t0

                # ---- Module 1: 预处理 ----
                vehicles_raw = self.infer_vehicles(frame)
                dynamic_mask = self.preprocessor.generate_dynamic_mask(
                    frame, vehicles_raw,
                )

                # ---- Module 2: 稳像 ----
                if stab_enabled:
                    if not ref_set:
                        static_mask = cv2.bitwise_not(dynamic_mask)
                        self.stabilizer.set_reference_frame(frame, static_mask)
                        ref_set = True

                    stabilized, H = self.stabilizer.stabilize_frame(
                        frame, dynamic_mask,
                    )
                    if self.stabilizer.ref_just_reset:
                        self.tracker.flush_trajectories()
                    vehicles = transform_detections(vehicles_raw, H)
                else:
                    stabilized = frame
                    H = np.eye(3)
                    vehicles = vehicles_raw

                if stab_writer:
                    stab_writer.write(stabilized)

                if stab_enabled:
                    dyn_for_track = self.preprocessor.generate_dynamic_mask(
                        stabilized, vehicles,
                    )
                else:
                    dyn_for_track = dynamic_mask

                # ---- Module 3: 斑马线检测 ----
                crosswalks = []
                if self.crosswalk_detector:
                    crosswalks = self.crosswalk_detector.detect(
                        stabilized, self._c_cls,
                    )
                    crosswalks = self._postprocess_crosswalks(stabilized, crosswalks)

                # ---- Module 3: 追踪 + 违停 ----
                alt_cfg = self.cfg.get('tracking', {}).get('adaptive_threshold', {})
                altitude = alt_cfg.get('altitude')
                tracks = self.tracker.update(
                    vehicles, crosswalks, frame_time,
                    homography=H if stab_enabled else None,
                    frame_shape=frame.shape,
                    frame=stabilized,
                    altitude=altitude,
                    fps=fps,
                    dynamic_mask=dyn_for_track,
                )
                violations = self.violation_det.update(tracks, frame_count)

                inference_ms = (time.time() - t0) * 1000

                # 违停证据
                if out_cfg.get('save_violation_images', True):
                    for v in violations:
                        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                        img_path = os.path.join(
                            output_dir, f"violation_{ts}.jpg",
                        )
                        cv2.imwrite(img_path, stabilized)
                        violation_records.append({
                            'timestamp': ts,
                            'image': img_path,
                            'track_id': v['track_id'],
                            'vehicle_type': v['vehicle_type'],
                            'duration': round(v['duration'], 2),
                            'frame_id': v['frame_id'],
                        })

                # ---- 可视化 ----
                moving_cnt = sum(
                    1 for t in tracks.values() if t.get('is_moving', True)
                )
                disp_stats = {
                    'vehicle_count': len(tracks),
                    'crosswalk_count': len(crosswalks),
                    'violation_count': self.violation_det.stats['total_violations'],
                    'moving_count': moving_cnt,
                    'stopped_count': len(tracks) - moving_cnt,
                }
                vis_frame = self.visualizer.draw_frame(
                    stabilized, tracks, crosswalks,
                    violations, disp_stats, frame_count, inference_ms,
                )

                if result_writer:
                    result_writer.write(vis_frame)

                key = 0
                if gui_preview:
                    try:
                        cv2.imshow('Drone Parking Detection', vis_frame)
                        key = cv2.waitKey(1) & 0xFF
                    except cv2.error:
                        gui_preview = False
                        self.log.warning(
                            'OpenCV 无图形界面支持（常见于 opencv-python-headless），'
                            '已关闭实时预览；处理与写视频仍继续。',
                        )

                frame_count += 1

                # 定期日志
                if frame_count % max(fps, 1) == 0:
                    elapsed = time.time() - t_start
                    rate = frame_count / elapsed if elapsed > 0 else 0
                    pct = frame_count / total * 100 if total > 0 else 0
                    self.log.info(
                        f"Frame {frame_count}/{total} ({pct:.0f}%) | "
                        f"FPS: {rate:.1f} | "
                        f"Vehicles: {len(tracks)} | "
                        f"Violations: {self.violation_det.stats['total_violations']}"
                    )

                if key == ord('q'):
                    break
                elif key == ord(' ') and gui_preview:
                    self.log.info("已暂停，按任意键继续")
                    try:
                        cv2.waitKey(0)
                    except cv2.error:
                        pass
                elif key == ord('s'):
                    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                    spath = os.path.join(output_dir, f"screenshot_{ts}.jpg")
                    cv2.imwrite(spath, vis_frame)
                    self.log.info(f"截图: {spath}")

        except KeyboardInterrupt:
            self.log.info("用户中断")
        except Exception as e:
            self.log.error(f"处理错误: {e}", exc_info=True)
        finally:
            cap.release()
            if result_writer:
                result_writer.release()
            if stab_writer:
                stab_writer.release()
            _safe_cv2_destroy_all_windows()

        # ---- Module 4: 导出 ----
        self._export(output_dir, fps, violation_records)
        self._summary(video_path, frame_count, t_start)

    # ----------------------------------------------------------
    # 工具方法
    # ----------------------------------------------------------
    @staticmethod
    def _make_writer(out_dir, name, w, h, fps, vis_cfg):
        codec = vis_cfg.get('video_codec', 'mp4v')
        ext = vis_cfg.get('video_format', '.mp4')
        path = os.path.join(out_dir, f"{name}{ext}")
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(path, fourcc, fps, (w, h))
        if writer.isOpened():
            logger_local = logging.getLogger(__name__)
            logger_local.info(f"输出视频: {path}")
            return writer
        return None

    def _export(self, output_dir, fps, violation_records):
        out_cfg = self.cfg.get('output', {})

        if out_cfg.get('save_pixel_trajectory', True):
            csv_path = os.path.join(
                output_dir, out_cfg.get('trajectory_csv', 'trajectories.csv'),
            )
            self.georef.export_pixel_trajectories(self.tracker.tracks, csv_path)

        if out_cfg.get('save_geo_trajectory', True) and self.georef.enabled:
            geo_csv = os.path.join(
                output_dir,
                out_cfg.get('geo_trajectory_csv', 'geo_trajectories.csv'),
            )
            self.georef.export_geo_trajectories(
                self.tracker.tracks, geo_csv, fps,
            )

        if out_cfg.get('save_violation_report', True):
            report = {
                'system': 'DroneParking YOLOv8',
                'timestamp': datetime.now().isoformat(),
                'total_violations': self.violation_det.stats['total_violations'],
                'violations': violation_records,
            }
            rpath = os.path.join(output_dir, 'violation_report.json')
            with open(rpath, 'w', encoding='utf-8') as f:
                json.dump(report, f, indent=2, ensure_ascii=False)
            self.log.info(f"违停报告: {rpath}")

    def _summary(self, video_path, frame_count, t_start):
        elapsed = time.time() - t_start
        avg_fps = frame_count / elapsed if elapsed > 0 else 0

        self.log.info("=" * 60)
        self.log.info("处理总结")
        self.log.info("=" * 60)
        self.log.info(f"  视频: {video_path}")
        self.log.info(f"  总帧数: {frame_count}")
        self.log.info(f"  处理时间: {elapsed:.1f}s")
        self.log.info(f"  平均FPS: {avg_fps:.1f}")
        self.log.info(f"  违停事件: {self.violation_det.stats['total_violations']}")
        self.log.info(f"  稳像: {'ON' if self.cfg.get('stabilization',{}).get('enabled') else 'OFF'}")
        self.log.info("=" * 60)


# ============================================================
# CLI 入口
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description='无人机视频斑马线违停检测系统 (YOLOv8 + Stabilo)',
    )
    parser.add_argument('--video', '-v', type=str,
                        help='视频文件路径，或目录路径（配合 --batch）')
    parser.add_argument('--config', '-c', type=str, default=None,
                        help='自定义配置文件 (YAML)')
    parser.add_argument('--vehicle-model', type=str, default=None,
                        help='车辆检测模型路径')
    parser.add_argument('--crosswalk-model', type=str, default=None,
                        help='斑马线检测模型路径')
    parser.add_argument('--output', '-o', type=str, default='drone_output',
                        help='输出目录 (默认 drone_output)')
    parser.add_argument('--conf', type=float, default=None,
                        help='检测置信度阈值')
    parser.add_argument('--device', type=str, default=None,
                        help='推理设备: 0 / 1 / cpu')
    parser.add_argument('--no-stabilize', action='store_true',
                        help='禁用视频稳像')
    parser.add_argument('--batch', action='store_true',
                        help='批处理模式 (--video 指定目录)')
    parser.add_argument(
        '--track-method', type=str, default=None,
        choices=('iou', 'yolov8_tracking'),
        help='车辆关联：iou(默认) | yolov8_tracking',
    )
    args = parser.parse_args()

    # 加载 / 合并配置
    cfg = load_config(args.config)

    if args.vehicle_model:
        cfg.setdefault('detection', {})['vehicle_model'] = args.vehicle_model
    if args.crosswalk_model:
        cfg.setdefault('detection', {})['crosswalk_model'] = args.crosswalk_model
    if args.conf is not None:
        cfg.setdefault('detection', {})['conf_threshold'] = args.conf
    if args.device:
        cfg.setdefault('detection', {})['device'] = args.device
    if args.no_stabilize:
        cfg.setdefault('stabilization', {})['enabled'] = False
    if args.track_method:
        cfg.setdefault('tracking', {})['method'] = args.track_method

    log = setup_logging(args.output)
    log.info("无人机视频斑马线违停检测系统启动")

    if not args.video:
        parser.print_help()
        return

    pipeline = DroneParkingPipeline(cfg, log)

    # 批处理
    if args.batch and os.path.isdir(args.video):
        files = sorted(
            glob.glob(os.path.join(args.video, '*.mp4'))
            + glob.glob(os.path.join(args.video, '*.avi'))
            + glob.glob(os.path.join(args.video, '*.mov'))
        )
        log.info(f"批处理模式: 共 {len(files)} 个视频")
        for vf in files:
            name = os.path.splitext(os.path.basename(vf))[0]
            pipeline.process_video(vf, os.path.join(args.output, name))
    else:
        if not os.path.exists(args.video):
            log.error(f"视频文件不存在: {args.video}")
            return
        pipeline.process_video(args.video, args.output)


if __name__ == '__main__':
    main()
