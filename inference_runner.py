"""
Web 实时推理：后台线程运行检测管线，共享 JPEG 帧与统计信息供 MJPEG / SSE 使用。
"""

from __future__ import annotations

import copy
import logging
import os
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, List, Optional, Union

import cv2
import numpy as np

from main import DroneParkingPipeline, load_config
from modules.detection import (
    ViolationDetector,
    VehicleTracker,
    transform_detections,
)
from modules.preprocessing import VideoPreprocessor

SourceType = Union[str, int]

log = logging.getLogger(__name__)

MAX_VIOLATION_TIMELINE = 20
JPEG_QUALITY = 82

_TRACK_METHODS = frozenset({"iou", "yolov8_tracking"})


def _apply_track_method_override(cfg: dict, track_method: Optional[str]) -> None:
    """Web 启动推理时覆盖 tracking.method（不写回 yaml）。"""
    if not track_method:
        return
    m = str(track_method).lower().strip()
    if m not in _TRACK_METHODS:
        log.warning("忽略无效 track_method: %s", track_method)
        return
    cfg.setdefault("tracking", {})["method"] = m


def _coerce_source(source: Any) -> SourceType:
    if isinstance(source, int):
        return source
    if isinstance(source, str):
        s = source.strip()
        if s.isdigit():
            return int(s)
        return os.path.normpath(os.path.abspath(s))
    raise TypeError(f"不支持的 source 类型: {type(source)}")


def _is_live_stream(total_frames: int) -> bool:
    return total_frames <= 0


class InferenceManager:
    """单例推理管理器：同一时间仅一个任务（共享 GPU）。"""

    def __init__(self) -> None:
        self._cfg: dict = {}
        self._pipeline: Optional[DroneParkingPipeline] = None
        self._log: logging.Logger = logging.getLogger("DroneParking")

        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()

        self._frame_lock = threading.Lock()
        self._last_jpeg: Optional[bytes] = None

        self._stats_lock = threading.Lock()
        self._stats: dict = {
            "status": "idle",
            "frame": 0,
            "total": 0,
            "total_frames": 0,
            "is_live": False,
            "progress": 0.0,
            "fps": 0.0,
            "vehicles": 0,
            "violations": 0,
            "crosswalks": 0,
            "inference_ms": 0.0,
            "source": "",
            "message": "",
            "recent_violations": [],
        }

    def configure(self, config_path: Optional[str] = None) -> None:
        self._cfg = load_config(config_path)

    def _ensure_pipeline(self) -> None:
        if self._pipeline is None:
            self._pipeline = DroneParkingPipeline(self._cfg, self._log)

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def get_frame(self) -> Optional[bytes]:
        with self._frame_lock:
            return self._last_jpeg

    def get_stats(self) -> dict:
        with self._stats_lock:
            out = dict(self._stats)
            out["recent_violations"] = list(self._stats.get("recent_violations", []))
            return out

    def _set_stats(self, **kwargs: Any) -> None:
        with self._stats_lock:
            self._stats.update(kwargs)

    def start(
        self,
        source: Any,
        output_dir: Optional[Union[str, Path]] = None,
        track_method: Optional[str] = None,
    ) -> tuple[bool, str]:
        if self.is_running:
            return False, "已有推理任务在运行，请先停止"

        try:
            src = _coerce_source(source)
        except Exception as e:
            return False, str(e)

        out = Path(output_dir) if output_dir else Path(__file__).resolve().parent / "uploads" / "live_output"
        out.mkdir(parents=True, exist_ok=True)

        self._stop.clear()
        self.configure()
        # 每次新任务重建管线，确保读取最新 default_config.yaml（含 tracking.method）
        self._pipeline = None

        cfg = copy.deepcopy(self._cfg)
        _apply_track_method_override(cfg, track_method)
        cfg.setdefault("visualization", {})["save_video"] = False
        cfg.setdefault("output", {})["save_stabilized_video"] = False
        self._cfg = cfg

        self._set_stats(
            status="starting",
            frame=0,
            total=0,
            total_frames=0,
            is_live=False,
            progress=0.0,
            fps=0.0,
            vehicles=0,
            violations=0,
            crosswalks=0,
            inference_ms=0.0,
            source=str(src),
            message="",
            recent_violations=[],
        )

        with self._frame_lock:
            self._last_jpeg = None

        self._thread = threading.Thread(
            target=self._worker,
            args=(src, str(out)),
            daemon=True,
            name="inference-worker",
        )
        self._thread.start()
        return True, "已启动"

    def stop(self) -> tuple[bool, str]:
        if not self.is_running:
            return False, "当前没有运行中的任务"
        self._stop.set()
        self._set_stats(status="stopping", message="正在停止…")
        if self._thread:
            self._thread.join(timeout=30.0)
        return True, "已请求停止"

    def _worker(self, video_source: SourceType, output_dir: str) -> None:
        os.makedirs(output_dir, exist_ok=True)
        cap = None
        result_writer = None
        stab_writer = None
        pipe = None

        try:
            self._ensure_pipeline()
            assert self._pipeline is not None
            pipe = self._pipeline

            pipe.tracker = VehicleTracker(self._cfg.get("tracking", {}))
            pipe.violation_det = ViolationDetector(self._cfg.get("violation", {}))
            pipe.reset_crosswalk_session()

            cap, w, h, fps, total = VideoPreprocessor.open_video(video_source)
        except Exception as e:
            log.exception("打开视频失败")
            self._set_stats(status="error", message=str(e))
            self._thread = None
            return

        fps_override = self._cfg.get("video", {}).get("fps_override")
        if fps_override:
            fps = int(fps_override)

        vis_cfg = self._cfg.get("visualization", {})
        out_cfg = self._cfg.get("output", {})
        stab_enabled = self._cfg.get("stabilization", {}).get("enabled", False)

        result_writer = DroneParkingPipeline._make_writer(
            output_dir, "result_web", w, h, fps, vis_cfg,
        ) if vis_cfg.get("save_video", False) else None

        stab_writer = DroneParkingPipeline._make_writer(
            output_dir, "stabilized_web", w, h, fps, vis_cfg,
        ) if out_cfg.get("save_stabilized_video", True) and stab_enabled else None

        frame_count = 0
        t_start = time.time()
        ref_set = False
        violation_records: List[dict] = []
        recent_violations: List[dict] = []

        live = _is_live_stream(total)
        self._set_stats(
            status="running",
            total_frames=total if not live else 0,
            is_live=live,
            message="",
        )

        try:
            while not self._stop.is_set():
                ret, frame = cap.read()
                if not ret:
                    log.info("视频结束或流断开")
                    break

                t0 = time.time()
                frame_time = t0

                vehicles_raw = pipe.infer_vehicles(frame)
                dynamic_mask = pipe.preprocessor.generate_dynamic_mask(
                    frame, vehicles_raw,
                )

                if stab_enabled:
                    if not ref_set:
                        static_mask = cv2.bitwise_not(dynamic_mask)
                        pipe.stabilizer.set_reference_frame(frame, static_mask)
                        ref_set = True

                    stabilized, H = pipe.stabilizer.stabilize_frame(
                        frame, dynamic_mask,
                    )
                    if pipe.stabilizer.ref_just_reset:
                        pipe.tracker.flush_trajectories()
                    vehicles = transform_detections(vehicles_raw, H)
                else:
                    stabilized = frame
                    H = np.eye(3)
                    vehicles = vehicles_raw

                if stab_writer:
                    stab_writer.write(stabilized)

                if stab_enabled:
                    dyn_for_track = pipe.preprocessor.generate_dynamic_mask(
                        stabilized, vehicles,
                    )
                else:
                    dyn_for_track = dynamic_mask

                crosswalks = []
                if pipe.crosswalk_detector:
                    crosswalks = pipe.crosswalk_detector.detect(
                        stabilized, pipe._c_cls,
                    )
                    crosswalks = pipe._postprocess_crosswalks(stabilized, crosswalks)

                alt_cfg = self._cfg.get('tracking', {}).get('adaptive_threshold', {})
                altitude = alt_cfg.get('altitude')
                tracks = pipe.tracker.update(
                    vehicles, crosswalks, frame_time,
                    homography=H if stab_enabled else None,
                    frame_shape=frame.shape,
                    frame=stabilized,
                    altitude=altitude,
                    fps=fps,
                    dynamic_mask=dyn_for_track,
                )
                violations = pipe.violation_det.update(tracks, frame_count)

                inference_ms = (time.time() - t0) * 1000

                if out_cfg.get("save_violation_images", True):
                    for v in violations:
                        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                        img_path = os.path.join(
                            output_dir, f"violation_{ts}.jpg",
                        )
                        cv2.imwrite(img_path, stabilized)
                        violation_records.append({
                            "timestamp": ts,
                            "image": img_path,
                            "track_id": v["track_id"],
                            "vehicle_type": v["vehicle_type"],
                            "duration": round(v["duration"], 2),
                            "frame_id": v["frame_id"],
                        })
                        recent_violations.append({
                            "frame": frame_count,
                            "track_id": v["track_id"],
                            "duration": round(v["duration"], 2),
                        })
                        if len(recent_violations) > MAX_VIOLATION_TIMELINE:
                            recent_violations.pop(0)

                moving_cnt = sum(
                    1 for t in tracks.values() if t.get("is_moving", True)
                )
                disp_stats = {
                    "vehicle_count": len(tracks),
                    "crosswalk_count": len(crosswalks),
                    "violation_count": pipe.violation_det.stats["total_violations"],
                    "moving_count": moving_cnt,
                    "stopped_count": len(tracks) - moving_cnt,
                }
                vis_frame = pipe.visualizer.draw_frame(
                    stabilized, tracks, crosswalks,
                    violations, disp_stats, frame_count, inference_ms,
                )

                if result_writer:
                    result_writer.write(vis_frame)

                ok, buf = cv2.imencode(
                    ".jpg", vis_frame,
                    [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY],
                )
                if ok:
                    with self._frame_lock:
                        self._last_jpeg = buf.tobytes()

                frame_count += 1
                elapsed = time.time() - t_start
                rate = frame_count / elapsed if elapsed > 0 else 0.0
                prog = (
                    (frame_count / total * 100.0) if total > 0 and not live
                    else 0.0
                )

                self._set_stats(
                    frame=frame_count,
                    total=total if not live else 0,
                    total_frames=total if not live else 0,
                    is_live=live,
                    progress=min(prog, 100.0),
                    fps=rate,
                    vehicles=len(tracks),
                    violations=pipe.violation_det.stats["total_violations"],
                    crosswalks=len(crosswalks),
                    inference_ms=inference_ms,
                    recent_violations=list(recent_violations),
                    status="running",
                )

        except Exception as e:
            log.exception("推理线程错误")
            self._set_stats(status="error", message=str(e))
        finally:
            if cap is not None:
                cap.release()
            if result_writer:
                result_writer.release()
            if stab_writer:
                stab_writer.release()

        if pipe is not None:
            try:
                pipe._export(output_dir, fps, violation_records)
                pipe._summary(str(video_source), frame_count, t_start)
            except Exception as e:
                log.warning("导出结果时出错: %s", e)

        if self._stop.is_set():
            self._set_stats(status="stopped", message="用户已停止")
        else:
            st = self.get_stats().get("status")
            if st != "error":
                self._set_stats(status="done", message="处理完成", progress=100.0)

        self._thread = None


_manager: Optional[InferenceManager] = None
_manager_lock = threading.Lock()


def get_inference_manager() -> InferenceManager:
    global _manager
    with _manager_lock:
        if _manager is None:
            _manager = InferenceManager()
        return _manager
