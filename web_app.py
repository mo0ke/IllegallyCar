"""
无人机视频斑马线违停检测系统 - Web 展示界面
Flask 后端：提供 API 数据接口 + 静态文件服务
"""

import csv
import json
import logging
import os
import re
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import imageio_ffmpeg
from flask import (
    Flask,
    Response,
    abort,
    jsonify,
    render_template,
    request,
    send_from_directory,
    stream_with_context,
)
from werkzeug.utils import secure_filename

from inference_runner import get_inference_manager

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "drone_output"
TEST_DIR = BASE_DIR / "test"
WEITING_DIR = BASE_DIR / "weiting"
UPLOAD_DIR = BASE_DIR / "uploads"
CONFIG_PATH = BASE_DIR / "config" / "default_config.yaml"
CACHE_DIR = BASE_DIR / ".video_cache"

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024
log = logging.getLogger(__name__)


def _ensure_h264(src: Path) -> Path:
    """Return path to an H.264-encoded copy (cached in .video_cache)."""
    CACHE_DIR.mkdir(exist_ok=True)
    cached = CACHE_DIR / src.name
    if cached.exists() and cached.stat().st_mtime >= src.stat().st_mtime:
        return cached
    log.info("Transcoding %s -> H.264 ...", src.name)
    tmp = cached.with_suffix(".tmp.mp4")
    subprocess.run(
        [FFMPEG, "-y", "-i", str(src),
         "-c:v", "libx264", "-preset", "fast", "-crf", "23",
         "-movflags", "+faststart",
         "-an",
         "-loglevel", "warning",
         str(tmp)],
        check=True,
    )
    tmp.replace(cached)
    log.info("Transcoding done: %s", cached.name)
    return cached


# ── Pages ─────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


# ── Video serving (auto-transcode to H.264) ──────────────────
@app.route("/video/<path:filename>")
def serve_video(filename):
    src = OUTPUT_DIR / filename
    if not src.exists():
        abort(404)
    h264 = _ensure_h264(src)
    return send_from_directory(str(h264.parent), h264.name, mimetype="video/mp4")


@app.route("/test_video/<path:filename>")
def serve_test_video(filename):
    src = TEST_DIR / filename
    if not src.exists():
        abort(404)
    h264 = _ensure_h264(src)
    return send_from_directory(str(h264.parent), h264.name, mimetype="video/mp4")


@app.route("/sample_image/<path:filename>")
def serve_sample_image(filename):
    return send_from_directory(str(WEITING_DIR), filename)


@app.route("/data_image/<path:filename>")
def serve_data_image(filename):
    return send_from_directory(str(BASE_DIR / "data" / "images"), filename)


# ── Live inference: resolve source path / URL / camera index ─
def _resolve_source(source):
    if source is None:
        return None, "缺少 source"
    if isinstance(source, bool):
        return None, "不支持的 source 类型"
    if isinstance(source, (int, float)):
        return int(source), None
    if isinstance(source, str):
        s = source.strip()
        if s.isdigit():
            return int(s), None
        sl = s.lower()
        if sl.startswith(("rtsp://", "http://", "https://")):
            return s, None
        p = Path(s)
        if not p.is_absolute():
            p = BASE_DIR / p
        p = p.resolve()
        if not p.exists():
            return None, f"文件不存在: {p}"
        return str(p), None
    return None, "不支持的 source 类型"


# ── API: upload video ─────────────────────────────────────────
@app.route("/api/upload", methods=["POST"])
def api_upload():
    if "file" not in request.files:
        return jsonify({"ok": False, "error": "未选择文件"}), 400
    f = request.files["file"]
    if not f or not f.filename:
        return jsonify({"ok": False, "error": "文件名为空"}), 400
    name = secure_filename(f.filename)
    if not name:
        return jsonify({"ok": False, "error": "无效文件名"}), 400
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    dest = UPLOAD_DIR / name
    f.save(dest)
    rel = dest.relative_to(BASE_DIR)
    return jsonify({
        "ok": True,
        "filename": name,
        "path": str(rel).replace("\\", "/"),
    })


# ── API: start / stop inference ─────────────────────────────
@app.route("/api/start", methods=["POST"])
def api_start_inference():
    data = request.get_json() or {}
    source = data.get("source")
    out = data.get("output_dir")
    track_method = data.get("track_method")
    if track_method == "":
        track_method = None
    out_path = None
    if out:
        p = Path(out)
        out_path = str(p.resolve()) if p.is_absolute() else str((BASE_DIR / p).resolve())

    src, err = _resolve_source(source)
    if err:
        return jsonify({"ok": False, "error": err}), 400

    if track_method is not None:
        tm = str(track_method).lower().strip()
        if tm not in ("iou", "yolov8_tracking"):
            return jsonify({"ok": False, "error": "track_method 须为 iou / yolov8_tracking"}), 400
        track_method = tm

    mgr = get_inference_manager()
    ok, msg = mgr.start(src, out_path, track_method=track_method)
    code = 200 if ok else 409
    return jsonify({"ok": ok, "message": msg}), code


@app.route("/api/stop", methods=["POST"])
def api_stop_inference():
    mgr = get_inference_manager()
    ok, msg = mgr.stop()
    return jsonify({"ok": ok, "message": msg})


@app.route("/api/inference_status")
def api_inference_status():
    return jsonify(get_inference_manager().get_stats())


# ── MJPEG live stream ─────────────────────────────────────────
def _gen_mjpeg():
    mgr = get_inference_manager()
    while True:
        if mgr.is_running:
            jpg = mgr.get_frame()
            if jpg:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                )
        time.sleep(0.03)


@app.route("/stream/video_feed")
def stream_video_feed():
    return Response(
        stream_with_context(_gen_mjpeg()),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-cache, no-store", "Pragma": "no-cache"},
    )


# ── SSE stats stream ──────────────────────────────────────────
def _gen_sse():
    while True:
        stats = get_inference_manager().get_stats()
        yield f"data: {json.dumps(stats, ensure_ascii=False)}\n\n"
        time.sleep(0.2)


@app.route("/stream/events")
def stream_events():
    return Response(
        stream_with_context(_gen_sse()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ── API: trajectory data ─────────────────────────────────────
@app.route("/api/trajectories")
def api_trajectories():
    csv_path = OUTPUT_DIR / "trajectories.csv"
    if not csv_path.exists():
        return jsonify({"tracks": {}, "summary": {}})

    tracks = defaultdict(list)
    with open(csv_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            tid = row["track_id"]
            tracks[tid].append({
                "frame": int(row["frame_id"]),
                "cx": float(row["center_x"]),
                "cy": float(row["center_y"]),
                "x1": int(row["x1"]),
                "y1": int(row["y1"]),
                "x2": int(row["x2"]),
                "y2": int(row["y2"]),
                "conf": float(row["confidence"]),
                "cls": row["class_name"],
            })

    summary = {
        "total_tracks": len(tracks),
        "total_points": sum(len(v) for v in tracks.values()),
        "track_ids": list(tracks.keys()),
    }
    return jsonify({"tracks": dict(tracks), "summary": summary})


# ── API: parse system.log for run history ────────────────────
@app.route("/api/log_summary")
def api_log_summary():
    log_path = OUTPUT_DIR / "system.log"
    if not log_path.exists():
        return jsonify({"runs": []})

    runs = []
    current_run = None
    pattern_start = re.compile(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}).*?无人机视频斑马线违停检测系统启动")
    pattern_video = re.compile(r"开始处理: (.+)")
    pattern_info = re.compile(r"视频已打开: (\d+)x(\d+), (\d+)FPS, 共(\d+)帧")
    pattern_frame = re.compile(r"Frame (\d+)/(\d+).*?FPS: ([\d.]+).*?Vehicles: (\d+).*?Violations: (\d+)")
    pattern_summary_frames = re.compile(r"总帧数: (\d+)")
    pattern_summary_time = re.compile(r"处理时间: ([\d.]+)s")
    pattern_summary_fps = re.compile(r"平均FPS: ([\d.]+)")
    pattern_summary_vio = re.compile(r"违停事件: (\d+)")

    with open(log_path, encoding="utf-8") as f:
        for line in f:
            m = pattern_start.search(line)
            if m:
                if current_run:
                    runs.append(current_run)
                current_run = {
                    "start_time": m.group(1),
                    "video": "",
                    "resolution": "",
                    "fps": 0,
                    "total_frames": 0,
                    "processed_frames": 0,
                    "processing_time": 0,
                    "avg_fps": 0,
                    "violations": 0,
                    "max_vehicles": 0,
                    "frame_log": [],
                }
                continue

            if current_run is None:
                continue

            m = pattern_video.search(line)
            if m:
                current_run["video"] = m.group(1)

            m = pattern_info.search(line)
            if m:
                current_run["resolution"] = f"{m.group(1)}x{m.group(2)}"
                current_run["fps"] = int(m.group(3))
                current_run["total_frames"] = int(m.group(4))

            m = pattern_frame.search(line)
            if m:
                frame_data = {
                    "frame": int(m.group(1)),
                    "total": int(m.group(2)),
                    "fps": float(m.group(3)),
                    "vehicles": int(m.group(4)),
                    "violations": int(m.group(5)),
                }
                current_run["frame_log"].append(frame_data)
                current_run["max_vehicles"] = max(
                    current_run["max_vehicles"], frame_data["vehicles"]
                )

            m = pattern_summary_frames.search(line)
            if m:
                current_run["processed_frames"] = int(m.group(1))
            m = pattern_summary_time.search(line)
            if m:
                current_run["processing_time"] = float(m.group(1))
            m = pattern_summary_fps.search(line)
            if m:
                current_run["avg_fps"] = float(m.group(1))
            m = pattern_summary_vio.search(line)
            if m:
                current_run["violations"] = int(m.group(1))

    if current_run:
        runs.append(current_run)

    return jsonify({"runs": runs})


# ── API: config ──────────────────────────────────────────────
@app.route("/api/config")
def api_config():
    if CONFIG_PATH.exists():
        return CONFIG_PATH.read_text(encoding="utf-8"), 200, {"Content-Type": "text/plain; charset=utf-8"}
    return "config not found", 404


# ── API: sample images list ──────────────────────────────────
@app.route("/api/sample_images")
def api_sample_images():
    images = []
    if WEITING_DIR.exists():
        for f in sorted(WEITING_DIR.iterdir()):
            if f.suffix.lower() in (".jpg", ".jpeg", ".png"):
                images.append(f.name)
    return jsonify({"images": images[:30]})


# ── API: data images list ────────────────────────────────────
@app.route("/api/data_images")
def api_data_images():
    img_dir = BASE_DIR / "data" / "images"
    images = []
    if img_dir.exists():
        for f in sorted(img_dir.iterdir()):
            if f.suffix.lower() in (".jpg", ".jpeg", ".png"):
                images.append(f.name)
    return jsonify({"images": images[:30]})


# ── API: available videos ────────────────────────────────────
@app.route("/api/videos")
def api_videos():
    result_videos = []
    test_videos = []
    if OUTPUT_DIR.exists():
        for f in OUTPUT_DIR.iterdir():
            if f.suffix.lower() in (".mp4", ".avi", ".mov"):
                result_videos.append(f.name)
    if TEST_DIR.exists():
        for f in TEST_DIR.iterdir():
            if f.suffix.lower() in (".mp4", ".avi", ".mov"):
                test_videos.append(f.name)
    return jsonify({"result_videos": sorted(result_videos), "test_videos": sorted(test_videos)})


if __name__ == "__main__":
    print("=" * 60)
    print("  无人机视频斑马线违停检测系统 - Web 展示界面")
    print("  访问: http://127.0.0.1:5000")
    print("=" * 60)
    # use_reloader=False：避免双进程导致后台推理线程状态错乱
    app.run(debug=True, host="0.0.0.0", port=5000, use_reloader=False)
