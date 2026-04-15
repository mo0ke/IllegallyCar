# DroneParking — 无人机违停检测系统

基于 YOLOv8 的无人机视角违停检测系统，提供 CLI 与 Web 两种使用方式。  
当前版本已收敛为两套追踪方案：

- `iou`：原始 IOU 关联 + 原始运动判定链
- `yolov8_tracking`：YOLO+tracker 关联 + 简化运动判定链（A/B 可选，默认 B）

---

## 核心能力

- 车辆检测：YOLOv8
- 斑马线检测：YOLOv8-OBB（可叠加二阶段 `crosswalk_verification`）
- 违停判定：
  - 仅对“静止”车辆累计停留时间
  - **车辆框与斑马线框有交集** 即视为进入斑马线区域（非中心点规则）
- Web 实时监测：
  - 上传视频 / RTSP / 摄像头
  - 实时画面与统计
  - 支持两侧面板折叠的控制台布局

---

## 目录（核心）

```text
main.py
web_app.py
inference_runner.py
config/default_config.yaml
modules/
  detection.py
  visualization.py
  stabilization.py
  preprocessing.py
  crosswalk_verification.py
templates/index.html
requirements.txt
```

---

## 安装

```bash
pip install -r requirements.txt
```

---

## 快速开始

### 1) CLI

```bash
# 单视频
python main.py --video test/final_clear.mp4

# 指定追踪方案（仅 iou / yolov8_tracking）
python main.py --video test/final_clear.mp4 --track-method yolov8_tracking
python main.py --video test/final_clear.mp4 --track-method iou

# 批处理目录
python main.py --video test/ --batch --output drone_output
```

### 2) Web

```bash
python web_app.py
```

浏览器访问：`http://127.0.0.1:5000`

---

## 追踪与动静判定说明

### `tracking.method = iou`

- 使用项目原始 IOU 关联
- 使用原始 RANSAC/多尺度/状态机运动判定链

### `tracking.method = yolov8_tracking`

- 使用 YOLO + tracker 的外部 `track_id` 关联
- 使用简化运动判定 `_compute_presence_motion()`
- 通过 `tracking.yolov8_tracking.motion_variant` 切换：
  - `A`：窗口位移 + 双阈值
  - `B`：A + 车群中位位移补偿（默认）

---

## 关键配置（`config/default_config.yaml`）

```yaml
tracking:
  method: yolov8_tracking
  yolov8_tracking:
    tracker: bytetrack.yaml
    motion_variant: B
    window_frames: 8
    min_track_age: 6
    start_px: 11.0
    stop_px: 6.0
    b_median_margin_px: 2.0
    b_min_tracks_for_median: 4
  max_age: 12
```

```yaml
visualization:
  show_lost_tracks: true
  max_lost_display_frames: 2
```

---

## 输出结果

每次运行会在输出目录生成：

- `result.mp4`：可视化结果视频
- `trajectories.csv`：像素轨迹
- `violation_report.json`：违停事件报告

---

## 说明

- 本仓库不包含训练权重与数据集，请按本地路径配置模型文件。
- 使用第三方数据与模型请遵守对应许可证。  

---

## 版本变更记录

### 2026-04（当前）

- **追踪方案收敛**
  - 从多方案并行（`bytetrack/botsort/deepsort`）收敛为两套：`iou` 与 `yolov8_tracking`
  - CLI/Web/API 入口同步仅保留以上两种方法

- **`yolov8_tracking` 运动判定重构**
  - 由“有轨迹即 MOVING”升级为可配置的 A/B 判定：
    - A：窗口位移 + 双阈值
    - B：A + 车群中位位移补偿（默认）
  - 新增 `window_frames/start_px/stop_px` 等参数

- **违停区域判定规则更新**
  - 从“车辆中心点在斑马线内”改为“车辆框与斑马线框有交集即可进入判定”

- **可视化拖尾与闪烁折中优化**
  - 新增 `show_lost_tracks` 与 `max_lost_display_frames`
  - 支持“短时丢检保留、长时丢检隐藏”的中和策略

- **Web 实时监测页布局优化**
  - 控制台卡片化
  - 三栏比例优化与中间画面优先
  - 新增左右面板折叠按钮（控制台风格）

- **依赖与文档清理**
  - 移除不再使用的 `deep-sort-realtime` 依赖
  - README 同步为当前方案与参数说明
