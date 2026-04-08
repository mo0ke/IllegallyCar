# DroneParking — 无人机视频斑马线违停检测系统

基于 **YOLOv8**（车辆检测 + 斑马线 OBB 检测）、**可选视频稳像**、**多参照物相对位移追踪** 与 **违停时间判定** 的无人机视角违停检测系统。提供 **Flask Web 界面** 用于上传视频、实时 MJPEG 预览与统计。

## 功能特性

- **车辆检测**：YOLOv8 实时检测（如 `yolov8l.pt` / `yolov8n.pt` 等，见配置）
- **斑马线检测**：自训练 **YOLOv8-OBB** 模型；可选 **CrosswalkNet** 增强骨干（`modules/crosswalknet.py`）
- **斑马线误检抑制（可选）**：`crosswalk_verification` — 几何先验 + **二阶段 ResNet 分类** + **跨帧时序确认**（`modules/crosswalk_verification.py`）
- **视频稳像**：OpenCV 特征匹配稳像（可选 Stabilo 引擎）
- **多目标追踪**：IOU Tracker + RANSAC/光流背景估计 + 多尺度窗口 + 状态机，判定运动/静止
- **违停判定**：静止状态下斑马线停留时间达到阈值则告警
- **轨迹可视化**：方向色轮、Catmull-Rom 平滑、HUD
- **地理配准**：像素轨迹 → 地理坐标（可选）
- **Web 展示**：`web_app.py` — 上传视频、启动/停止推理、MJPEG 流、违停与轨迹 API

## 项目结构（核心）

```
├── main.py                      # CLI 主程序：单视频 / 批处理
├── web_app.py                   # Flask Web：实时推理与静态页
├── inference_runner.py          # 后台线程推理，供 Web MJPEG / SSE
├── download.py                  # 辅助下载脚本（若使用）
├── config/
│   └── default_config.yaml      # 默认配置（检测、稳像、追踪、违停、斑马线后处理等）
├── modules/
│   ├── detection.py             # YOLO 检测器、追踪器、违停判定
│   ├── crosswalk_verification.py # 斑马线二阶段分类 + 时序滤波
│   ├── stabilization.py
│   ├── preprocessing.py
│   ├── visualization.py
│   ├── georeferencing.py
│   ├── crosswalknet.py
│   └── yolov8*-obb-p2.yaml
├── templates/                   # Web HTML
├── static/                      # Web 静态资源
├── tools/
│   ├── crop_crosswalks.py       # 遥感/矢量裁剪 OBB 训练数据
│   ├── crop_verifier_positive.py  # 从 OBB 标注裁切二阶段正样本
│   ├── train_crosswalk_verifier.py # 训练斑马线二分类器（ImageFolder）
│   ├── export_tensorrt.py       # 导出 ONNX / 尝试 TensorRT（视环境而定）
│   ├── benchmark_inference.py   # PT vs ONNX 延迟对比脚本
│   └── validate_geodata.py
├── train_yolov8.py
├── train_yolov8_obb.py
├── requirements.txt
└── sample_zones.json
```

## 环境安装

```bash
pip install -r requirements.txt
```

可选：`pip install stabilo`（若使用 Stabilo 稳像）。

## 快速开始

### 命令行处理视频

```bash
python main.py --video input.mp4 --config config/default_config.yaml

# 指定模型与设备（路径以你本机为准）
python main.py --video input.mp4 --vehicle-model yolov8l.pt --crosswalk-model path/to/best.pt --device 0

# 关闭稳像
python main.py --video input.mp4 --no-stabilize

# 批处理目录下所有 mp4/avi/mov
python main.py --video videos/ --batch --output results/
```

### Web 界面

```bash
python web_app.py
```

浏览器访问：`http://127.0.0.1:5000`（建议使用 `use_reloader=False` 时的单进程模式，避免后台推理状态错乱）。

### 配置说明

主要参数在 `config/default_config.yaml`：

| 模块 | 说明 |
|------|------|
| `detection` | `vehicle_model`、`crosswalk_model`、`conf_threshold`、`device`、**`half`**（GPU FP16） |
| `crosswalk_verification` | 二阶段分类器路径、几何约束、时序确认帧数 |
| `stabilization` | 是否稳像及特征点参数 |
| `tracking` | IOU、光流、RANSAC、多尺度运动判定 |
| `violation` | `min_stay_time` 等 |

## 训练与数据工具

```bash
# OBB / CrosswalkNet 训练
python train_yolov8_obb.py --data your_dataset.yaml --epochs 300

# 二阶段分类（目录需含 train/val 下 negative、positive 子文件夹）
python tools/train_crosswalk_verifier.py --data-dir data/crosswalk_verifier -o runs/cw_verify

# 从 OBB 数据集裁切正样本到 data/crosswalk_verifier/.../positive
python tools/crop_verifier_positive.py --src obb_dataset_new --out data/crosswalk_verifier
```

## 模型与权重

本仓库 **仅包含源码与配置**，不包含任何 `.pt` / 数据集 / 训练输出目录。克隆后本地需自行放置权重或训练生成。

**`.gitignore` 已忽略** `*.pt`、`*.onnx`、`*.engine`、`runs/`、`data/` 等。请自行下载或训练：

- **车辆**：Ultralytics 预训练名（如 `yolov8l.pt`）首次运行会自动拉取
- **斑马线**：使用 `train_yolov8_obb.py` 训练得到 `best.pt`
- **二阶段分类器**：`tools/train_crosswalk_verifier.py` 产出 `runs/cw_verify/best.pt`，在 `crosswalk_verification.classifier.model_path` 中填写

## 依赖（摘要）

- Python ≥ 3.8  
- `ultralytics`、`torch`/`torchvision`、`opencv-python`、`numpy`、`pyyaml`、`scipy`、`flask`、`imageio-ffmpeg`

## 许可证与声明

使用第三方数据与模型时请遵守相应许可；若用于公开视频，请注意隐私与合规。
