"""
CrosswalkNet: Enhanced YOLOv8-OBB for Crosswalk Detection in Aerial Images
===========================================================================
Based on: "CrosswalkNet: An Optimized Deep Learning Framework for Pedestrian
Crosswalk Detection in Aerial Images" (arXiv:2506.07885)

Key architectural enhancements:
  1. Dual-branch SPPF  — parallel max-pooling + soft-pooling
  2. Soft-CBAM          — attention with soft-pooling (replaces avg-pooling)
  3. Cosine annealing   — learning rate schedule (handled in training script)

Usage:
    from modules.crosswalknet import build_crosswalknet
    model = build_crosswalknet(model_size='l', pretrained=True)
    model.train(data='obb_dataset/dataset.yaml', epochs=80, ...)
"""

import logging
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


# ============================================================
# Soft-Pooling (Stergiou et al., ICCV 2021)
# ============================================================

class SoftPool2d(nn.Module):
    """Soft-pooling: exponentially weighted average over the pooling window.

    SoftPool(x) = sum(x * exp(x)) / sum(exp(x))
    Retains more information than max-pooling while preserving spatial invariance.
    """

    def __init__(self, kernel_size=5, stride=1, padding=2):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x):
        x_exp = torch.exp(torch.clamp(x, max=30.0))
        numerator = F.avg_pool2d(
            x * x_exp, self.kernel_size, self.stride, self.padding,
        )
        denominator = F.avg_pool2d(
            x_exp, self.kernel_size, self.stride, self.padding,
        )
        return numerator / (denominator + 1e-8)


# ============================================================
# Dual-branch SPPF (CrosswalkNet, Eq.1-3)
# ============================================================

class DualBranchSPPF(nn.Module):
    """Dual-branch Spatial Pyramid Pooling – Fast.

    Combines max-pooling and soft-pooling cascades to capture both
    sharp features and contextual information.

    F_max  = Concat(x, MaxPool(x), MaxPool^2(x), MaxPool^3(x))
    F_soft = Concat(x, SoftPool(x), SoftPool^2(x), SoftPool^3(x))
    output = Conv2(Concat(F_max, F_soft))
    """

    def __init__(self, c1, c2, k=5):
        super().__init__()
        from ultralytics.nn.modules.conv import Conv

        c_ = c1 // 2
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * 8, c2, 1, 1)
        self.maxpool = nn.MaxPool2d(
            kernel_size=k, stride=1, padding=k // 2,
        )
        self.softpool = SoftPool2d(
            kernel_size=k, stride=1, padding=k // 2,
        )

    def forward(self, x):
        x = self.cv1(x)

        m1 = self.maxpool(x)
        m2 = self.maxpool(m1)
        m3 = self.maxpool(m2)

        s1 = self.softpool(x)
        s2 = self.softpool(s1)
        s3 = self.softpool(s2)

        return self.cv2(torch.cat([x, m1, m2, m3, x, s1, s2, s3], dim=1))


# ============================================================
# Soft-CBAM (CrosswalkNet, Eq.4 + Figs.3-4)
# ============================================================

class SoftCBAM(nn.Module):
    """Soft Convolutional Block Attention Module.

    Applies channel attention then spatial attention sequentially.
    Replaces standard AvgPool with SoftPool in both branches to
    preserve more discriminative features.
    """

    def __init__(self, channels, reduction=16):
        super().__init__()
        c_mid = max(channels // reduction, 8)

        self.channel_mlp = nn.Sequential(
            nn.Linear(channels, c_mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(c_mid, channels, bias=False),
        )

        self.spatial_conv = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm2d(1),
        )

    @staticmethod
    def _global_soft_pool(x):
        """Global soft-pooling: softmax-weighted sum over spatial dims."""
        B, C, H, W = x.shape
        flat = x.view(B, C, -1)
        weights = F.softmax(flat, dim=-1)
        return (flat * weights).sum(dim=-1)

    @staticmethod
    def _channel_soft_pool(x):
        """Soft-pooling across channels (spatial attention branch)."""
        weights = F.softmax(x, dim=1)
        return (x * weights).sum(dim=1, keepdim=True)

    def forward(self, x):
        # --- Channel Attention ---
        ca_max = F.adaptive_max_pool2d(x, 1).flatten(1)
        ca_soft = self._global_soft_pool(x)
        ca = torch.sigmoid(
            self.channel_mlp(ca_max) + self.channel_mlp(ca_soft),
        )
        x = x * ca.unsqueeze(-1).unsqueeze(-1)

        # --- Spatial Attention ---
        sa_max = x.max(dim=1, keepdim=True)[0]
        sa_soft = self._channel_soft_pool(x)
        sa = torch.sigmoid(
            self.spatial_conv(torch.cat([sa_max, sa_soft], dim=1)),
        )
        x = x * sa

        return x


# ============================================================
# C2f + SoftCBAM wrapper (drop-in replacement for neck C2f)
# ============================================================

class C2fWithCBAM(nn.Module):
    """Transparent wrapper: runs C2f then SoftCBAM.

    Preserves the same input/output shape so layer indices and
    skip connections in YOLOv8 remain unchanged.
    """

    def __init__(self, c2f_module, cbam_module):
        super().__init__()
        self.c2f = c2f_module
        self.cbam = cbam_module

    def forward(self, x):
        return self.cbam(self.c2f(x))


# ============================================================
# Model builder: surgical modification of YOLOv8-OBB
# ============================================================

def add_p2_head(model):
    """Add P2 (stride-4) detection head to an existing YOLOv8-OBB model.

    YOLOv8 default detects at P3/P4/P5 (strides 8/16/32).
    This loads the equivalent P2-head YAML variant (yolov8X-obb-p2)
    which adds a stride-4 feature map for small object detection,
    then transfers compatible weights from the original model.
    """
    from ultralytics import YOLO

    task_info = model.model.yaml if hasattr(model.model, "yaml") else {}
    model_variant = task_info.get("yaml_file", "")

    import shutil
    p2_yaml_base = os.path.join(os.path.dirname(__file__), "yolov8-obb-p2.yaml")
    for size in ("n", "s", "m", "l", "x"):
        if f"yolov8{size}" in str(model_variant) or f"v8{size}" in str(model_variant):
            p2_yaml_sized = os.path.join(
                os.path.dirname(__file__), f"yolov8{size}-obb-p2.yaml",
            )
            shutil.copy2(p2_yaml_base, p2_yaml_sized)
            print(f"  [P2 Head] Loading yolov8{size}-obb-p2")
            p2_model = YOLO(p2_yaml_sized)

            src_sd = model.model.state_dict()
            dst_sd = p2_model.model.state_dict()
            transferred = 0
            for k, v in src_sd.items():
                if k in dst_sd and dst_sd[k].shape == v.shape:
                    dst_sd[k] = v
                    transferred += 1
            p2_model.model.load_state_dict(dst_sd)
            print(f"  [P2 Head] Transferred {transferred}/{len(src_sd)} layers")
            return p2_model

    logger.warning("无法确定模型尺寸，跳过 P2 head")
    return model


def build_crosswalknet(model_size="m", pretrained=True, p2_head=False):
    """Build CrosswalkNet by modifying a YOLOv8-OBB model.

    1. Replaces backbone SPPF with DualBranchSPPF
    2. Wraps neck C2f blocks with SoftCBAM attention
    3. (Optional) Adds P2 small-object detection head

    Args:
        model_size: YOLOv8 variant — 'n', 's', 'm' (default), 'l', 'x'
        pretrained: load official pretrained weights before modification
        p2_head: add P2 stride-4 detection head for small objects

    Returns:
        Modified ultralytics YOLO model ready for training.
    """
    from ultralytics import YOLO

    model_name = f"yolov8{model_size}-obb"
    p2_yaml_base = os.path.join(os.path.dirname(__file__), "yolov8-obb-p2.yaml")

    if p2_head:
        import shutil
        p2_yaml_sized = os.path.join(
            os.path.dirname(__file__), f"yolov8{model_size}-obb-p2.yaml",
        )
        shutil.copy2(p2_yaml_base, p2_yaml_sized)
        print(f"\n{'='*60}")
        print(f"  CrosswalkNet + P2 Head  (base: {model_name}-p2)")
        print(f"{'='*60}")
        model = YOLO(p2_yaml_sized)
        if pretrained:
            pretrained_model = YOLO(f"{model_name}.pt")
            src_sd = pretrained_model.model.state_dict()
            dst_sd = model.model.state_dict()
            transferred = 0
            for k, v in src_sd.items():
                if k in dst_sd and dst_sd[k].shape == v.shape:
                    dst_sd[k] = v
                    transferred += 1
            model.model.load_state_dict(dst_sd)
            print(f"  [P2 Head] Pretrained weights: {transferred}/{len(dst_sd)} layers")
    else:
        source = f"{model_name}.pt" if pretrained else f"{model_name}.yaml"
        print(f"\n{'='*60}")
        print(f"  CrosswalkNet  (base: {model_name})")
        print(f"{'='*60}")
        model = YOLO(source)

    layers = model.model.model

    # --- 1. Replace SPPF → DualBranchSPPF ---
    sppf_replaced = False
    for i, m in enumerate(layers):
        if type(m).__name__ == "SPPF":
            c1 = m.cv1.conv.in_channels
            c2 = m.cv2.conv.out_channels
            k = m.m.kernel_size
            k = k if isinstance(k, int) else k[0]

            new_sppf = DualBranchSPPF(c1, c2, k)
            new_sppf.cv1.load_state_dict(m.cv1.state_dict())

            for attr in ("i", "f", "type"):
                if hasattr(m, attr):
                    setattr(new_sppf, attr, getattr(m, attr))

            layers[i] = new_sppf
            sppf_replaced = True
            print(f"  [Layer {i:2d}] SPPF → DualBranchSPPF  "
                  f"(c1={c1}, c2={c2}, k={k})")
            break

    if not sppf_replaced:
        logger.warning("未找到 SPPF 层，跳过 DualBranchSPPF 替换")

    # --- 2. Wrap neck C2f → C2f + SoftCBAM ---
    NECK_START = 10
    cbam_count = 0
    for i, m in enumerate(layers):
        if i < NECK_START:
            continue
        if type(m).__name__ == "C2f":
            c_out = m.cv2.conv.out_channels
            wrapped = C2fWithCBAM(m, SoftCBAM(c_out))

            for attr in ("i", "f", "type"):
                if hasattr(m, attr):
                    setattr(wrapped, attr, getattr(m, attr))

            layers[i] = wrapped
            cbam_count += 1
            print(f"  [Layer {i:2d}] C2f → C2f + SoftCBAM  "
                  f"(channels={c_out})")

    print(f"\n  Summary: DualBranchSPPF={'OK' if sppf_replaced else 'SKIP'}, "
          f"SoftCBAM×{cbam_count}"
          f"{', P2-Head=OK' if p2_head else ''}")
    print(f"{'='*60}\n")

    return model
