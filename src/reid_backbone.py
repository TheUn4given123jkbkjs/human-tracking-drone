"""
Module mạng trích xuất đặc trưng Re-ID nhẹ tự chủ: OSNet-x0.25 (Omni-Scale Network).

Cơ sở khoa học:
- Zhou et al., "Omni-Scale Feature Learning for Person Re-Identification", ICCV 2019
  (arXiv:1905.00953). Biến thể `osnet_x0_25` (~0.2M tham số, ~0.08 GFLOPs tại 256×128),
  huấn luyện trên MSMT17 (1.041 danh tính, đa điều kiện ánh sáng trong nhà & ngoài trời).
- Cài đặt thuần PyTorch tương thích 100% state_dict chính thức từ `deep-person-reid` / BoxMOT,
  không phụ thuộc thư viện `torchreid` ngoài.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple
import threading

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class _ConvLayer(nn.Module):
    """Conv2d -> BatchNorm2d -> ReLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        groups: int = 1,
    ):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            bias=False,
            groups=groups,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class _Conv1x1(nn.Module):
    """Pointwise 1×1 Conv -> BatchNorm2d -> ReLU."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1, groups: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, 1, stride=stride, padding=0, bias=False, groups=groups
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class _Conv1x1Linear(nn.Module):
    """Pointwise 1×1 Conv -> BatchNorm2d (không ReLU)."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 1, stride=stride, padding=0, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(self.conv(x))


class _LightConv3x3(nn.Module):
    """Lightweight 3×3 convolution: 1×1 pointwise + 3×3 depthwise + BN + ReLU."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 1, stride=1, padding=0, bias=False)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, 3, stride=1, padding=1, bias=False, groups=out_channels
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.bn(x)
        return self.relu(x)


class _ChannelGate(nn.Module):
    """Unified Aggregation Gate (AG) gán trọng số động theo kênh cho các luồng đa tỷ lệ."""

    def __init__(self, in_channels: int, reduction: int = 16):
        super().__init__()
        mid_channels = max(1, in_channels // reduction)
        self.global_avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=True)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(mid_channels, in_channels, kernel_size=1, bias=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.global_avgpool(x)
        w = self.relu(self.fc1(w))
        w = self.sigmoid(self.fc2(w))
        return x * w


class _OSBlock(nn.Module):
    """Omni-Scale Residual Building Block (4 nhánh 1..4 lớp LightConv3x3 + ChannelGate)."""

    def __init__(self, in_channels: int, out_channels: int, bottleneck_reduction: int = 4):
        super().__init__()
        mid_channels = out_channels // bottleneck_reduction
        self.conv1 = _Conv1x1(in_channels, mid_channels)
        self.conv2a = _LightConv3x3(mid_channels, mid_channels)
        self.conv2b = nn.Sequential(
            _LightConv3x3(mid_channels, mid_channels),
            _LightConv3x3(mid_channels, mid_channels),
        )
        self.conv2c = nn.Sequential(
            _LightConv3x3(mid_channels, mid_channels),
            _LightConv3x3(mid_channels, mid_channels),
            _LightConv3x3(mid_channels, mid_channels),
        )
        self.conv2d = nn.Sequential(
            _LightConv3x3(mid_channels, mid_channels),
            _LightConv3x3(mid_channels, mid_channels),
            _LightConv3x3(mid_channels, mid_channels),
            _LightConv3x3(mid_channels, mid_channels),
        )
        self.gate = _ChannelGate(mid_channels)
        self.conv3 = _Conv1x1Linear(mid_channels, out_channels)
        self.downsample = (
            _Conv1x1Linear(in_channels, out_channels) if in_channels != out_channels else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        x1 = self.conv1(x)
        x2a = self.conv2a(x1)
        x2b = self.conv2b(x1)
        x2c = self.conv2c(x1)
        x2d = self.conv2d(x1)
        x2 = self.gate(x2a) + self.gate(x2b) + self.gate(x2c) + self.gate(x2d)
        x3 = self.conv3(x2)
        if self.downsample is not None:
            identity = self.downsample(identity)
        return F.relu(x3 + identity, inplace=True)


class OSNet(nn.Module):
    """Kiến trúc OSNet chuẩn tương thích state_dict chính thức của `torchreid`."""

    def __init__(
        self,
        channels: Tuple[int, int, int, int] = (16, 64, 96, 128),
        layers: Tuple[int, int, int] = (2, 2, 2),
        feature_dim: int = 512,
    ):
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.conv1 = _ConvLayer(3, channels[0], kernel_size=7, stride=2, padding=3)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.conv2 = self._make_layer(channels[0], channels[1], layers[0], reduce_spatial_size=True)
        self.conv3 = self._make_layer(channels[1], channels[2], layers[1], reduce_spatial_size=True)
        self.conv4 = self._make_layer(channels[2], channels[3], layers[2], reduce_spatial_size=False)
        self.conv5 = _Conv1x1(channels[3], channels[3])
        self.global_avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels[3], self.feature_dim),
            nn.BatchNorm1d(self.feature_dim),
        )

    @staticmethod
    def _make_layer(
        in_channels: int,
        out_channels: int,
        num_blocks: int,
        reduce_spatial_size: bool,
    ) -> nn.Sequential:
        layers: List[nn.Module] = [_OSBlock(in_channels, out_channels)]
        for _ in range(1, num_blocks):
            layers.append(_OSBlock(out_channels, out_channels))
        if reduce_spatial_size:
            layers.append(
                nn.Sequential(
                    _Conv1x1(out_channels, out_channels),
                    nn.AvgPool2d(kernel_size=2, stride=2),
                )
            )
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.maxpool(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)
        v = self.global_avgpool(x).flatten(1)
        v = self.fc(v)
        return v


def build_osnet_x0_25() -> OSNet:
    """Khởi tạo mạng OSNet-x0.25 (512-D embedding)."""
    return OSNet(channels=(16, 64, 96, 128), layers=(2, 2, 2), feature_dim=512)


class OSNetReIDExtractor:
    """
    Bộ trích xuất vector đặc trưng 512-D chuẩn hóa L2 từ crop BGR dùng OSNet-x0.25.
    Hỗ trợ chạy theo batch với fallback tự động: CUDA FP16 -> CUDA FP32 -> CPU FP32.
    """

    INPUT_H = 256
    INPUT_W = 128
    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
    STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

    def __init__(
        self,
        weights_path: str | Path,
        device: str = "auto",
        use_fp16: bool = True,
    ):
        self.weights_path = Path(weights_path)
        self.feature_dim = 512
        self._lock = threading.Lock()
        self.available = False
        self.device_label = "cpu"
        self.use_fp16 = False
        self.model: Optional[OSNet] = None
        self.device = torch.device("cpu")

        if not self.weights_path.is_file():
            return

        if device == "auto":
            want_cuda = torch.cuda.is_available()
        else:
            want_cuda = str(device).lower().startswith("cuda") or str(device).isdigit()
            want_cuda = want_cuda and torch.cuda.is_available()

        model = build_osnet_x0_25()
        ckpt = torch.load(str(self.weights_path), map_location="cpu", weights_only=False)
        sd = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        # Loại bỏ khóa classifier (1041 lớp MSMT17) hoặc tiền tố module. nếu có
        clean_sd = {}
        for k, v in sd.items():
            nk = k[7:] if k.startswith("module.") else k
            if nk.startswith("classifier."):
                continue
            clean_sd[nk] = v

        missing, unexpected = model.load_state_dict(clean_sd, strict=False)
        if missing:
            raise RuntimeError(
                f"Trọng số OSNet-x0.25 thiếu {len(missing)} khóa backbone: {missing[:5]}"
            )
        model.eval()

        # Precision Fallback Chain: CUDA FP16 (TorchScript+channels_last) -> CUDA FP32 -> CPU FP32
        loaded = False
        self._use_channels_last = False
        if want_cuda:
            for try_half in ([True, False] if use_fp16 else [False]):
                try:
                    dev = torch.device("cuda:0")
                    m = model.to(dev)
                    m = m.half() if try_half else m.float()
                    m = m.to(memory_format=torch.channels_last)
                    dummy = torch.zeros(
                        (1, 3, self.INPUT_H, self.INPUT_W),
                        device=dev,
                        dtype=torch.float16 if try_half else torch.float32,
                    ).to(memory_format=torch.channels_last)
                    with torch.inference_mode():
                        try:
                            traced = torch.jit.trace(m, dummy, check_trace=False)
                            traced = torch.jit.optimize_for_inference(torch.jit.freeze(traced))
                            _ = traced(dummy)
                            self.model = traced
                            jit_tag = "+JIT"
                        except Exception:
                            _ = m(dummy)
                            self.model = m
                            jit_tag = ""
                    self.device = dev
                    self.use_fp16 = try_half
                    self._use_channels_last = True
                    self.device_label = (
                        f"cuda:0 (FP16{jit_tag})" if try_half else f"cuda:0 (FP32{jit_tag})"
                    )
                    loaded = True
                    break
                except Exception:
                    continue

        if not loaded:
            self.device = torch.device("cpu")
            self.model = model.to(self.device).float()
            self.use_fp16 = False
            self._use_channels_last = False
            self.device_label = "cpu (FP32)"

        self.available = True

    def _preprocess_crops(self, crops: Sequence[np.ndarray]) -> np.ndarray:
        """Resize 256×128, chuyển BGR->RGB, chuẩn hóa ImageNet thành tensor NCHW float32."""
        n = len(crops)
        batch = np.empty((n, 3, self.INPUT_H, self.INPUT_W), dtype=np.float32)
        for i, crop in enumerate(crops):
            resized = cv2.resize(
                crop, (self.INPUT_W, self.INPUT_H), interpolation=cv2.INTER_LINEAR
            )
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
            batch[i] = rgb.transpose(2, 0, 1)
        batch = (batch - self.MEAN) / self.STD
        return batch

    def extract_batch(self, crops: Sequence[np.ndarray]) -> List[np.ndarray]:
        """Trích xuất hàng loạt vector 512-D chuẩn hóa L2 cho danh sách ảnh crop BGR."""
        if not crops:
            return []
        if not self.available or self.model is None:
            return [np.zeros(self.feature_dim, dtype=np.float32) for _ in crops]

        valid_indices: List[int] = []
        valid_crops: List[np.ndarray] = []
        for idx, c in enumerate(crops):
            if c is not None and c.size > 0 and c.shape[0] >= 4 and c.shape[1] >= 4:
                valid_indices.append(idx)
                valid_crops.append(c)

        out = [np.zeros(self.feature_dim, dtype=np.float32) for _ in crops]
        if not valid_crops:
            return out

        batch_np = self._preprocess_crops(valid_crops)
        with self._lock:
            with torch.inference_mode():
                inp = torch.from_numpy(batch_np).to(self.device, non_blocking=False)
                if self.use_fp16:
                    inp = inp.half()
                if self._use_channels_last:
                    inp = inp.to(memory_format=torch.channels_last)
                emb = self.model(inp).float()
                emb = F.normalize(emb, p=2, dim=1)
                emb_np = emb.cpu().numpy().astype(np.float32)

        for pos, orig_idx in enumerate(valid_indices):
            out[orig_idx] = emb_np[pos]
        return out

    def extract(self, crop: np.ndarray) -> np.ndarray:
        """Trích xuất 1 crop BGR duy nhất."""
        return self.extract_batch([crop])[0]
