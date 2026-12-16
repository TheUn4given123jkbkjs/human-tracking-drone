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
    Bộ trích xuất vector đặc trưng 512-D chuẩn hóa L2 từ crop BGR dùng OSNet-x0.25 (WP41).
    - Trên CUDA: dùng `torch.cuda.CUDAGraph` cho các bucket cố định `B ∈ {1, 2, 4}` (padding + chunk),
      thực hiện BGR->RGB + normalize ImageNet trực tiếp từ `uint8` trên GPU -> cắt độ trễ từ
      `5–8 ms` (và loại bỏ hoàn toàn stall JIT `384–754 ms`) xuống `~1.5–2.0 ms`, đầu ra bit-exact.
    - Fallback tự động: CUDA FP16+CUDAGraph -> CUDA FP16/FP32 eager -> CPU FP32.
    """

    INPUT_H = 256
    INPUT_W = 128
    GRAPH_BUCKETS = (1, 2, 4)
    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
    STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

    def __init__(
        self,
        weights_path: str | Path,
        device: str = "auto",
        use_fp16: bool = True,
        use_cuda_graph: bool = True,
    ):
        self.weights_path = Path(weights_path)
        self.feature_dim = 512
        self._lock = threading.Lock()
        self.available = False
        self.device_label = "cpu"
        self.use_fp16 = False
        self.use_cuda_graph = False
        self.model: Optional[OSNet] = None
        self.device = torch.device("cpu")
        self._graphs = {}  # B -> (graph, static_u8, static_out, pinned_cpu_u8)
        self._gpu_mean: Optional[torch.Tensor] = None
        self._gpu_inv_std: Optional[torch.Tensor] = None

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
        clean_sd = {}
        for k, v in sd.items():
            nk = k[7:] if k.startswith("module.") else k
            if nk.startswith("classifier."):
                continue
            clean_sd[nk] = v

        missing, _ = model.load_state_dict(clean_sd, strict=False)
        if missing:
            raise RuntimeError(
                f"Trọng số OSNet-x0.25 thiếu {len(missing)} khóa backbone: {missing[:5]}"
            )
        model.eval()

        # Precision Fallback Chain: CUDA FP16 (+CUDAGraph) -> CUDA FP32 -> CPU FP32
        loaded = False
        self._use_channels_last = False
        if want_cuda:
            for try_half in ([True, False] if use_fp16 else [False]):
                try:
                    dev = torch.device("cuda:0")
                    dtype = torch.float16 if try_half else torch.float32
                    m = model.to(dev)
                    m = m.half() if try_half else m.float()
                    m = m.to(memory_format=torch.channels_last)
                    self.model = m
                    self.device = dev
                    self.use_fp16 = try_half
                    self._use_channels_last = True
                    # Chuẩn hóa ImageNet ngay trên GPU trên tensor BGR uint8 (đảo kênh B,G,R -> R,G,B)
                    self._gpu_mean = torch.tensor(
                        [0.485, 0.456, 0.406], device=dev, dtype=dtype
                    ).view(1, 3, 1, 1)
                    self._gpu_inv_std = torch.tensor(
                        [1.0 / (255.0 * 0.229), 1.0 / (255.0 * 0.224), 1.0 / (255.0 * 0.225)],
                        device=dev,
                        dtype=dtype,
                    ).view(1, 3, 1, 1)
                    self._gpu_mean_over_std = (
                        torch.tensor([0.485 / 0.229, 0.456 / 0.224, 0.406 / 0.225], device=dev, dtype=dtype)
                        .view(1, 3, 1, 1)
                    )

                    # Warmup kiểm tra chạy được trên GPU
                    with torch.inference_mode():
                        test_u8 = torch.zeros((1, self.INPUT_H, self.INPUT_W, 3), device=dev, dtype=torch.uint8)
                        _ = self._forward_gpu_u8(test_u8)
                    torch.cuda.synchronize(dev)

                    graph_tag = ""
                    if use_cuda_graph:
                        if self._capture_cuda_graphs(dev):
                            self.use_cuda_graph = True
                            graph_tag = "+CUDAGraph"

                    self.device_label = (
                        f"cuda:0 (FP16{graph_tag})" if try_half else f"cuda:0 (FP32{graph_tag})"
                    )
                    loaded = True
                    break
                except Exception:
                    self._graphs.clear()
                    self.use_cuda_graph = False
                    continue

        if not loaded:
            self.device = torch.device("cpu")
            self.model = model.to(self.device).float()
            self.use_fp16 = False
            self.use_cuda_graph = False
            self._use_channels_last = False
            self.device_label = "cpu (FP32)"

        self.available = True

    def _forward_gpu_u8(self, inp_bgr_u8: torch.Tensor) -> torch.Tensor:
        """Nhận tensor CUDA BGR uint8 (B, H, W, 3) -> RGB FP16/FP32 normalize -> 512-D L2-norm."""
        dtype = torch.float16 if self.use_fp16 else torch.float32
        # Flip BGR->RGB + permute NHWC->NCHW + normalize 1 bước trên GPU
        x = inp_bgr_u8.flip(-1).permute(0, 3, 1, 2).to(dtype=dtype)
        x = x * self._gpu_inv_std - self._gpu_mean_over_std
        if self._use_channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        emb = self.model(x).float()
        return F.normalize(emb, p=2, dim=1)

    def _capture_cuda_graphs(self, dev: torch.device) -> bool:
        """Capture sẵn CUDA Graph cho các bucket batch (1, 2, 4) để replay 324 leaf modules trong 1 lần launch."""
        self._graphs.clear()
        try:
            cap_stream = torch.cuda.Stream(device=dev)
            for b in self.GRAPH_BUCKETS:
                static_u8 = torch.zeros((b, self.INPUT_H, self.INPUT_W, 3), device=dev, dtype=torch.uint8)
                pinned_cpu = torch.empty((b, self.INPUT_H, self.INPUT_W, 3), dtype=torch.uint8, pin_memory=True)
                # Warmup trên capture stream trước khi record graph
                cap_stream.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.stream(cap_stream), torch.inference_mode():
                    for _ in range(3):
                        _ = self._forward_gpu_u8(static_u8)
                torch.cuda.current_stream(dev).wait_stream(cap_stream)
                torch.cuda.synchronize(dev)

                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=cap_stream), torch.inference_mode():
                    static_out = self._forward_gpu_u8(static_u8)
                torch.cuda.synchronize(dev)
                self._graphs[b] = (g, static_u8, static_out, pinned_cpu)
            return True
        except Exception:
            self._graphs.clear()
            return False

    def _preprocess_crops_cpu(self, crops: Sequence[np.ndarray]) -> np.ndarray:
        """Nhánh CPU fallback: resize 256×128, BGR->RGB, chuẩn hóa ImageNet thành NCHW float32."""
        n = len(crops)
        batch = np.empty((n, 3, self.INPUT_H, self.INPUT_W), dtype=np.float32)
        for i, crop in enumerate(crops):
            resized = cv2.resize(crop, (self.INPUT_W, self.INPUT_H), interpolation=cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
            batch[i] = rgb.transpose(2, 0, 1)
        batch = (batch - self.MEAN) / self.STD
        return batch

    def _run_cuda_chunk(self, crops_chunk: Sequence[np.ndarray]) -> np.ndarray:
        """Chạy 1 chunk (<= 4 crops) bằng CUDA Graph bucket phù hợp nhất (1, 2 hoặc 4)."""
        n = len(crops_chunk)
        bucket = 1 if n == 1 else (2 if n == 2 else 4)
        g, static_u8, static_out, pinned_cpu = self._graphs[bucket]
        buf_np = pinned_cpu.numpy()
        for i, crop in enumerate(crops_chunk):
            cv2.resize(crop, (self.INPUT_W, self.INPUT_H), dst=buf_np[i], interpolation=cv2.INTER_LINEAR)
        static_u8.copy_(pinned_cpu, non_blocking=True)
        g.replay()
        return static_out[:n].cpu().numpy().astype(np.float32, copy=True)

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

        with self._lock:
            if self.use_cuda_graph and self._graphs:
                chunks_out: List[np.ndarray] = []
                max_b = self.GRAPH_BUCKETS[-1]
                for start in range(0, len(valid_crops), max_b):
                    chunks_out.append(self._run_cuda_chunk(valid_crops[start : start + max_b]))
                emb_np = np.concatenate(chunks_out, axis=0) if len(chunks_out) > 1 else chunks_out[0]
            elif self.device.type == "cuda":
                u8_np = np.empty((len(valid_crops), self.INPUT_H, self.INPUT_W, 3), dtype=np.uint8)
                for i, crop in enumerate(valid_crops):
                    cv2.resize(crop, (self.INPUT_W, self.INPUT_H), dst=u8_np[i], interpolation=cv2.INTER_LINEAR)
                with torch.inference_mode():
                    inp_u8 = torch.from_numpy(u8_np).to(self.device, non_blocking=False)
                    emb = self._forward_gpu_u8(inp_u8)
                    emb_np = emb.cpu().numpy().astype(np.float32)
            else:
                batch_np = self._preprocess_crops_cpu(valid_crops)
                with torch.inference_mode():
                    inp = torch.from_numpy(batch_np).to(self.device)
                    emb = self.model(inp).float()
                    emb = F.normalize(emb, p=2, dim=1)
                    emb_np = emb.cpu().numpy().astype(np.float32)

        for pos, orig_idx in enumerate(valid_indices):
            out[orig_idx] = emb_np[pos]
        return out

    def extract(self, crop: np.ndarray) -> np.ndarray:
        """Trích xuất 1 crop BGR duy nhất."""
        return self.extract_batch([crop])[0]
