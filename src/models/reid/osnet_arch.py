"""
Tầng Model — Kiến trúc mạng Re-ID nhẹ tự chủ: OSNet-x0.25 & OSNet-AIN-x1.0 (Zhou et al., ICCV 2019 / TPAMI 2021).
Hỗ trợ SPReID / PRGP Mask-Weighted Spatial Pooling trên `conv5 (16×8)` dùng chung.
"""

from __future__ import annotations

from typing import List, Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F

PART_STRIPS: Tuple[Tuple[int, int], ...] = ((0, 5), (5, 11), (11, 16))


def _masked_spatial_pool(
    x: torch.Tensor,
    global_avgpool: nn.Module,
    fc: nn.Module,
    spatial_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """SPReID / PRGP Mask-Weighted Spatial Pooling trên `conv5 (16×8)` — giữ RGB đầu vào nguyên bản."""
    if spatial_mask is not None:
        m = spatial_mask.to(dtype=x.dtype)
        denom = m.sum(dim=(2, 3)).clamp_min(1e-4)
        v = (x * m).sum(dim=(2, 3)) / denom
    else:
        v = global_avgpool(x).flatten(1)
    return fc(v)


def _masked_spatial_pool_with_parts(
    x: torch.Tensor,
    global_avgpool: nn.Module,
    fc: nn.Module,
    spatial_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-pass Global + 3-Part `conv5 (16×8)` Mask-Weighted Pooling (bit-exact global)."""
    g_emb = _masked_spatial_pool(x, global_avgpool, fc, spatial_mask)
    part_list: List[torch.Tensor] = []
    vis_list: List[torch.Tensor] = []
    for r0, r1 in PART_STRIPS:
        xs = x[:, :, r0:r1, :]
        if spatial_mask is not None:
            ms = spatial_mask[:, :, r0:r1, :].to(dtype=x.dtype)
            vis_s = ms.float().mean(dim=(2, 3)).squeeze(1).clamp(0.0, 1.0)
            vs = (xs * ms).sum(dim=(2, 3)) / ms.sum(dim=(2, 3)).clamp_min(1e-4)
        else:
            vis_s = torch.ones((x.shape[0],), device=x.device, dtype=torch.float32)
            vs = xs.mean(dim=(2, 3))
        part_list.append(fc(vs))
        vis_list.append(vis_s)
    part_embs = torch.stack(part_list, dim=1)
    part_vis = torch.stack(vis_list, dim=1)
    return g_emb, part_embs, part_vis


class _ConvLayer(nn.Module):
    """Conv2d -> (InstanceNorm2d | BatchNorm2d) -> ReLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        groups: int = 1,
        IN: bool = False,
    ):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=False, groups=groups
        )
        self.bn = nn.InstanceNorm2d(out_channels, affine=True) if IN else nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class _Conv1x1(nn.Module):
    """Pointwise 1×1 Conv -> BatchNorm2d -> ReLU."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1, groups: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 1, stride=stride, padding=0, bias=False, groups=groups)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class _Conv1x1Linear(nn.Module):
    """Pointwise 1×1 Conv -> tùy chọn BatchNorm2d (không ReLU)."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1, bn: bool = True):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 1, stride=stride, padding=0, bias=False)
        self.bn = nn.BatchNorm2d(out_channels) if bn else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        return self.bn(x) if self.bn is not None else x


class _LightConv3x3(nn.Module):
    """Lightweight 3×3 convolution: 1×1 pointwise + 3×3 depthwise + BN + ReLU."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 1, stride=1, padding=0, bias=False)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, stride=1, padding=1, bias=False, groups=out_channels)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv2(self.conv1(x))))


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
        w = self.sigmoid(self.fc2(self.relu(self.fc1(self.global_avgpool(x)))))
        return x * w


class _OSBlock(nn.Module):
    """Omni-Scale Residual Building Block (4 nhánh 1..4 lớp LightConv3x3 + ChannelGate)."""

    def __init__(self, in_channels: int, out_channels: int, bottleneck_reduction: int = 4):
        super().__init__()
        mid = out_channels // bottleneck_reduction
        self.conv1 = _Conv1x1(in_channels, mid)
        self.conv2a = _LightConv3x3(mid, mid)
        self.conv2b = nn.Sequential(_LightConv3x3(mid, mid), _LightConv3x3(mid, mid))
        self.conv2c = nn.Sequential(_LightConv3x3(mid, mid), _LightConv3x3(mid, mid), _LightConv3x3(mid, mid))
        self.conv2d = nn.Sequential(
            _LightConv3x3(mid, mid), _LightConv3x3(mid, mid), _LightConv3x3(mid, mid), _LightConv3x3(mid, mid)
        )
        self.gate = _ChannelGate(mid)
        self.conv3 = _Conv1x1Linear(mid, out_channels)
        self.downsample = _Conv1x1Linear(in_channels, out_channels) if in_channels != out_channels else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.downsample(x) if self.downsample is not None else x
        x1 = self.conv1(x)
        x2 = (
            self.gate(self.conv2a(x1))
            + self.gate(self.conv2b(x1))
            + self.gate(self.conv2c(x1))
            + self.gate(self.conv2d(x1))
        )
        return F.relu(self.conv3(x2) + identity, inplace=True)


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
        self.fc = nn.Sequential(nn.Linear(channels[3], self.feature_dim), nn.BatchNorm1d(self.feature_dim))

    @staticmethod
    def _make_layer(in_channels: int, out_channels: int, num_blocks: int, reduce_spatial_size: bool) -> nn.Sequential:
        blocks: List[nn.Module] = [_OSBlock(in_channels, out_channels)]
        for _ in range(1, num_blocks):
            blocks.append(_OSBlock(out_channels, out_channels))
        if reduce_spatial_size:
            blocks.append(nn.Sequential(_Conv1x1(out_channels, out_channels), nn.AvgPool2d(kernel_size=2, stride=2)))
        return nn.Sequential(*blocks)

    def forward(
        self,
        x: torch.Tensor,
        spatial_mask: Optional[torch.Tensor] = None,
        return_parts: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        x = self.conv5(self.conv4(self.conv3(self.conv2(self.maxpool(self.conv1(x))))))
        if return_parts:
            return _masked_spatial_pool_with_parts(x, self.global_avgpool, self.fc, spatial_mask)
        return _masked_spatial_pool(x, self.global_avgpool, self.fc, spatial_mask)


class _LightConvStream(nn.Module):
    """Chuỗi 1..T lớp LightConv3x3 tương thích state_dict `conv2.{t}.layers.{k}` của OSNet-AIN."""

    def __init__(self, in_channels: int, out_channels: int, depth: int):
        super().__init__()
        layers = [_LightConv3x3(in_channels, out_channels)]
        for _ in range(depth - 1):
            layers.append(_LightConv3x3(out_channels, out_channels))
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class _OSBlockAIN(nn.Module):
    """Omni-Scale Block cho OSNet-AIN (`IN_in=True` dùng InstanceNorm2d, Zhou et al. TPAMI 2021)."""

    def __init__(self, in_channels: int, out_channels: int, bottleneck_reduction: int = 4, IN_in: bool = False):
        super().__init__()
        mid = out_channels // bottleneck_reduction
        self.conv1 = _Conv1x1(in_channels, mid)
        self.conv2 = nn.ModuleList([_LightConvStream(mid, mid, depth=t) for t in range(1, 5)])
        self.gate = _ChannelGate(mid)
        self.conv3 = _Conv1x1Linear(mid, out_channels, bn=not IN_in)
        self.downsample = _Conv1x1Linear(in_channels, out_channels, bn=True) if in_channels != out_channels else None
        self.IN = nn.InstanceNorm2d(out_channels, affine=True) if IN_in else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.downsample(x) if self.downsample is not None else x
        x1 = self.conv1(x)
        x2 = self.gate(self.conv2[0](x1))
        for branch in self.conv2[1:]:
            x2 = x2 + self.gate(branch(x1))
        x3 = self.conv3(x2)
        if self.IN is not None:
            x3 = self.IN(x3)
        return F.relu(x3 + identity, inplace=True)


class OSNetAIN(nn.Module):
    """Kiến trúc OSNet-AIN-x1.0 (2.2M params, +12.3% cross-domain mAP) tương thích `osnet_ain_x1_0_msmt17`."""

    def __init__(self, feature_dim: int = 512):
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.conv1 = _ConvLayer(3, 64, kernel_size=7, stride=2, padding=3, IN=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.conv2 = nn.Sequential(_OSBlockAIN(64, 256, IN_in=True), _OSBlockAIN(256, 256, IN_in=True))
        self.pool2 = nn.Sequential(_Conv1x1(256, 256), nn.AvgPool2d(kernel_size=2, stride=2))
        self.conv3 = nn.Sequential(_OSBlockAIN(256, 384, IN_in=False), _OSBlockAIN(384, 384, IN_in=True))
        self.pool3 = nn.Sequential(_Conv1x1(384, 384), nn.AvgPool2d(kernel_size=2, stride=2))
        self.conv4 = nn.Sequential(_OSBlockAIN(384, 512, IN_in=True), _OSBlockAIN(512, 512, IN_in=False))
        self.conv5 = _Conv1x1(512, 512)
        self.global_avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(nn.Linear(512, self.feature_dim), nn.BatchNorm1d(self.feature_dim))

    def forward(
        self,
        x: torch.Tensor,
        spatial_mask: Optional[torch.Tensor] = None,
        return_parts: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        x = self.conv5(self.conv4(self.pool3(self.conv3(self.pool2(self.conv2(self.maxpool(self.conv1(x))))))))
        if return_parts:
            return _masked_spatial_pool_with_parts(x, self.global_avgpool, self.fc, spatial_mask)
        return _masked_spatial_pool(x, self.global_avgpool, self.fc, spatial_mask)


def build_osnet_x0_25() -> OSNet:
    """Khởi tạo mạng OSNet-x0.25 (512-D embedding)."""
    return OSNet(channels=(16, 64, 96, 128), layers=(2, 2, 2), feature_dim=512)


def build_osnet_ain_x1_0() -> OSNetAIN:
    """Khởi tạo mạng OSNet-AIN-x1.0 (512-D embedding, +12.3% cross-domain mAP)."""
    return OSNetAIN(feature_dim=512)
