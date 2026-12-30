"""
Tầng Model — Bộ thực thi OSNet Re-ID với CUDA Graph (`B ∈ {1, 2, 4}`), Pinned Memory,
chuẩn hóa `uint8` trực tiếp trên GPU và chuỗi hạ cấp Precision an toàn (`FP16 -> FP32 -> CPU`).
"""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.reid.osnet_arch import build_osnet_ain_x1_0, build_osnet_x0_25

_OSNET_CACHE: Dict[Tuple[str, str, bool], "OSNetReIDExtractor"] = {}


def get_cached_osnet(weights_path: str, device: str = "auto", use_fp16: bool = True) -> Optional["OSNetReIDExtractor"]:
    """Lấy hoặc nạp thực thể OSNet dùng chung theo đường dẫn trọng số (không nạp trùng VRAM)."""
    key = (str(Path(weights_path).resolve()) if weights_path else "", str(device), bool(use_fp16))
    ext = _OSNET_CACHE.get(key)
    if ext is not None and ext.available:
        return ext
    try:
        ext = OSNetReIDExtractor(weights_path=weights_path, device=device, use_fp16=use_fp16)
        if ext.available:
            _OSNET_CACHE[key] = ext
            return ext
    except Exception as exc:
        print(f"[!] [AppearanceFeatureExtractor] Không thể nạp OSNet ({exc}); dùng Foreground-Masked CIELAB fallback.")
    return None


class OSNetReIDExtractor:
    """Bộ trích xuất vector đặc trưng 512-D chuẩn hóa L2 từ crop BGR dùng OSNet / OSNet-AIN (CUDA Graph)."""

    INPUT_H = 256
    INPUT_W = 128
    FEAT_H = 16
    FEAT_W = 8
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
        self.arch_name = "osnet_x0_25"
        self._lock = threading.Lock()
        self.available = False
        self.device_label = "cpu"
        self.use_fp16 = False
        self.use_cuda_graph = False
        self.model: Optional[nn.Module] = None
        self.device = torch.device("cpu")
        self._graphs: Dict[int, Tuple] = {}
        self._gpu_inv_std: Optional[torch.Tensor] = None
        self._gpu_mean_over_std: Optional[torch.Tensor] = None
        self._use_channels_last = False

        if not self.weights_path.is_file():
            return
        model = self._load_backbone_from_ckpt()
        want_cuda = torch.cuda.is_available() and (
            device == "auto" or str(device).lower().startswith("cuda") or str(device).isdigit()
        )
        self._init_runtime_device(model, want_cuda=want_cuda, use_fp16=use_fp16, use_cuda_graph=use_cuda_graph)
        self.available = True

    def _load_backbone_from_ckpt(self) -> nn.Module:
        ckpt = torch.load(str(self.weights_path), map_location="cpu", weights_only=False)
        sd = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        clean_sd = {
            (k[7:] if k.startswith("module.") else k): v
            for k, v in sd.items()
            if not (k[7:] if k.startswith("module.") else k).startswith("classifier.")
        }
        if "pool2.0.conv.weight" in clean_sd or "conv2.0.IN.weight" in clean_sd:
            model: nn.Module = build_osnet_ain_x1_0()
            self.arch_name = "osnet_ain_x1_0"
        else:
            model = build_osnet_x0_25()
            self.arch_name = "osnet_x0_25"

        missing, _ = model.load_state_dict(clean_sd, strict=False)
        if missing:
            raise RuntimeError(f"Trọng số {self.arch_name} thiếu {len(missing)} khóa backbone: {missing[:5]}")
        model.eval()
        return model

    def _init_runtime_device(
        self,
        model: nn.Module,
        want_cuda: bool,
        use_fp16: bool,
        use_cuda_graph: bool,
    ) -> None:
        if want_cuda:
            for try_half in ([True, False] if use_fp16 else [False]):
                try:
                    dev = torch.device("cuda:0")
                    dtype = torch.float16 if try_half else torch.float32
                    m = (model.to(dev).half() if try_half else model.to(dev).float()).to(
                        memory_format=torch.channels_last
                    )
                    self.model, self.device, self.use_fp16, self._use_channels_last = m, dev, try_half, True
                    self._gpu_inv_std = torch.tensor(
                        [1.0 / (255.0 * 0.229), 1.0 / (255.0 * 0.224), 1.0 / (255.0 * 0.225)],
                        device=dev, dtype=dtype,
                    ).view(1, 3, 1, 1)
                    self._gpu_mean_over_std = torch.tensor(
                        [0.485 / 0.229, 0.456 / 0.224, 0.406 / 0.225], device=dev, dtype=dtype
                    ).view(1, 3, 1, 1)

                    with torch.inference_mode():
                        test_u8 = torch.zeros((1, self.INPUT_H, self.INPUT_W, 3), device=dev, dtype=torch.uint8)
                        test_m = torch.ones((1, 1, self.FEAT_H, self.FEAT_W), device=dev, dtype=torch.float32)
                        _ = self._forward_gpu_u8_with_parts(test_u8, test_m)
                    torch.cuda.synchronize(dev)

                    graph_tag = ""
                    if use_cuda_graph and self._capture_cuda_graphs(dev):
                        self.use_cuda_graph = True
                        graph_tag = "+CUDAGraph"
                    prec = "FP16" if try_half else "FP32"
                    self.device_label = f"{self.arch_name}:cuda:0 ({prec}{graph_tag})"
                    return
                except Exception:
                    self._graphs.clear()
                    self.use_cuda_graph = False

        self.device = torch.device("cpu")
        self.model = model.to(self.device).float()
        self.use_fp16 = self.use_cuda_graph = self._use_channels_last = False
        self.device_label = f"{self.arch_name}:cpu (FP32)"

    def _prep_gpu_u8(self, inp_bgr_u8: torch.Tensor) -> torch.Tensor:
        assert self.model is not None and self._gpu_inv_std is not None and self._gpu_mean_over_std is not None
        dtype = torch.float16 if self.use_fp16 else torch.float32
        x = inp_bgr_u8.flip(-1).permute(0, 3, 1, 2).to(dtype=dtype)
        x = x * self._gpu_inv_std - self._gpu_mean_over_std
        return x.contiguous(memory_format=torch.channels_last) if self._use_channels_last else x

    def _forward_gpu_u8(self, inp_bgr_u8: torch.Tensor, spatial_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self._prep_gpu_u8(inp_bgr_u8)
        assert self.model is not None
        emb = self.model(x, spatial_mask=spatial_mask).float()
        return F.normalize(emb, p=2, dim=1)

    def _forward_gpu_u8_with_parts(
        self,
        inp_bgr_u8: torch.Tensor,
        spatial_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self._prep_gpu_u8(inp_bgr_u8)
        assert self.model is not None
        g, p, vis = self.model(x, spatial_mask=spatial_mask, return_parts=True)
        g_n = F.normalize(g.float(), p=2, dim=1)
        p_n = F.normalize(p.float(), p=2, dim=2)
        out_all = torch.cat([g_n.unsqueeze(1), p_n], dim=1)
        return out_all, vis.float()

    def _capture_cuda_graphs(self, dev: torch.device) -> bool:
        self._graphs.clear()
        try:
            cap_stream = torch.cuda.Stream(device=dev)
            for b in self.GRAPH_BUCKETS:
                static_u8 = torch.zeros((b, self.INPUT_H, self.INPUT_W, 3), device=dev, dtype=torch.uint8)
                static_mask = torch.ones((b, 1, self.FEAT_H, self.FEAT_W), device=dev, dtype=torch.float32)
                pinned_cpu = torch.empty((b, self.INPUT_H, self.INPUT_W, 3), dtype=torch.uint8, pin_memory=True)
                pinned_mask = torch.ones((b, 1, self.FEAT_H, self.FEAT_W), dtype=torch.float32, pin_memory=True)

                cap_stream.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.stream(cap_stream), torch.inference_mode():
                    for _ in range(3):
                        _ = self._forward_gpu_u8_with_parts(static_u8, static_mask)
                torch.cuda.current_stream(dev).wait_stream(cap_stream)
                torch.cuda.synchronize(dev)

                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=cap_stream), torch.inference_mode():
                    static_out_all, static_vis = self._forward_gpu_u8_with_parts(static_u8, static_mask)
                torch.cuda.synchronize(dev)
                self._graphs[b] = (g, static_u8, static_mask, static_out_all, static_vis, pinned_cpu, pinned_mask)
            return True
        except Exception:
            self._graphs.clear()
            return False

    @classmethod
    def _prepare_spatial_mask_16x8(cls, mask: Optional[np.ndarray]) -> np.ndarray:
        if mask is None or getattr(mask, "size", 0) == 0:
            return np.ones((cls.FEAT_H, cls.FEAT_W), dtype=np.float32)
        m = np.asarray(mask, dtype=np.float32)
        if m.ndim == 3:
            m = m[:, :, 0]
        if m.max() > 1.5:
            m = m * (1.0 / 255.0)
        if m.shape != (cls.FEAT_H, cls.FEAT_W):
            m = cv2.resize(m, (cls.FEAT_W, cls.FEAT_H), interpolation=cv2.INTER_AREA)
        m = np.clip(m, 0.0, 1.0)
        return np.ones((cls.FEAT_H, cls.FEAT_W), dtype=np.float32) if float(m.mean()) < 0.08 else m

    def _preprocess_crops_cpu(self, crops: Sequence[np.ndarray]) -> np.ndarray:
        batch = np.empty((len(crops), 3, self.INPUT_H, self.INPUT_W), dtype=np.float32)
        for i, crop in enumerate(crops):
            resized = cv2.resize(crop, (self.INPUT_W, self.INPUT_H), interpolation=cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
            batch[i] = rgb.transpose(2, 0, 1)
        return (batch - self.MEAN) / self.STD

    def _run_cuda_chunk(
        self,
        crops_chunk: Sequence[np.ndarray],
        masks_chunk: Optional[Sequence[Optional[np.ndarray]]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        n = len(crops_chunk)
        bucket = 1 if n == 1 else (2 if n == 2 else 4)
        g, static_u8, static_mask, static_out_all, static_vis, pinned_cpu, pinned_mask = self._graphs[bucket]
        buf_np, mask_np = pinned_cpu.numpy(), pinned_mask.numpy()
        for i, crop in enumerate(crops_chunk):
            cv2.resize(crop, (self.INPUT_W, self.INPUT_H), dst=buf_np[i], interpolation=cv2.INTER_LINEAR)
            m_in = masks_chunk[i] if (masks_chunk is not None and i < len(masks_chunk)) else None
            mask_np[i, 0] = self._prepare_spatial_mask_16x8(m_in)
        if n < bucket:
            mask_np[n:bucket, 0] = 1.0
        static_u8.copy_(pinned_cpu, non_blocking=True)
        static_mask.copy_(pinned_mask, non_blocking=True)
        g.replay()
        out_all = static_out_all[:n].cpu().numpy().astype(np.float32, copy=True)
        out_vis = static_vis[:n].cpu().numpy().astype(np.float32, copy=True)
        return out_all, out_vis

    def _forward_valid_crops_with_parts(
        self,
        valid_crops: List[np.ndarray],
        valid_masks: List[Optional[np.ndarray]],
        has_any_mask: bool,
    ) -> Tuple[np.ndarray, np.ndarray]:
        assert self.model is not None
        if self.use_cuda_graph and self._graphs:
            max_b = self.GRAPH_BUCKETS[-1]
            pairs = [
                self._run_cuda_chunk(
                    valid_crops[s : s + max_b],
                    valid_masks[s : s + max_b] if has_any_mask else None,
                )
                for s in range(0, len(valid_crops), max_b)
            ]
            if len(pairs) == 1:
                return pairs[0]
            return (
                np.concatenate([p[0] for p in pairs], axis=0),
                np.concatenate([p[1] for p in pairs], axis=0),
            )

        if self.device.type == "cuda":
            u8_np = np.empty((len(valid_crops), self.INPUT_H, self.INPUT_W, 3), dtype=np.uint8)
            m_np = np.ones((len(valid_crops), 1, self.FEAT_H, self.FEAT_W), dtype=np.float32)
            for i, crop in enumerate(valid_crops):
                cv2.resize(crop, (self.INPUT_W, self.INPUT_H), dst=u8_np[i], interpolation=cv2.INTER_LINEAR)
                if has_any_mask and valid_masks[i] is not None:
                    m_np[i, 0] = self._prepare_spatial_mask_16x8(valid_masks[i])
            with torch.inference_mode():
                inp_u8 = torch.from_numpy(u8_np).to(self.device, non_blocking=False)
                inp_m = torch.from_numpy(m_np).to(self.device, non_blocking=False) if has_any_mask else None
                out_all, vis = self._forward_gpu_u8_with_parts(inp_u8, inp_m)
                return out_all.cpu().numpy().astype(np.float32), vis.cpu().numpy().astype(np.float32)

        batch_np = self._preprocess_crops_cpu(valid_crops)
        m_np_cpu = None
        if has_any_mask:
            m_np_cpu = np.ones((len(valid_crops), 1, self.FEAT_H, self.FEAT_W), dtype=np.float32)
            for i, m in enumerate(valid_masks):
                if m is not None:
                    m_np_cpu[i, 0] = self._prepare_spatial_mask_16x8(m)
        with torch.inference_mode():
            inp = torch.from_numpy(batch_np).to(self.device)
            inp_m = torch.from_numpy(m_np_cpu).to(self.device) if m_np_cpu is not None else None
            g, p, vis = self.model(inp, spatial_mask=inp_m, return_parts=True)
            g_n = F.normalize(g.float(), p=2, dim=1)
            p_n = F.normalize(p.float(), p=2, dim=2)
            out_all = torch.cat([g_n.unsqueeze(1), p_n], dim=1)
            return out_all.cpu().numpy().astype(np.float32), vis.float().cpu().numpy().astype(np.float32)

    def extract_batch_with_parts(
        self,
        crops: Sequence[np.ndarray],
        masks: Optional[Sequence[Optional[np.ndarray]]] = None,
    ) -> Tuple[List[np.ndarray], List[Optional[np.ndarray]], List[Optional[np.ndarray]]]:
        """Trích xuất đồng thời Global 512-D, 3 Part Tokens `(3, 512)` và Visibility `(3,)` trong 1 pass."""
        if not crops:
            return [], [], []
        globals_out: List[np.ndarray] = [np.zeros(self.feature_dim, dtype=np.float32) for _ in crops]
        parts_out: List[Optional[np.ndarray]] = [None for _ in crops]
        vis_out: List[Optional[np.ndarray]] = [None for _ in crops]
        if not self.available or self.model is None:
            return globals_out, parts_out, vis_out

        valid_indices: List[int] = []
        valid_crops: List[np.ndarray] = []
        valid_masks: List[Optional[np.ndarray]] = []
        has_any_mask = False
        for idx, c in enumerate(crops):
            if c is not None and c.size > 0 and c.shape[0] >= 4 and c.shape[1] >= 4:
                valid_indices.append(idx)
                valid_crops.append(c)
                m = masks[idx] if (masks is not None and idx < len(masks)) else None
                valid_masks.append(m)
                has_any_mask = has_any_mask or (m is not None)
        if not valid_crops:
            return globals_out, parts_out, vis_out

        with self._lock:
            all_np, vis_np = self._forward_valid_crops_with_parts(valid_crops, valid_masks, has_any_mask)
        for pos, orig_idx in enumerate(valid_indices):
            globals_out[orig_idx] = all_np[pos, 0].copy()
            parts_out[orig_idx] = all_np[pos, 1:].copy()
            vis_out[orig_idx] = vis_np[pos].copy()
        return globals_out, parts_out, vis_out

    def extract_batch(
        self,
        crops: Sequence[np.ndarray],
        masks: Optional[Sequence[Optional[np.ndarray]]] = None,
    ) -> List[np.ndarray]:
        """Trích xuất hàng loạt vector 512-D chuẩn hóa L2 cho danh sách crop BGR (hỗ trợ SPReID conv5 mask)."""
        return self.extract_batch_with_parts(crops, masks=masks)[0]

    def extract(self, crop: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
        """Trích xuất 1 crop BGR duy nhất (tùy chọn kèm conv5 spatial mask)."""
        return self.extract_batch([crop], masks=[mask] if mask is not None else None)[0]
