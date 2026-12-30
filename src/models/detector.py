"""
Tầng Model — Phát hiện đối tượng người từ UAV sử dụng kiến trúc YOLO26 Native NMS-Free.
Tự động khám phá động các mô hình từ thư mục models/ (Dynamic Model Discovery).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
import torch

from src.config import (
    DEFAULT_CONF,
    DEFAULT_DEVICE,
    DEFAULT_END2END,
    DEFAULT_IMGSZ,
    DEFAULT_IOU,
    DEFAULT_MODEL,
    DetectorConfig,
    PROJECT_ROOT,
    resolve_models_dir,
)

os.environ.setdefault("YOLO_CONFIG_DIR", str((PROJECT_ROOT / "Ultralytics").resolve()))
from ultralytics import YOLO

PERSON_CLASS_NAMES = {"person", "pedestrian", "people", "human", "người", "nguoi"}


class UAVDetector:
    """
    Lớp đóng gói mô hình phát hiện người từ UAV (UAV Human Detector).
    Cơ chế Dynamic Discovery: Tự động quét các thư mục trong models/ mà không cần hardcode alias.
    Hỗ trợ tự động hạ cấp Precision an toàn: GPU FP16 -> GPU FP32 -> CPU FP32.
    """

    def __init__(
        self,
        model_path: str = DEFAULT_MODEL,
        conf_thresh: float = DEFAULT_CONF,
        iou_thresh: float = DEFAULT_IOU,
        imgsz: int = DEFAULT_IMGSZ,
        device: str = DEFAULT_DEVICE,
        use_fp16: bool = False,
        end2end: bool = DEFAULT_END2END,
        models_dir: Optional[str | Path] = None,
    ):
        self._explicit_models_dir: Optional[str | Path] = models_dir
        self.models_dir: Path = resolve_models_dir(models_dir)
        self.model_name, self.model_path = self._resolve_model(model_path, models_dir=models_dir)
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.imgsz = imgsz
        self.end2end = bool(end2end)
        if str(device).lower() != "cpu" and not torch.cuda.is_available():
            print("[!] [UAVDetector] Không phát hiện GPU CUDA khả dụng -> Tự động chuyển sang CPU FP32.")
            self.device = "cpu"
        else:
            self.device = device
        self.use_fp16 = bool(use_fp16) and (str(self.device).lower() != "cpu")

        self.model = self._load_model()
        self.person_classes: Optional[List[int]] = self._detect_person_classes()

    @classmethod
    def from_config(cls, cfg: DetectorConfig) -> "UAVDetector":
        """Khởi tạo nhanh UAVDetector từ DetectorConfig đã kiểm chứng."""
        if not isinstance(cfg, DetectorConfig):
            raise TypeError(f"Expected DetectorConfig, got {type(cfg).__name__}")
        return cls(
            model_path=cfg.model,
            conf_thresh=cfg.conf,
            iou_thresh=cfg.iou,
            imgsz=cfg.imgsz,
            device=cfg.device,
            use_fp16=cfg.use_fp16,
            end2end=cfg.end2end,
            models_dir=cfg.models_dir,
        )

    @property
    def backend_label(self) -> str:
        """Nhãn phần cứng & độ chính xác đang vận hành (GPU FP16 / GPU FP32 / CPU FP32)."""
        if str(self.device).lower() == "cpu":
            return "CPU FP32"
        return "GPU FP16" if self.use_fp16 else "GPU FP32"

    def _detect_person_classes(self) -> Optional[List[int]]:
        """Nếu mô hình có nhiều lớp (ví dụ COCO 80 lớp), tự lọc đúng các lớp người."""
        names = getattr(self.model, "names", None)
        if not isinstance(names, dict) or len(names) <= 1:
            return None
        matched = [idx for idx, nm in names.items() if str(nm).strip().casefold() in PERSON_CLASS_NAMES]
        return matched if matched else None

    def _fallback_precision(self) -> bool:
        """Hạ cấp độ chính xác an toàn: GPU FP16 -> GPU FP32 -> CPU FP32."""
        if str(self.device).lower() == "cpu":
            return False
        prev = self.backend_label
        if self.use_fp16:
            self.use_fp16 = False
        else:
            self.device = "cpu"
        logging.warning("[UAVDetector] %s lỗi thực thi -> Tự động hạ cấp sang %s", prev, self.backend_label)
        print(f"[!] [UAVDetector] {prev} lỗi -> Tự động chuyển sang {self.backend_label}.")
        self.model = self._load_model()
        return True

    @staticmethod
    def list_models(models_dir: Optional[str | Path] = None) -> Dict[str, str]:
        """Quét động thư mục models/ (an toàn theo CWD & UAVEYES_MODELS_DIR) trả về {tên: đường_dẫn_best_pt}."""
        available: Dict[str, str] = {}
        primary = resolve_models_dir(models_dir)
        roots: List[Path] = [primary]
        if models_dir is None and not os.environ.get("UAVEYES_MODELS_DIR", "").strip():
            project_models = (PROJECT_ROOT / "models").resolve()
            if project_models not in roots:
                roots.append(project_models)
        for root in roots:
            if not root.is_dir():
                continue
            for sub in sorted(root.iterdir()):
                if sub.is_dir() and sub.name not in available:
                    best_pt = sub / "weights" / "best.pt"
                    if best_pt.is_file():
                        available[sub.name] = str(best_pt.resolve())
        return available

    def _resolve_model(
        self, query: str, models_dir: Optional[str | Path] = None
    ) -> Tuple[str, str]:
        """Phân giải tên thư mục mô hình trong models/ hoặc đường dẫn trực tiếp tới file .pt."""
        raw = str(query).strip()
        resolved_dir = resolve_models_dir(models_dir)
        p = Path(raw).expanduser()
        if not p.is_file() and not p.is_absolute():
            p_models = resolved_dir / raw
            if p_models.is_file():
                p = p_models
            else:
                p_root = PROJECT_ROOT / raw
                if p_root.is_file():
                    p = p_root
        if p.is_file() and p.suffix.lower() == ".pt":
            name = p.parent.parent.name if p.parent.name == "weights" else p.stem
            return name, str(p.resolve())

        available = self.list_models(models_dir=models_dir)
        if raw in available:
            return raw, available[raw]

        avail_list = "\n".join([f"  • {m}" for m in available.keys()])
        raise ValueError(
            f"\n[!] Tên mô hình không hợp lệ: '{raw}'.\n"
            f"Vui lòng chỉ định đúng một trong các mô hình có sẵn trong '{resolved_dir}':\n{avail_list}\n"
            f"Hoặc truyền đường dẫn trực tiếp tới file trọng số .pt."
        )

    def _load_model(self) -> YOLO:
        """Nạp trọng số YOLO26 và áp cờ Native NMS-Free (`one2one` vs `one2many`) trước khi tạo predictor."""
        mode_tag = "Native NMS-Free (one2one)" if self.end2end else "Legacy NMS (one2many)"
        print(f"[*] [UAVDetector] Nạp trọng số: {self.model_path} [{mode_tag}]")
        model = YOLO(self.model_path)
        inner = getattr(model, "model", None)
        layers = getattr(inner, "model", None) if inner is not None else None
        head = layers[-1] if layers is not None and len(layers) > 0 else None
        if head is not None and hasattr(head, "one2one_cv2"):
            head._end2end = bool(self.end2end)
            inner.end2end = bool(self.end2end)
        return model

    @property
    def num_parameters(self) -> int:
        """Số lượng tham số của mô hình."""
        try:
            return sum(p.numel() for p in self.model.model.parameters())
        except Exception:
            if "yolo26s" in self.model_name:
                return 9465567
            return 3082751 if "seg" in self.model_name else 2533886

    def _run_with_precision_fallback(
        self,
        method_name: str,
        frame: np.ndarray,
        extra_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Any:
        """Thực thi `model.predict` / `model.track` kèm tự động hạ cấp Precision an toàn."""
        while True:
            try:
                kwargs: Dict[str, Any] = {
                    "source": frame,
                    "conf": self.conf_thresh,
                    "iou": self.iou_thresh,
                    "imgsz": self.imgsz,
                    "device": self.device,
                    "half": self.use_fp16,
                    "verbose": False,
                }
                if extra_kwargs:
                    kwargs.update(extra_kwargs)
                if self.person_classes is not None:
                    kwargs["classes"] = self.person_classes
                fn: Callable[..., Any] = getattr(self.model, method_name)
                return fn(**kwargs)[0]
            except (AssertionError, RuntimeError, NotImplementedError):
                if not self._fallback_precision():
                    raise

    def predict(self, frame: np.ndarray) -> Any:
        """Chạy dự đoán nhận diện trên một khung hình."""
        return self._run_with_precision_fallback("predict", frame)

    def track_safe(self, frame: np.ndarray, tracker_cfg: str, persist: bool = True) -> Any:
        """Chạy suy luận + bám vết an toàn với cơ chế fallback GPU FP16 -> GPU FP32 -> CPU FP32."""
        return self._run_with_precision_fallback(
            "track", frame, {"persist": persist, "tracker": tracker_cfg}
        )
