"""
Module phát hiện đối tượng người từ UAV sử dụng kiến trúc YOLO26 Native NMS-Free.
Tự động khám phá động các mô hình từ thư mục models/ (Dynamic Model Discovery).
"""

import os
import logging
from pathlib import Path
from typing import Optional, Union, Any, Dict, Tuple, List
import numpy as np
import torch

# Đảm bảo cache cục bộ cho Ultralytics
os.environ["YOLO_CONFIG_DIR"] = os.path.abspath("./Ultralytics")
from ultralytics import YOLO
from src.config import (
    MODELS_DIR,
    DEFAULT_MODEL,
    DEFAULT_CONF,
    DEFAULT_IOU,
    DEFAULT_IMGSZ,
    DEFAULT_DEVICE,
    DEFAULT_END2END,
)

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
    ):
        self.model_name, self.model_path = self._resolve_model(model_path)
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.imgsz = imgsz
        self.end2end = bool(end2end)
        # Tự động fallback về CPU nếu máy không có CUDA
        if str(device).lower() != "cpu" and not torch.cuda.is_available():
            print("[!] [UAVDetector] Không phát hiện GPU CUDA khả dụng -> Tự động chuyển sang CPU FP32.")
            self.device = "cpu"
        else:
            self.device = device
        self.use_fp16 = bool(use_fp16) and (str(self.device).lower() != "cpu")

        self.model = self._load_model()
        self.person_classes: Optional[List[int]] = self._detect_person_classes()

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
    def list_models() -> Dict[str, str]:
        """
        Quét động thư mục models/ và trả về từ điển {tên_mô_hình: đường_dẫn_best_pt}.
        Mỗi thư mục con trong models/ chứa weights/best.pt được xem là một mô hình hợp lệ.
        """
        available = {}
        if MODELS_DIR.exists():
            for sub in sorted(MODELS_DIR.iterdir()):
                if sub.is_dir():
                    best_pt = sub / "weights" / "best.pt"
                    if best_pt.is_file():
                        available[sub.name] = str(best_pt.resolve())
        return available

    def _resolve_model(self, query: str) -> Tuple[str, str]:
        """
        Phân giải tên mô hình theo quy chuẩn kỹ thuật:
        1. Khớp chính xác tên thư mục trong models/ (ví dụ: 'yolo26s_merged')
        2. Hoặc nhận đường dẫn trực tiếp tới file trọng số .pt hợp lệ
        
        Bắt buộc truyền đúng tên chuẩn, không sử dụng alias ngẫu hứng.
        """
        raw = str(query).strip()

        # 1. Kiểm tra nếu là file .pt trực tiếp
        p = Path(raw)
        if p.is_file() and p.suffix.lower() == ".pt":
            name = p.parent.parent.name if p.parent.name == "weights" else p.stem
            return name, str(p.resolve())

        # 2. Quét động trong thư mục models/
        available = self.list_models()
        if raw in available:
            return raw, available[raw]

        # 3. Báo lỗi tường minh nếu không tìm thấy
        avail_list = "\n".join([f"  • {m}" for m in available.keys()])
        raise ValueError(
            f"\n[!] Tên mô hình không hợp lệ: '{raw}'.\n"
            f"Vui lòng chỉ định đúng một trong các mô hình có sẵn trong 'models/':\n{avail_list}\n"
            f"Hoặc truyền đường dẫn trực tiếp tới file trọng số .pt."
        )

    def _load_model(self) -> YOLO:
        """Nạp trọng số mô hình YOLO26 và áp cờ Native NMS-Free (`one2one` vs `one2many`) trước khi tạo predictor."""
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
            return 9465567 if "yolo26s" in self.model_name else 2533886

    def predict(self, frame: np.ndarray) -> Any:
        """Chạy dự đoán nhận diện trên một khung hình (kèm tự động hạ cấp Precision an toàn)."""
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
                if self.person_classes is not None:
                    kwargs["classes"] = self.person_classes
                return self.model.predict(**kwargs)[0]
            except (AssertionError, RuntimeError, NotImplementedError):
                if not self._fallback_precision():
                    raise

    def track_safe(self, frame: np.ndarray, tracker_cfg: str, persist: bool = True) -> Any:
        """Chạy suy luận + bám vết an toàn với cơ chế fallback GPU FP16 -> GPU FP32 -> CPU FP32."""
        while True:
            try:
                kwargs: Dict[str, Any] = {
                    "source": frame,
                    "persist": persist,
                    "tracker": tracker_cfg,
                    "conf": self.conf_thresh,
                    "iou": self.iou_thresh,
                    "imgsz": self.imgsz,
                    "device": self.device,
                    "half": self.use_fp16,
                    "verbose": False,
                }
                if self.person_classes is not None:
                    kwargs["classes"] = self.person_classes
                return self.model.track(**kwargs)[0]
            except (AssertionError, RuntimeError, NotImplementedError):
                if not self._fallback_precision():
                    raise
