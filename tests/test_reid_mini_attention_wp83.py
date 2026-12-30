"""
Bộ 4 cụm kiểm thử đối kháng cho Phase 8A — Zero-Retrain Mini-Attention Engine (WP83–WP86):
  - Cụm 1 (WP83): CUDA Graph 3-Part Pooling & Visibility Vector + All Backends.
  - Cụm 2 (WP84): Định lý 1 — Quality-Biased Hopfield Attention & Anti-Inflation.
  - Cụm 3 (WP84): Định lý 2 — Visibility-Gated 3-Part Cross-Attention & Bất biến Cắt Đáy.
  - Cụm 4 (WP84–WP85): Định lý 3 — RAM + DRM Contrastive Distractor, Mode Switch & Microbenchmark.
"""

from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pytest
import torch

from src.config import PROJECT_ROOT, REID_WEIGHTS_REGISTRY
from src.models.reid.features import AppearanceFeatureExtractor
from src.models.reid.memory_attention import (
    DRM_MAX_PENALTY,
    HOPFIELD_BETA,
    HOPFIELD_QUALITY_GAMMA,
    PART_BLEND_ETA,
    PART_BLEND_ETA_OCCLUDED,
    collect_drm_vectors,
    drm_distractor_penalty,
    hopfield_quality_attention,
    part_visibility_cross_attention,
    score_track_mini_attention,
)
from src.models.reid.memory_bank import AppearanceMemoryBank
from src.models.reid.osnet_arch import build_osnet_ain_x1_0, build_osnet_x0_25
from src.models.reid.osnet_extractor import OSNetReIDExtractor
from src.models.reid.prototype_gallery import TrackMemory, _Prototype


# ---------------------------------------------------------------------------
# Helpers tất định (deterministic) cho hình học vector & frame giả lập
# ---------------------------------------------------------------------------

def _unit(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(arr))
    assert n > 1e-8
    return (arr / n).astype(np.float32)


def _orthonormal_basis(rng: np.random.Generator, count: int, dim: int) -> np.ndarray:
    """Sinh `count` vector trực chuẩn trong `R^dim` theo Gram-Schmidt."""
    mat = rng.standard_normal((dim, count)).astype(np.float64)
    q, _ = np.linalg.qr(mat)
    return q[:, :count].T.astype(np.float32)


def _make_vec_with_sim(base: np.ndarray, orth: np.ndarray, target_sim: float) -> np.ndarray:
    """Tạo vector đơn vị `v` sao cho `<v, base> == target_sim` chính xác."""
    s = float(np.clip(target_sim, -1.0, 1.0))
    return _unit(s * base + math.sqrt(max(0.0, 1.0 - s * s)) * orth)


def _make_textured_frame(seed: int = 20260803, h: int = 720, w: int = 1280) -> np.ndarray:
    """Tạo khung hình BGR có kết cấu sắc nét để `compute_crop_quality` đạt q_sharp = 1.0."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)


def _resolve_existing_osnet_weights() -> Optional[Path]:
    for key in ("osnet_x0_25", "osnet_ain_x1_0"):
        p = Path(REID_WEIGHTS_REGISTRY[key])
        if p.is_file():
            return p
    for name in ("osnet_x0_25_msmt17.pth", "osnet_ain_x1_0_msmt17.pth"):
        p = PROJECT_ROOT / "models" / "reid" / name
        if p.is_file():
            return p
    return None


class _DeterministicStubExtractor:
    """Extractor giả lập tất định 608-D (deep) để kiểm chứng end-to-end MemoryBank."""

    uses_deep_embedding = True
    feature_dim = 608

    def __init__(self, bbox_to_vec: Dict[Tuple[int, int, int, int], np.ndarray]):
        self.bbox_to_vec = bbox_to_vec

    @property
    def backend_info(self) -> str:
        return "stub_deep_608d"

    def infer_slicing_mode(self, bbox: Tuple[int, int, int, int]) -> str:
        return "unified"

    def extract_batch_with_parts(
        self,
        frame: np.ndarray,
        bboxes: Sequence[Tuple[int, int, int, int]],
        mode_overrides: Optional[Sequence[Optional[str]]] = None,
        masks: Optional[Sequence[Optional[np.ndarray]]] = None,
        all_frame_bboxes: Optional[Sequence[Tuple[int, int, int, int]]] = None,
    ) -> Tuple[List[np.ndarray], List[Optional[np.ndarray]], List[Optional[np.ndarray]]]:
        feats = [self.bbox_to_vec[tuple(b)].copy() for b in bboxes]
        return feats, [None] * len(bboxes), [None] * len(bboxes)

    def extract_batch(
        self,
        frame: np.ndarray,
        bboxes: Sequence[Tuple[int, int, int, int]],
        mode_overrides: Optional[Sequence[Optional[str]]] = None,
        masks: Optional[Sequence[Optional[np.ndarray]]] = None,
        all_frame_bboxes: Optional[Sequence[Tuple[int, int, int, int]]] = None,
    ) -> List[np.ndarray]:
        return self.extract_batch_with_parts(frame, bboxes, mode_overrides, masks, all_frame_bboxes)[0]

    def extract(
        self, frame: np.ndarray, bbox: Tuple[int, int, int, int], mode_override: Optional[str] = None
    ) -> np.ndarray:
        return self.bbox_to_vec[tuple(bbox)].copy()


# ===========================================================================
# CỤM 1 — CUDA Graph 3-Part Pooling & Visibility Vector (WP83)
# ===========================================================================

def test_cluster1_osnet_3part_bit_exact_and_strip_visibility() -> None:
    """
    Kiểm chứng:
      1) `return_parts=False` vs `return_parts=True` cho `global_emb` bit-exact (`0.0`, `< 1e-6`).
      2) Mặt nạ che đáy (`rows 11:16 = 0`), che đỉnh (`rows 0:5 = 0`), và `mask=None` cho `part_vis` chính xác.
      3) Chuẩn L2 của `global_emb` và từng `part_embs[p]` đều bằng `1.0` (`atol=1e-5`).
    """
    torch.manual_seed(42)

    # 1) Kiểm chứng trực tiếp trên cả kiến trúc OSNet và OSNetAIN (bit-exact tuyệt đối 0.0 trên cùng device)
    x = torch.randn(2, 3, 256, 128, dtype=torch.float32)
    mask_bottom_t = torch.ones((2, 1, 16, 8), dtype=torch.float32)
    mask_bottom_t[:, :, 11:16, :] = 0.0
    mask_top_t = torch.ones((2, 1, 16, 8), dtype=torch.float32)
    mask_top_t[:, :, 0:5, :] = 0.0

    for model_builder in (build_osnet_x0_25, build_osnet_ain_x1_0):
        torch.manual_seed(7)
        net = model_builder().eval()
        with torch.inference_mode():
            for sp_mask, expected_vis in (
                (None, [1.0, 1.0, 1.0]),
                (mask_bottom_t, [1.0, 1.0, 0.0]),
                (mask_top_t, [0.0, 1.0, 1.0]),
            ):
                g_only = net(x, spatial_mask=sp_mask, return_parts=False)
                g_pair, p_embs, p_vis = net(x, spatial_mask=sp_mask, return_parts=True)
                max_diff = float((g_only - g_pair).abs().max().item())
                assert max_diff == 0.0 and max_diff < 1e-6, f"global_emb lệch {max_diff}"
                assert p_embs.shape == (2, 3, 512)
                assert p_vis.shape == (2, 3)
                np.testing.assert_allclose(p_vis[0].numpy(), expected_vis, atol=1e-5)
                np.testing.assert_allclose(p_vis[1].numpy(), expected_vis, atol=1e-5)

    # 2) Kiểm chứng trọn vẹn trên `OSNetReIDExtractor` thật (CPU hoặc CUDA+CUDA Graph nếu có weight)
    weights_path = _resolve_existing_osnet_weights()
    assert weights_path is not None, "Không tìm thấy trọng số OSNet trong models/reid/"
    ext = OSNetReIDExtractor(weights_path=weights_path, device="auto", use_fp16=True, use_cuda_graph=True)
    assert ext.available and ext.model is not None

    rng = np.random.default_rng(101)
    crops = [rng.integers(0, 256, size=(128, 64, 3), dtype=np.uint8) for _ in range(3)]
    mask_bottom = np.ones((16, 8), dtype=np.float32)
    mask_bottom[11:16, :] = 0.0
    mask_top = np.ones((16, 8), dtype=np.float32)
    mask_top[0:5, :] = 0.0

    # So khớp trực tiếp trên model của extractor: return_parts=False vs True
    dev = ext.device
    dtype = torch.float16 if ext.use_fp16 else torch.float32
    x_dev = torch.randn(1, 3, 256, 128, device=dev, dtype=dtype)
    m_dev = torch.from_numpy(mask_bottom).view(1, 1, 16, 8).to(dev)
    with torch.inference_mode():
        g0 = ext.model(x_dev, spatial_mask=m_dev, return_parts=False).float()
        g1, _, v1 = ext.model(x_dev, spatial_mask=m_dev, return_parts=True)
        assert float((g0 - g1.float()).abs().max().item()) == 0.0
        np.testing.assert_allclose(v1[0].cpu().numpy(), [1.0, 1.0, 0.0], atol=1e-5)

    # Kiểm chứng extract_batch_with_parts với 3 kịch bản mask khác nhau trong cùng 1 batch (test cả padding bucket)
    g_list, p_list, v_list = ext.extract_batch_with_parts(
        crops, masks=[mask_bottom, mask_top, None]
    )
    g_legacy_list = ext.extract_batch(crops, masks=[mask_bottom, mask_top, None])

    expected_vis_batch = [
        np.array([1.0, 1.0, 0.0], dtype=np.float32),
        np.array([0.0, 1.0, 1.0], dtype=np.float32),
        np.array([1.0, 1.0, 1.0], dtype=np.float32),
    ]
    for i in range(3):
        assert g_list[i].shape == (512,)
        assert p_list[i] is not None and p_list[i].shape == (3, 512)
        assert v_list[i] is not None and v_list[i].shape == (3,)
        assert float(np.max(np.abs(g_list[i] - g_legacy_list[i]))) < 1e-6
        np.testing.assert_allclose(v_list[i], expected_vis_batch[i], atol=1e-5)
        assert math.isclose(float(np.linalg.norm(g_list[i])), 1.0, abs_tol=1e-5)
        for p_idx in range(3):
            assert math.isclose(float(np.linalg.norm(p_list[i][p_idx])), 1.0, abs_tol=1e-5)

    # Kiểm chứng thêm mask=None thuần (has_any_mask=False) trên batch 5 crop vượt bucket 4 -> 4 + 1
    crops_5 = [rng.integers(0, 256, size=(96, 48, 3), dtype=np.uint8) for _ in range(5)]
    g5, p5, v5 = ext.extract_batch_with_parts(crops_5, masks=None)
    assert len(g5) == 5 and len(p5) == 5 and len(v5) == 5
    for i in range(5):
        np.testing.assert_allclose(v5[i], [1.0, 1.0, 1.0], atol=1e-5)
        assert math.isclose(float(np.linalg.norm(g5[i])), 1.0, abs_tol=1e-5)
        for p_idx in range(3):
            assert math.isclose(float(np.linalg.norm(p5[i][p_idx])), 1.0, abs_tol=1e-5)


def test_cluster1_features_extract_batch_with_parts_all_backends() -> None:
    """
    Kiểm chứng `AppearanceFeatureExtractor.extract_batch_with_parts`:
      - `hybrid`: trả global 608-D, parts `(3, 512)`, vis `(3,)`; bbox rác/quá nhỏ trả `(zeros, None, None)`.
      - `osnet`: trả global 512-D, parts `(3, 512)`, vis `(3,)`.
      - `hsv_legacy`: trả global 864-D, `(None, None)` không lỗi.
    """
    frame = _make_textured_frame(seed=202, h=480, w=640)
    valid_box = (120, 80, 220, 320)
    tiny_box = (10, 10, 12, 12)       # bw=2, bh=2 < 4 -> crop rác
    empty_box = (500, 500, 500, 500)  # ngoài khung & rộng 0 -> crop rác
    mask_bottom = np.ones((16, 8), dtype=np.float32)
    mask_bottom[11:16, :] = 0.0

    # Backend: hybrid
    ext_hybrid = AppearanceFeatureExtractor(backend="hybrid")
    assert ext_hybrid.uses_deep_embedding and ext_hybrid.feature_dim == 608
    g_h, p_h, v_h = ext_hybrid.extract_batch_with_parts(
        frame,
        [valid_box, tiny_box, empty_box],
        masks=[mask_bottom, None, None],
    )
    assert len(g_h) == 3 and len(p_h) == 3 and len(v_h) == 3
    assert g_h[0].shape == (608,)
    assert math.isclose(float(np.linalg.norm(g_h[0])), 1.0, abs_tol=1e-5)
    assert p_h[0] is not None and p_h[0].shape == (3, 512)
    for p_idx in range(3):
        assert math.isclose(float(np.linalg.norm(p_h[0][p_idx])), 1.0, abs_tol=1e-5)
    assert v_h[0] is not None and v_h[0].shape == (3,)
    np.testing.assert_allclose(v_h[0], [1.0, 1.0, 0.0], atol=1e-5)

    for bad_i in (1, 2):
        assert g_h[bad_i].shape == (608,)
        assert float(np.linalg.norm(g_h[bad_i])) == 0.0
        assert p_h[bad_i] is None
        assert v_h[bad_i] is None

    # Backend: osnet
    ext_osnet = AppearanceFeatureExtractor(backend="osnet")
    assert ext_osnet.uses_deep_embedding and ext_osnet.feature_dim == 512
    g_o, p_o, v_o = ext_osnet.extract_batch_with_parts(frame, [valid_box, tiny_box])
    assert g_o[0].shape == (512,) and math.isclose(float(np.linalg.norm(g_o[0])), 1.0, abs_tol=1e-5)
    assert p_o[0] is not None and p_o[0].shape == (3, 512)
    assert v_o[0] is not None and v_o[0].shape == (3,)
    assert float(np.linalg.norm(g_o[1])) == 0.0 and p_o[1] is None and v_o[1] is None

    # Backend: hsv_legacy
    ext_hsv = AppearanceFeatureExtractor(backend="hsv_legacy")
    assert (not ext_hsv.uses_deep_embedding) and ext_hsv.feature_dim == 864
    g_l, p_l, v_l = ext_hsv.extract_batch_with_parts(frame, [valid_box, tiny_box])
    assert g_l[0].shape == (864,) and float(np.linalg.norm(g_l[0])) > 0.0
    assert g_l[1].shape == (864,) and float(np.linalg.norm(g_l[1])) == 0.0
    assert p_l == [None, None] and v_l == [None, None]
    assert ext_hsv.extract_batch_with_parts(frame, []) == ([], [], [])


# ===========================================================================
# CỤM 2 — Định lý 1: Quality-Biased Hopfield Attention & Anti-Inflation (WP84)
# ===========================================================================

def test_cluster2_hopfield_anti_inflation_and_single_proto_identity() -> None:
    """
    Kiểm chứng Định lý 1:
      - 50 thử nghiệm tất định (K in 2..5) với kẻ lạ mặt giống đều `0.50` trên K prototype phân tán
        và cả K prototype có độ tương đồng lệch nhau: `min(s) - 1e-6 <= S_hop <= max(s) + 1e-6 <= 1.0`
        (0% phóng đại false-positive!).
      - Với K = 1: `S_hop == s_1` chính xác (`atol=1e-6`).
      - Ổn định số ở biên cực đoan (`beta=5000, gamma=200`): không NaN, không Inf.
    """
    rng = np.random.default_rng(20260803)
    dim = 608
    rho = 0.35  # tương đồng nội bộ giữa các góc nhìn phân tán của cùng track
    alpha_q = 0.50 / math.sqrt(rho)  # < 1.0 -> đảm bảo <q, p_k> == 0.50 cho mọi k = 1..5

    for trial in range(50):
        k = int(rng.integers(2, 6))  # K in {2, 3, 4, 5}
        basis = _orthonormal_basis(rng, k + 2, dim)
        center = basis[0]
        orth_views = basis[1 : k + 1]
        orth_stranger = basis[k + 1]

        protos = np.stack(
            [_unit(math.sqrt(rho) * center + math.sqrt(1.0 - rho) * orth_views[i]) for i in range(k)],
            axis=0,
        )
        # Kẻ lạ mặt có tương đồng chính xác 0.50 với TẤT CẢ K prototype
        query_uniform = _unit(alpha_q * center + math.sqrt(1.0 - alpha_q * alpha_q) * orth_stranger)
        raw_sims = np.clip(protos @ query_uniform, 0.0, 1.0)
        np.testing.assert_allclose(raw_sims, np.full(k, 0.50), atol=1e-5)

        quals = rng.uniform(0.15, 1.0, size=k).astype(np.float64)
        counts = rng.integers(1, 65, size=k).astype(np.float64)
        s_hop, best_idx, alpha = hopfield_quality_attention(query_uniform, protos, quals, counts)

        assert math.isfinite(s_hop)
        assert 0 <= best_idx < k
        assert math.isclose(float(alpha.sum()), 1.0, abs_tol=1e-9)
        assert np.all(alpha >= 0.0)
        assert float(raw_sims.min()) - 1e-6 <= s_hop <= float(raw_sims.max()) + 1e-6 <= 1.0
        assert abs(s_hop - 0.50) < 1e-5, f"Trial {trial}: phóng đại kẻ lạ mặt từ 0.50 lên {s_hop}"

        # Kiểm chứng thêm với vector ngẫu nhiên tổng quát (tương đồng phân tán không đều)
        q_rand = _unit(rng.standard_normal(dim))
        sims_rand = np.clip(protos @ q_rand, 0.0, 1.0)
        s_hop_r, _, alpha_r = hopfield_quality_attention(q_rand, protos, quals, counts)
        assert float(sims_rand.min()) - 1e-6 <= s_hop_r <= float(sims_rand.max()) + 1e-6 <= 1.0
        assert math.isclose(float(alpha_r.sum()), 1.0, abs_tol=1e-9)

    # K = 1 -> đồng nhất S_hop == s_1 chính xác (atol=1e-6)
    b2 = _orthonormal_basis(rng, 2, dim)
    p1 = b2[0:1]
    for s_target in (0.0, 0.17, 0.50, 0.785, 1.0):
        q_one = _make_vec_with_sim(b2[0], b2[1], s_target)
        s_hop_1, idx_1, alpha_1 = hopfield_quality_attention(q_one, p1, np.array([0.42]), np.array([37.0]))
        assert idx_1 == 0
        assert math.isclose(s_hop_1, s_target, abs_tol=1e-6)
        np.testing.assert_allclose(alpha_1, [1.0], atol=1e-12)

    # Ổn định số ở biên cực đoan: beta=5000, gamma=200
    b4 = _orthonormal_basis(rng, 4, dim)
    p_ext = np.stack([b4[0], b4[1], b4[2]], axis=0)
    q_ext = _unit(0.82 * b4[0] + 0.51 * b4[1] + 0.20 * b4[2] + 0.16 * b4[3])
    sims_ext = np.clip(p_ext @ q_ext, 0.0, 1.0)
    s_ext, idx_ext, a_ext = hopfield_quality_attention(
        q_ext, p_ext, np.array([0.99, 0.10, 0.50]), np.array([64.0, 1.0, 10.0]), beta=5000.0, gamma=200.0
    )
    assert math.isfinite(s_ext)
    assert np.all(np.isfinite(a_ext))
    assert math.isclose(float(a_ext.sum()), 1.0, abs_tol=1e-9)
    assert idx_ext == 0
    assert float(sims_ext.min()) - 1e-6 <= s_ext <= float(sims_ext.max()) + 1e-6 <= 1.0


def test_cluster2_hopfield_quality_count_dominance_and_smoothness() -> None:
    """
    Kiểm chứng:
      - Tỉ số trọng số vàng `(q=0.95, count=50)` vs nhiễu `(q=0.35, count=1)` ở cùng `s=0.75`:
        `alpha[0] / alpha[1] == (0.95 * sqrt(50) / 0.35) ** 0.25 ≈ 2.0931` (`atol=1e-3`).
      - Tấn công nhiễu 1-proto: vàng `0.85` vs nhiễu `0.50` -> `alpha[0] > 0.98`, `best_idx == 0`.
      - Tính trơn liên tục quanh biên `top2 = top1 - 0.10` (không có bước nhảy gián đoạn như `legacy_top2`).
    """
    rng = np.random.default_rng(77)
    dim = 608
    b = _orthonormal_basis(rng, 4, dim)
    q_ref = b[0]

    # 1) Cùng độ tương đồng s = 0.75 -> chứng minh chính xác hệ số quality * sqrt(count)^gamma
    p_gold_eq = _make_vec_with_sim(q_ref, b[1], 0.75)
    p_noise_eq = _make_vec_with_sim(q_ref, b[2], 0.75)
    s_eq, best_eq, alpha_eq = hopfield_quality_attention(
        q_ref,
        np.stack([p_gold_eq, p_noise_eq], axis=0),
        np.array([0.95, 0.35]),
        np.array([50.0, 1.0]),
    )
    expected_ratio = ((0.95 * math.sqrt(50.0)) / (0.35 * math.sqrt(1.0))) ** 0.25
    assert math.isclose(expected_ratio, 2.0931, abs_tol=1e-3)
    assert math.isclose(float(alpha_eq[0] / alpha_eq[1]), expected_ratio, abs_tol=1e-3)
    assert best_eq == 0
    assert math.isclose(s_eq, 0.75, abs_tol=1e-6)

    # 2) Tấn công nhiễu 1-proto: vàng (q=0.95, c=50, s=0.85) vs nhiễu (q=0.35, c=1, s=0.50)
    p_gold = _make_vec_with_sim(q_ref, b[1], 0.85)
    p_noise = _make_vec_with_sim(q_ref, b[2], 0.50)
    s_att, best_att, alpha_att = hopfield_quality_attention(
        q_ref,
        np.stack([p_gold, p_noise], axis=0),
        np.array([0.95, 0.35]),
        np.array([50.0, 1.0]),
    )
    assert best_att == 0
    assert float(alpha_att[0]) > 0.98, f"alpha[0]={alpha_att[0]:.4f} <= 0.98"
    assert s_att > 0.84

    # 3) So sánh tính trơn liên tục quanh biên `top2 = top1 - 0.10` (`top1 = 0.80`, `top2 ∈ [0.695, 0.705]`)
    top1 = 0.80
    p1 = _make_vec_with_sim(q_ref, b[1], top1)
    grid = np.linspace(0.695, 0.705, 21)  # bước 0.0005 xuyên qua 0.700
    hop_scores: List[float] = []
    legacy_scores: List[float] = []

    for top2 in grid:
        p2 = _make_vec_with_sim(q_ref, b[2], float(top2))
        tm = TrackMemory(track_id=1, initial_feature=p1, initial_bbox=(100, 100, 180, 260), frame_idx=0, initial_quality=0.85)
        tm.prototypes = [
            _Prototype(vector=p1.copy(), anchor_frame_idx=0, last_seen_frame=0, count=10, quality_score=0.85),
            _Prototype(vector=p2.copy(), anchor_frame_idx=5, last_seen_frame=5, count=10, quality_score=0.85),
        ]
        hop_scores.append(tm.compute_similarity(q_ref, attention_mode="mini_attn"))
        legacy_scores.append(tm.compute_similarity(q_ref, attention_mode="legacy_top2"))

    hop_diffs = np.abs(np.diff(hop_scores))
    legacy_diffs = np.abs(np.diff(legacy_scores))
    # legacy_top2 bị vách đá gián đoạn ~0.018 ngay tại top2 = top1 - 0.10 = 0.70
    assert float(legacy_diffs.max()) > 0.015, f"Kỳ vọng legacy_top2 nhảy gián đoạn, đo được {legacy_diffs.max()}"
    # Hopfield hoàn toàn trơn Lipschitz trên toàn miền quét
    assert float(hop_diffs.max()) < 5e-4, f"Hopfield không trơn quanh biên 0.10: max_step={hop_diffs.max()}"


# ===========================================================================
# CỤM 3 — Định lý 2: Visibility-Gated 3-Part Cross-Attention & Bất biến Cắt Đáy (WP84)
# ===========================================================================

def test_cluster3_part_attention_exact_bottom_crop_invariance_even_with_nan_garbage() -> None:
    """
    Kiểm chứng Định lý 2:
      - Với `part_vis = [1.0, 1.0, 0.0]` (dải chân bị che 100%), thay dải 2 bằng khớp `1.0`, đối nghịch `-1.0`,
        rác `1e6` và `NaN` -> điểm `part_visibility_cross_attention` giống nhau tuyệt đối (`diff == 0.0`, 0 `NaN`).
      - Khi dải 2 bị che (`vis=[0.9, 0.9, 0.0]`), `score_track_mini_attention` tự nâng `eta == 0.42`
        (so với `0.30` khi đủ 3 dải), cứu ứng viên cùng người (đầu+ngực `0.90`, toàn thân tụt `0.54`) vượt ngưỡng `0.58`.
    """
    rng = np.random.default_rng(303)
    p_dim = 512
    b_p = _orthonormal_basis(rng, 6, p_dim)
    u0, u1, u2 = b_p[0], b_p[1], b_p[2]
    o0, o1 = b_p[3], b_p[4]

    proto_parts = np.stack([u0, u1, u2], axis=0)
    proto_vis = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    alpha = np.array([1.0], dtype=np.float64)

    q0 = _make_vec_with_sim(u0, o0, 0.90)
    q1 = _make_vec_with_sim(u1, o1, 0.88)
    cand_vis_occ = np.array([1.0, 1.0, 0.0], dtype=np.float32)

    variants = {
        "exact_match": np.stack([q0, q1, u2.copy()], axis=0),
        "opposite": np.stack([q0, q1, (-u2).copy()], axis=0),
        "huge_garbage": np.stack([q0, q1, np.full(p_dim, 1e6, dtype=np.float32)], axis=0),
        "nan_garbage": np.stack([q0, q1, np.full(p_dim, np.nan, dtype=np.float32)], axis=0),
    }

    scores: Dict[str, float] = {}
    for name, c_parts in variants.items():
        s_part, cov = part_visibility_cross_attention(
            c_parts, cand_vis_occ, [proto_parts], [proto_vis], alpha
        )
        assert s_part is not None and math.isfinite(s_part), f"Biến thể {name} sinh NaN/None"
        assert math.isclose(cov, 2.0 / 3.0, abs_tol=1e-6)
        scores[name] = s_part

    ref_score = scores["exact_match"]
    for name, val in scores.items():
        assert abs(val - ref_score) == 0.0, f"Vi phạm bất biến cắt đáy ở {name}: diff={abs(val - ref_score)}"

    # Kiểm chứng thêm chiều ngược lại: prototype mang NaN ở dải bị che (`proto_vis[2] = 0.0`)
    proto_parts_nan = np.stack([u0, u1, np.full(p_dim, np.nan, dtype=np.float32)], axis=0)
    s_rev, cov_rev = part_visibility_cross_attention(
        variants["exact_match"],
        np.array([1.0, 1.0, 1.0], dtype=np.float32),
        [proto_parts_nan],
        [np.array([1.0, 1.0, 0.0], dtype=np.float32)],
        alpha,
    )
    assert s_rev is not None and math.isfinite(s_rev) and abs(s_rev - ref_score) == 0.0
    assert math.isclose(cov_rev, 2.0 / 3.0, abs_tol=1e-6)

    # Kiểm chứng tự nâng eta: 0.42 (bị che 1 dải rõ) vs 0.30 (đủ 3 dải) trong `score_track_mini_attention`
    g_basis = _orthonormal_basis(rng, 2, 608)
    proto_g = g_basis[0]
    cand_g_degraded = _make_vec_with_sim(proto_g, g_basis[1], 0.54)  # < 0.58 nếu không có 3-Part!

    q0_hi = _make_vec_with_sim(u0, o0, 0.90)
    q1_hi = _make_vec_with_sim(u1, o1, 0.90)
    q2_lo = _make_vec_with_sim(u2, b_p[5], 0.10)  # dải chân bị bàn che gây sai khác

    proto = _Prototype(
        vector=proto_g,
        anchor_frame_idx=10,
        last_seen_frame=10,
        count=12,
        quality_score=0.90,
        part_vectors=proto_parts,
        part_vis=np.array([0.95, 0.95, 0.95], dtype=np.float32),
    )

    score_occ, anchor_occ, dbg_occ = score_track_mini_attention(
        cand_g_degraded,
        [proto],
        cand_parts=np.stack([q0_hi, q1_hi, np.full(p_dim, np.nan, dtype=np.float32)], axis=0),
        cand_vis=np.array([0.90, 0.90, 0.0], dtype=np.float32),
    )
    score_full, _, dbg_full = score_track_mini_attention(
        cand_g_degraded,
        [proto],
        cand_parts=np.stack([q0_hi, q1_hi, q2_lo], axis=0),
        cand_vis=np.array([0.90, 0.90, 0.90], dtype=np.float32),
    )

    assert anchor_occ == 10
    assert math.isclose(dbg_occ["eta"], PART_BLEND_ETA_OCCLUDED, abs_tol=1e-6)  # 0.42
    assert math.isclose(dbg_full["eta"], PART_BLEND_ETA, abs_tol=1e-6)          # 0.30
    assert math.isclose(dbg_occ["hopfield"], 0.54, abs_tol=1e-5)
    assert math.isclose(dbg_occ["part"], 0.90, abs_tol=1e-5)
    expected_occ = (1.0 - 0.42) * 0.54 + 0.42 * 0.90  # 0.6912
    assert math.isclose(score_occ, expected_occ, abs_tol=1e-5)
    assert score_occ > 0.58, f"Kỳ vọng cứu ứng viên cắt đáy vượt 0.58, đo được {score_occ}"
    assert score_occ > score_full


def test_cluster3_part_attention_graceful_fallback_and_part_ema_gating() -> None:
    """
    Kiểm chứng:
      - Khi `cand_parts=None` hoặc mọi phần có joint visibility `< 0.25`: trả `(None, 0.0)`
        và `score_track_mini_attention` quy chính xác về `S_hop` (`eta == 0.0`).
      - `TrackMemory.update(..., part_vectors=..., part_vis=...)` với dải bị che `new_vis[2] = 0.10 < 0.35`
        KHÔNG làm ô nhiễm `p0.part_vectors[2]` (`cosine > 0.9999`), còn dải sạch `new_vis[0] = 0.90`
        được cập nhật EMA và bảo toàn chuẩn L2 `== 1.0`.
    """
    rng = np.random.default_rng(404)
    g_basis = _orthonormal_basis(rng, 2, 608)
    p_basis = _orthonormal_basis(rng, 6, 512)

    proto_parts = np.stack([p_basis[0], p_basis[1], p_basis[2]], axis=0)
    proto_vis = np.array([0.50, 0.50, 0.50], dtype=np.float32)
    cand_parts = np.stack([p_basis[0], p_basis[1], p_basis[2]], axis=0)
    cand_g = _make_vec_with_sim(g_basis[0], g_basis[1], 0.73)

    proto = _Prototype(
        vector=g_basis[0],
        anchor_frame_idx=5,
        last_seen_frame=5,
        count=8,
        quality_score=0.85,
        part_vectors=proto_parts,
        part_vis=proto_vis,
    )

    # Case A: cand_parts=None -> fallback
    assert part_visibility_cross_attention(None, np.array([1.0, 1.0, 1.0]), [proto_parts], [proto_vis], np.array([1.0])) == (None, 0.0)
    s_none, _, dbg_none = score_track_mini_attention(cand_g, [proto], cand_parts=None, cand_vis=None)
    assert dbg_none["eta"] == 0.0
    assert math.isclose(s_none, dbg_none["hopfield"], abs_tol=1e-7)

    # Case B: joint vis = 0.40 * 0.50 = 0.20 < 0.25 trên cả 3 dải -> fallback
    low_cand_vis = np.array([0.40, 0.40, 0.40], dtype=np.float32)
    assert part_visibility_cross_attention(cand_parts, low_cand_vis, [proto_parts], [proto_vis], np.array([1.0])) == (None, 0.0)
    s_low, _, dbg_low = score_track_mini_attention(cand_g, [proto], cand_parts=cand_parts, cand_vis=low_cand_vis)
    assert dbg_low["eta"] == 0.0
    assert dbg_low["part_cov"] == 0.0
    assert math.isclose(s_low, dbg_low["hopfield"], abs_tol=1e-7)

    # Case C: Part EMA gating chống ô nhiễm trong `TrackMemory.update`
    p0_orig = p_basis[0].copy()
    p1_orig = p_basis[1].copy()
    p2_orig = p_basis[2].copy()
    tm = TrackMemory(
        track_id=7,
        initial_feature=g_basis[0].copy(),
        initial_bbox=(200, 150, 280, 350),
        frame_idx=0,
        initial_quality=0.88,
        part_vectors=np.stack([p0_orig, p1_orig, p2_orig], axis=0),
        part_vis=np.array([0.92, 0.92, 0.92], dtype=np.float32),
    )

    p0_clean_new = _make_vec_with_sim(p0_orig, p_basis[3], 0.70)
    p1_clean_new = _make_vec_with_sim(p1_orig, p_basis[4], 0.85)
    p2_adversarial = _unit(-p2_orig)  # đối nghịch hoàn toàn (-1.0) nhưng vis=0.10 < 0.35

    # Gọi update lặp 5 lần ở cùng góc global (s_max >= proto_dup_thresh) để kiểm chứng chống trôi tích lũy
    for f_i in range(1, 6):
        tm.update(
            feature=g_basis[0].copy(),
            bbox=(200 + f_i, 150, 280 + f_i, 350),
            frame_idx=f_i,
            allow_feature_update=True,
            quality_score=0.90,
            part_vectors=np.stack([p0_clean_new, p1_clean_new, p2_adversarial], axis=0),
            part_vis=np.array([0.90, 0.85, 0.10], dtype=np.float32),
        )

    assert len(tm.prototypes) == 1
    p_bank = tm.prototypes[0]
    assert p_bank.part_vectors is not None and p_bank.part_vis is not None

    # Dải 2 bị che (0.10 < 0.35): TUYỆT ĐỐI không bị ô nhiễm
    cos_p2 = float(np.dot(p_bank.part_vectors[2], p2_orig))
    assert cos_p2 > 0.9999, f"Dải chân bị ô nhiễm khi new_vis=0.10: cos={cos_p2}"

    # Dải 0 sạch (0.90 >= 0.35): đã dịch chuyển về phía `p0_clean_new` và giữ chuẩn L2 == 1.0
    cos_p0_before = float(np.dot(p0_orig, p0_clean_new))
    cos_p0_after = float(np.dot(p_bank.part_vectors[0], p0_clean_new))
    assert cos_p0_after > cos_p0_before + 0.05, f"Dải sạch không cập nhật EMA: {cos_p0_before} -> {cos_p0_after}"
    for strip_i in range(3):
        assert math.isclose(float(np.linalg.norm(p_bank.part_vectors[strip_i])), 1.0, abs_tol=1e-5)


# ===========================================================================
# CỤM 4 — Định lý 3: RAM + DRM Contrastive Distractor, Mode Switch & Microbenchmark
# ===========================================================================

def test_cluster4_drm_breaks_uniform_tie_and_protects_true_target_recall() -> None:
    """
    Kiểm chứng Định lý 3:
      - Chủ track thật (`S_ram=0.85`, `S_drm=0.55`): `drm_penalty == 0.0`, `S_final == S_ram` (0% tổn hại recall).
      - Kẻ lạ đồng phục giống đối thủ (`S_ram=0.62`, `S_drm=0.84`): `drm_penalty == 0.08`, `S_final == 0.54 < 0.58`.
      - Cận cứng tối đa (`S_ram=0.10`, `S_drm=1.00`): `drm_penalty <= 0.08 + 1e-9`.
      - Ngưỡng kích hoạt (`S_drm=0.44 < 0.45`): `drm_penalty == 0.0`.
    """
    rng = np.random.default_rng(505)
    b = _orthonormal_basis(rng, 2, 608)
    q_vec = b[0]

    # 1) Chủ track thật: S_ram=0.85, S_drm=0.55 -> 0 phạt
    d_true = _make_vec_with_sim(q_vec, b[1], 0.55)[None, :]
    pen_true, attn_true = drm_distractor_penalty(q_vec, ram_score=0.85, drm_vectors=d_true)
    assert math.isclose(attn_true, 0.55, abs_tol=1e-5)
    assert pen_true == 0.0
    assert math.isclose(0.85 - pen_true, 0.85, abs_tol=1e-9)

    # 2) Kẻ lạ đồng phục: S_ram=0.62, S_drm=0.84 -> excess=0.24, 0.35*0.24=0.084 -> kẹp 0.08 -> S_final=0.54 < 0.58
    d_imp = _make_vec_with_sim(q_vec, b[1], 0.84)[None, :]
    pen_imp, attn_imp = drm_distractor_penalty(q_vec, ram_score=0.62, drm_vectors=d_imp)
    assert math.isclose(attn_imp, 0.84, abs_tol=1e-5)
    assert math.isclose(pen_imp, DRM_MAX_PENALTY, abs_tol=1e-9)
    s_final_imp = 0.62 - pen_imp
    assert math.isclose(s_final_imp, 0.54, abs_tol=1e-6)
    assert s_final_imp < 0.58

    # 3) Cận cứng tối đa ở biên cực đoan: S_ram=0.10, S_drm=1.00
    d_max = q_vec[None, :]
    pen_max, attn_max = drm_distractor_penalty(q_vec, ram_score=0.10, drm_vectors=d_max)
    assert math.isclose(attn_max, 1.0, abs_tol=1e-6)
    assert pen_max <= 0.08 + 1e-9
    assert math.isclose(pen_max, 0.08, abs_tol=1e-9)

    # 4) Ngưỡng kích hoạt min_activation=0.45: S_drm=0.44 < 0.45 -> 0 phạt ngay cả khi S_ram thấp
    d_low = _make_vec_with_sim(q_vec, b[1], 0.44)[None, :]
    pen_low, attn_low = drm_distractor_penalty(q_vec, ram_score=0.10, drm_vectors=d_low)
    assert math.isclose(attn_low, 0.44, abs_tol=1e-5)
    assert pen_low == 0.0


def test_cluster4_end_to_end_memory_bank_drm_and_legacy_top2_mode_switch() -> None:
    """
    Kiểm chứng end-to-end `AppearanceMemoryBank(attention_mode="mini_attn")` vs `"legacy_top2"`:
      - Hai người mặc đồng phục `#1` và `#2` từng đồng hiện diện (`1 CL 2`).
      - `#1` biến mất vào `lost_tracks` (> 3.0s để đánh giá đúng ngưỡng toàn phần `0.58`), `#2` còn `active` (DRM cho `#1`).
      - Ứng viên mới giống `#2` (`0.88`) hơn `#1` (`0.61`) xuất hiện gần vị trí cũ của `#1`:
        * `legacy_top2`: đạt `0.61 >= 0.58` -> lọt cướp ID `#1`!
        * `mini_attn`: DRM phạt `-0.08` kéo xuống `0.53 < 0.58` -> CHẶN CƯỚP ID thành công!
      - Kiểm chứng `get_summary()["attention_mode"]` ở cả 2 chế độ.
    """
    rng = np.random.default_rng(606)
    frame = _make_textured_frame(seed=606, h=720, w=1280)

    # Tạo bộ 3 vector đơn vị chính xác trong R^608:
    # <v1, v2> = 0.55, <v_cand, v1> = 0.61, <v_cand, v2> = 0.88
    b = _orthonormal_basis(rng, 3, 608)
    v1 = b[0]
    v2 = _unit(0.55 * b[0] + math.sqrt(1.0 - 0.55 * 0.55) * b[1])
    x_c = 0.61
    y_c = (0.88 - 0.55 * x_c) / math.sqrt(1.0 - 0.55 * 0.55)
    z_c = math.sqrt(max(0.0, 1.0 - x_c * x_c - y_c * y_c))
    v_cand = _unit(x_c * b[0] + y_c * b[1] + z_c * b[2])

    assert math.isclose(float(np.dot(v1, v2)), 0.55, abs_tol=1e-5)
    assert math.isclose(float(np.dot(v_cand, v1)), 0.61, abs_tol=1e-5)
    assert math.isclose(float(np.dot(v_cand, v2)), 0.88, abs_tol=1e-5)

    box_p1 = (240, 180, 320, 380)        # cách xa biên trái/trên -> exited_border=False
    box_p2 = (760, 180, 840, 380)        # cách xa #1 -> không interacting
    box_imposter = (255, 180, 335, 380)  # xuất hiện gần vị trí cũ #1 (dist=15px), cùng AR

    bbox_map = {box_p1: v1, box_p2: v2, box_imposter: v_cand}

    def _run_scenario(attn_mode: str) -> Tuple[AppearanceMemoryBank, Dict]:
        mb = AppearanceMemoryBank(
            feature_extractor=_DeterministicStubExtractor(bbox_map),  # type: ignore[arg-type]
            similarity_thresh=0.58,
            partial_sim_thresh=0.52,
            attention_mode=attn_mode,
            dormant_grace_sec=0.35,
            max_lost_sec=60.0,
            assumed_fps=30.0,
        )
        # Pha 1 (frames 0..4): #1 và #2 đồng hiện diện -> xác lập quan hệ 1 CL 2
        for f_idx in range(5):
            mb.process_frame(
                frame,
                frame_idx=f_idx,
                raw_detections=[
                    {"raw_id": 10, "bbox": box_p1, "conf": 0.92},
                    {"raw_id": 20, "bbox": box_p2, "conf": 0.92},
                ],
                dt=0.05,
            )
        assert 1 in mb.active_tracks and 2 in mb.active_tracks
        assert 2 in mb.active_tracks[1].coexisted_ids
        assert 1 in mb.active_tracks[2].coexisted_ids

        # Pha 2 (frames 5..45, tổng 4.1s): #1 mất dấu vào lost_tracks (> 3.0s), #2 vẫn active làm DRM
        for step in range(41):
            mb.process_frame(
                frame,
                frame_idx=5 + step,
                raw_detections=[{"raw_id": 20, "bbox": box_p2, "conf": 0.92}],
                dt=0.10,
            )
        assert 1 in mb.lost_tracks and 2 in mb.active_tracks
        assert mb.lost_tracks[1].lost_elapsed_sec > 3.0
        assert not mb.lost_tracks[1].exited_border

        # Pha 3 (frame 46): Kẻ lạ giống #2 (0.88) hơn #1 (0.61) xuất hiện gần chỗ #1
        out = mb.process_frame(
            frame,
            frame_idx=46,
            raw_detections=[
                {"raw_id": 20, "bbox": box_p2, "conf": 0.92},
                {"raw_id": 30, "bbox": box_imposter, "conf": 0.92},
            ],
            dt=0.10,
        )
        imp_res = next(r for r in out if r["raw_id"] == 30)
        return mb, imp_res

    mb_legacy, imp_legacy = _run_scenario("legacy_top2")
    mb_mini, imp_mini = _run_scenario("mini_attn")

    assert mb_legacy.get_summary()["attention_mode"] == "legacy_top2"
    assert mb_mini.get_summary()["attention_mode"] == "mini_attn"

    # legacy_top2 KHÔNG có DRM -> ứng viên đạt 0.61 >= 0.58 -> bị lọt cướp ID #1!
    assert imp_legacy["canonical_id"] == 1
    assert imp_legacy["reacquired"] is True
    assert math.isclose(float(imp_legacy["sim"]), 0.61, abs_tol=1e-3)

    # mini_attn CÓ DRM từ #2 đang active -> phạt -0.08 xuống 0.53 < 0.58 -> CHẶN CƯỚP ID!
    drm_vecs = collect_drm_vectors(mb_mini, mb_mini.lost_tracks[1], expected_dim=608)
    assert drm_vecs is not None and drm_vecs.shape == (1, 608)
    assert math.isclose(float(np.dot(drm_vecs[0], v2)), 1.0, abs_tol=1e-4)
    assert imp_mini["canonical_id"] != 1
    assert imp_mini["reacquired"] is False
    assert 1 in mb_mini.lost_tracks  # #1 vẫn được bảo toàn nguyên vẹn trong lost_tracks

    # Kiểm chứng fallback an toàn khi truyền attention_mode không hợp lệ
    mb_bad = AppearanceMemoryBank(
        feature_extractor=_DeterministicStubExtractor(bbox_map),  # type: ignore[arg-type]
        attention_mode="unknown_mode_xyz",
    )
    assert mb_bad.get_summary()["attention_mode"] == "mini_attn"


def test_cluster4_microbenchmark_under_budget() -> None:
    """
    Microbenchmark chi phí CPU thuần: 3 waiting tracks × 10 prototypes (608-D + 3×512-D parts + 8 DRM vectors)
    phải đạt trung bình `< 0.50 ms/frame`.
    """
    rng = np.random.default_rng(707)
    n_tracks = 3
    n_protos = 10
    n_drm = 8

    query = _unit(rng.standard_normal(608))
    cand_parts = np.stack([_unit(rng.standard_normal(512)) for _ in range(3)], axis=0)
    cand_vis = np.array([0.95, 0.90, 0.0], dtype=np.float32)

    pools: List[List[_Prototype]] = []
    drm_mats: List[np.ndarray] = []
    for _ in range(n_tracks):
        pool = [
            _Prototype(
                vector=_unit(rng.standard_normal(608)),
                anchor_frame_idx=k * 10,
                last_seen_frame=k * 10,
                count=int(rng.integers(1, 40)),
                quality_score=float(rng.uniform(0.55, 0.98)),
                part_vectors=np.stack([_unit(rng.standard_normal(512)) for _ in range(3)], axis=0),
                part_vis=np.array([0.95, 0.92, 0.90], dtype=np.float32),
            )
            for k in range(n_protos)
        ]
        pools.append(pool)
        drm_mats.append(np.stack([_unit(rng.standard_normal(608)) for _ in range(n_drm)], axis=0))

    # Warm-up
    for _ in range(25):
        for t in range(n_tracks):
            score_track_mini_attention(
                query, pools[t], cand_parts=cand_parts, cand_vis=cand_vis, drm_vectors=drm_mats[t]
            )

    block_iters = 100
    block_ms: List[float] = []
    for _ in range(5):
        t0 = time.perf_counter()
        for _ in range(block_iters):
            for t in range(n_tracks):
                s_fin, _, _ = score_track_mini_attention(
                    query, pools[t], cand_parts=cand_parts, cand_vis=cand_vis, drm_vectors=drm_mats[t]
                )
                assert 0.0 <= s_fin <= 1.0
        block_ms.append((time.perf_counter() - t0) * 1000.0 / float(block_iters))
    median_ms_per_frame = float(np.median(block_ms))
    mean_ms_per_frame = float(np.mean(block_ms))
    print(
        f"\n[WP86 Microbenchmark] 3 tracks x 10 protos (608-D + 3x512-D + 8 DRM): "
        f"median={median_ms_per_frame:.4f} ms/frame (mean={mean_ms_per_frame:.4f}, min={min(block_ms):.4f})"
    )
    assert median_ms_per_frame < 0.50, f"Vượt ngân sách 0.50 ms/frame: median={median_ms_per_frame:.4f} ms/frame"


# =============================================================================
# CỤM 5 — PHA 8B (`WP87`): PART-VISIBILITY BORDER-CLIP UNLOCK & HOPFIELD BETA=18
# =============================================================================


def test_cluster5_wp87_large_seated_border_person_unlocks_multi_proto_and_keeps_exited_border_flag() -> None:
    """
    Định lý 8B-1 (Positive): Mô phỏng đúng người cận cảnh lớn ngồi sát mép phải `#6/#16` trên `122135`
    (`1280×720`, `box=(720, 250, 1265, 718)`, `w/W=42.6% >= 25%`, `h/w=0.86 <= 2.0`, `conf=0.85`, 3/3 dải mask sạch).
    Phải thoát chết đói `1 prototype` (`len(prototypes) >= 2`, `ema_scale ∈ [0.35, 0.65]`) ĐỒNG THỜI vẫn giữ
    `recent_border_clip == True` để bảo toàn cơ chế `exited_border` nếu thực sự rời khỏi khung hình!
    """
    rng = np.random.default_rng(8701)
    frame = _make_textured_frame(seed=871, h=720, w=1280)
    basis = _orthonormal_basis(rng, 4, 608)
    e0, e1 = basis[0], basis[1]
    v_rot = _make_vec_with_sim(e0, e1, 0.62)  # góc xoay mới (0.38 < 0.62 < 0.80 -> cần nạp proto mới)

    box_right = (720, 250, 1265, 718)  # chạm mép phải x2=1265 > 1280-58=1222
    mask_full = np.ones((64, 64), dtype=np.float32)

    state = {"vec": e0}

    class _DynStub:
        uses_deep_embedding = True
        feature_dim = 608
        backend_info = "stub:wp87"

        def infer_slicing_mode(self, bbox):
            return "unified"

        def extract_batch(self, fr, bboxes, mode_overrides=None, masks=None, all_frame_bboxes=None):
            return [state["vec"].copy() for _ in bboxes]

        def extract(self, fr, bbox, mode_override=None):
            return state["vec"].copy()

    mb = AppearanceMemoryBank(
        feature_extractor=_DynStub(),  # type: ignore[arg-type]
        feature_update_interval=1,
        attention_mode="mini_attn",
    )
    dt = 1.0 / 30.0
    for f in range(1, 4):
        out = mb.process_frame(frame, f, [{"raw_id": 10, "bbox": box_right, "conf": 0.86, "mask": mask_full}], dt=dt)
        assert out[0]["is_border_clipped"] is True
        assert out[0]["is_clean"] is True
        assert 0.35 <= out[0]["ema_scale"] <= 0.65

    state["vec"] = v_rot
    for f in range(4, 10):
        out = mb.process_frame(frame, f, [{"raw_id": 10, "bbox": box_right, "conf": 0.86, "mask": mask_full}], dt=dt)
        assert out[0]["track_id"] == 1
        assert out[0]["is_clean"] is True

    tr1 = mb.active_tracks[1]
    assert len(tr1.prototypes) >= 2, f"Người lớn sát biên phải thoát chết đói 1 prototype, got {len(tr1.prototypes)}"
    assert tr1.recent_border_clip is True, "Phải giữ recent_border_clip=True để bảo vệ cổng exited_border!"


@pytest.mark.parametrize(
    "case_name,bbox,conf,is_interacting,mask",
    [
        ("doorway_sliver_215029", (4, 80, 130, 560), 0.90, False, np.ones((16, 8), dtype=np.float32)),
        ("medium_edge_w18pct", (1040, 160, 1270, 520), 0.90, False, np.ones((16, 8), dtype=np.float32)),
        ("large_edge_bbox_only_no_mask", (720, 250, 1265, 718), 0.90, False, None),
        ("large_edge_interacting", (720, 250, 1265, 718), 0.90, True, np.ones((16, 8), dtype=np.float32)),
        ("large_edge_low_conf_048", (720, 250, 1265, 718), 0.48, False, np.ones((16, 8), dtype=np.float32)),
        (
            "large_edge_only_1_of_3_strips_visible",
            (720, 250, 1265, 718),
            0.90,
            False,
            np.vstack([np.ones((5, 8), dtype=np.float32), np.zeros((11, 8), dtype=np.float32)]),
        ),
    ],
)
def test_cluster5_wp87_narrow_doorway_sliver_and_edge_attacks_stay_strictly_locked(
    case_name: str,
    bbox: Tuple[int, int, int, int],
    conf: float,
    is_interacting: bool,
    mask: Optional[np.ndarray],
) -> None:
    """Định lý 8B-1 (6 tấn công đối kháng): mọi khe cửa hẹp / BBox-only / tương tác / thiếu dải sạch PHẢI bị khóa cứng."""
    from src.models.reid.crop_quality import is_large_border_safe_foreground

    allowed = is_large_border_safe_foreground((720, 1280), bbox, conf, is_interacting, mask)
    assert allowed is False, f"Tấn công {case_name} không được phép mở khóa biên!"


def test_cluster5_wp87_hopfield_beta_18_reclaims_multiview_self_match_without_inflation() -> None:
    """
    Định lý 8B-2: Với `HOPFIELD_BETA == 18.0`, track đa góc nhìn `K=6` (`s1=0.66, s2..6=0.50`)
    kéo lại `S_hop >= 0.62` (chặt hơn hẳn `beta=10.0` vốn kéo tụt xuống `~0.58`), vẫn giữ tuyệt đối
    Anti-Inflation `<= 0.66` và tỷ số trội chất lượng `2.0931x` không đổi!
    """
    rng = np.random.default_rng(8702)
    b = _orthonormal_basis(rng, 7, 608)
    q = b[0]
    sims_target = [0.66, 0.50, 0.50, 0.50, 0.50, 0.50]
    p_mat = np.stack([_make_vec_with_sim(q, b[k + 1], sv) for k, sv in enumerate(sims_target)], axis=0)
    qs = np.full(6, 0.85, dtype=np.float32)
    cs = np.full(6, 10, dtype=np.int32)

    s_b10, _, _ = hopfield_quality_attention(q, p_mat, qs, cs, beta=10.0)
    s_b18, best_idx, _ = hopfield_quality_attention(q, p_mat, qs, cs)  # dùng mặc định HOPFIELD_BETA=18.0
    assert HOPFIELD_BETA == 18.0
    assert best_idx == 0
    assert s_b18 >= 0.62 and s_b18 > s_b10 + 0.035
    assert s_b18 <= 0.66 + 1e-6

    # Tỷ số trội chất lượng ở cùng s không đổi theo beta
    p_tie = np.stack([_make_vec_with_sim(q, b[1], 0.75), _make_vec_with_sim(q, b[2], 0.75)], axis=0)
    _, _, alpha_tie = hopfield_quality_attention(
        q, p_tie, np.array([0.95, 0.35], dtype=np.float32), np.array([50, 1], dtype=np.int32)
    )
    expected_ratio = (0.95 * math.sqrt(50.0) / 0.35) ** HOPFIELD_QUALITY_GAMMA
    assert math.isclose(float(alpha_tie[0] / alpha_tie[1]), expected_ratio, rel_tol=1e-4)
