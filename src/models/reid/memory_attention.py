"""
Tầng Model — Bộ 3 Mini-Attention Không Cần Huấn Luyện Lại (`Zero-Retrain Mini-Attention Engine`):
  1. Quality-Biased Hopfield Memory Attention (bất biến chống phóng đại điểm).
  2. Visibility-Gated 3-Part Cross-Attention (BPBreID-inspired, bất biến cắt đáy 100%).
  3. RAM + DRM Contrastive Distractor Attention (DAM4SAM-inspired, chặn biên phạt <= 0.08).
Thuần tầng Model: chỉ dùng stdlib + `numpy` (0 Torch, 0 HTTP, 0 Controller/View).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

DEFAULT_ATTENTION_MODE: str = "mini_attn"
VALID_ATTENTION_MODES: Tuple[str, ...] = ("mini_attn", "legacy_top2")
HOPFIELD_BETA: float = 18.0
HOPFIELD_QUALITY_GAMMA: float = 0.25
PART_ATTN_BETA: float = 6.0
PART_VIS_MIN_JOINT: float = 0.25
PART_BLEND_ETA: float = 0.30
PART_BLEND_ETA_OCCLUDED: float = 0.42
DRM_PENALTY_LAMBDA: float = 0.35
DRM_MARGIN_DELTA: float = 0.02
DRM_MIN_ACTIVATION: float = 0.45
DRM_MAX_PENALTY: float = 0.08


def _as_unit_vector(vec: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """Chuẩn hóa vector 1D `float32`; bỏ qua cấp phát nếu đã đạt chuẩn đơn vị."""
    if vec is None:
        return None
    arr = vec if (isinstance(vec, np.ndarray) and vec.dtype == np.float32 and vec.ndim == 1) else np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return None
    sq = float(np.dot(arr, arr))
    if not math.isfinite(sq):
        if not np.all(np.isfinite(arr)):
            return None
        norm = float(np.linalg.norm(arr.astype(np.float64)))
        return None if (norm <= 1e-6 or not math.isfinite(norm)) else (arr.astype(np.float64) / norm).astype(np.float32)
    if sq <= 1e-12:
        return None
    return arr if abs(sq - 1.0) <= 1e-3 else (arr / math.sqrt(sq)).astype(np.float32, copy=False)


def _as_f32_2d(mat: Optional[np.ndarray], expected_dim: int) -> Optional[np.ndarray]:
    """Đưa mảng đầu vào về dạng 2D `(N, expected_dim)` kiểu `float32`."""
    if mat is None or expected_dim <= 0:
        return None
    arr = mat if (isinstance(mat, np.ndarray) and mat.dtype == np.float32) else np.asarray(mat, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr if (arr.ndim == 2 and arr.shape[0] > 0 and arr.shape[1] == expected_dim) else None


def _softmax_weighted_score(logits: List[float], values: List[float]) -> Tuple[float, int, np.ndarray]:
    """Softmax dịch chuyển theo `max(logits)` chống tràn mũ và kẹp tổ hợp lồi `[min, max]`."""
    z_max = max(logits)
    best_idx = logits.index(z_max)
    weights = [math.exp(z - z_max) for z in logits]
    inv_sum = 1.0 / sum(weights)
    alpha_list = [w * inv_sum for w in weights]
    raw = sum(a * s for a, s in zip(alpha_list, values))
    s_lo, s_hi = min(values), max(values)
    score = s_lo if raw < s_lo else (s_hi if raw > s_hi else raw)
    return score, best_idx, np.array(alpha_list, dtype=np.float64)


def _is_clear_partial_occlusion(cand_vis: Optional[np.ndarray]) -> bool:
    """Đúng 1 dải `< 0.25` và ít nhất 2 dải `>= 0.55`."""
    if cand_vis is None:
        return False
    vals = cand_vis.tolist() if isinstance(cand_vis, np.ndarray) else list(cand_vis)
    return len(vals) >= 3 and sum(1 for v in vals if float(v) < PART_VIS_MIN_JOINT) == 1 and sum(1 for v in vals if float(v) >= 0.55) >= 2


def hopfield_quality_attention(
    query: np.ndarray,
    proto_vecs: np.ndarray,
    proto_qualities: np.ndarray,
    proto_counts: np.ndarray,
    beta: float = HOPFIELD_BETA,
    gamma: float = HOPFIELD_QUALITY_GAMMA,
) -> Tuple[float, int, np.ndarray]:
    """Định lý 1 — Quality-Biased Hopfield Memory Attention; trả `(S_hop, best_idx, alpha)`."""
    empty_alpha = np.empty(0, dtype=np.float64)
    q_vec = _as_unit_vector(query)
    p_mat = _as_f32_2d(proto_vecs, q_vec.shape[0]) if q_vec is not None else None
    if q_vec is None or p_mat is None:
        return 0.0, -1, empty_alpha

    sims = [0.0 if (not math.isfinite(d) or d < 0.0) else (1.0 if d > 1.0 else float(d)) for d in (p_mat @ q_vec).tolist()]
    if len(sims) == 1:
        return sims[0], 0, np.ones(1, dtype=np.float64)

    q_list = proto_qualities.tolist() if isinstance(proto_qualities, np.ndarray) else list(proto_qualities)
    c_list = proto_counts.tolist() if isinstance(proto_counts, np.ndarray) else list(proto_counts)
    if len(q_list) != len(sims) or len(c_list) != len(sims):
        raise ValueError(f"Kích thước quality/count ({len(q_list)}/{len(c_list)}) != K ({len(sims)}).")

    beta_f, gamma_f = float(beta), float(gamma)
    logits = [
        beta_f * s_k + gamma_f * math.log(
            (0.1 if q_k < 0.1 else (1.0 if q_k > 1.0 else float(q_k)))
            * math.sqrt(1.0 if c_k < 1.0 else (64.0 if c_k > 64.0 else float(c_k)))
        )
        for s_k, q_k, c_k in zip(sims, q_list, c_list)
    ]
    return _softmax_weighted_score(logits, sims)


def _aggregate_part_matrix(
    dots: np.ndarray,
    m_mat: np.ndarray,
    alphas: np.ndarray,
    n_parts: int,
    beta_part: float,
    tau: float,
) -> Tuple[Optional[float], float]:
    """Tổng hợp ma trận điểm 3-Part `(V, A)` trên tập khả kiến `m >= tau` với chuẩn hóa `tilde_alpha`."""
    mask = (m_mat >= tau) & (m_mat > 0.0)
    beta_f = float(beta_part)
    if mask.all():
        s_mat = np.clip(dots.astype(np.float64), 0.0, 1.0)
        s_max = s_mat.max(axis=1, keepdims=True)
        w = np.exp(beta_f * (s_mat - s_max)) * m_mat
        s_part_k = (w * s_mat).sum(axis=1) / np.maximum(w.sum(axis=1), 1e-12)
        alpha_v = np.maximum(alphas, 0.0)
        alpha_sum = float(alpha_v.sum())
        tilde_a = (alpha_v / alpha_sum) if alpha_sum > 1e-12 else np.full(alpha_v.size, 1.0 / alpha_v.size)
        return float(np.clip(tilde_a @ s_part_k, 0.0, 1.0)), float(m_mat.shape[1] / float(n_parts))

    row_ok = mask.any(axis=1)
    if not row_ok.any():
        return None, 0.0
    mask = mask[row_ok]
    m_ok = m_mat[row_ok]
    s_clean = np.where(mask, np.clip(dots[row_ok].astype(np.float64), 0.0, 1.0), 0.0)
    s_max = np.where(mask, s_clean, -np.inf).max(axis=1, keepdims=True)
    w = np.where(mask, m_ok * np.exp(beta_f * (s_clean - s_max)), 0.0)
    s_part_k = (w * s_clean).sum(axis=1) / np.maximum(w.sum(axis=1), 1e-12)
    alpha_v = np.maximum(alphas[row_ok], 0.0)
    alpha_sum = float(alpha_v.sum())
    tilde_a = (alpha_v / alpha_sum) if alpha_sum > 1e-12 else np.full(alpha_v.size, 1.0 / alpha_v.size)
    part_score = float(np.clip(tilde_a @ s_part_k, 0.0, 1.0))
    part_cov = float(np.clip(tilde_a @ (mask.sum(axis=1) / float(n_parts)), 0.0, 1.0))
    return part_score, part_cov


def part_visibility_cross_attention(
    cand_parts: Optional[np.ndarray],
    cand_vis: Optional[np.ndarray],
    proto_parts_list: Sequence[Optional[np.ndarray]],
    proto_vis_list: Sequence[Optional[np.ndarray]],
    proto_alpha: np.ndarray,
    beta_part: float = PART_ATTN_BETA,
    min_joint_vis: float = PART_VIS_MIN_JOINT,
) -> Tuple[Optional[float], float]:
    """Định lý 2 — Visibility-Gated 3-Part Cross-Attention; trả `(S_part, part_cov)`."""
    if cand_parts is None or cand_vis is None or not proto_parts_list or proto_alpha.size == 0:
        return None, 0.0
    q_parts = cand_parts if (isinstance(cand_parts, np.ndarray) and cand_parts.dtype == np.float32) else np.asarray(cand_parts, dtype=np.float32)
    if q_parts.ndim != 2 or q_parts.shape[0] == 0 or q_parts.shape[1] == 0:
        return None, 0.0
    n_parts, part_dim = q_parts.shape
    qv_raw = cand_vis.tolist() if isinstance(cand_vis, np.ndarray) else list(cand_vis)
    if len(qv_raw) != n_parts:
        return None, 0.0

    tau = max(0.0, float(min_joint_vis))
    qv = [0.0 if v < 0.0 else (1.0 if v > 1.0 else float(v)) for v in qv_raw]
    active_idx = [p for p, v in enumerate(qv) if v >= tau and v > 0.0]
    if not active_idx:
        return None, 0.0

    valid_parts, valid_vis, valid_idx = [], [], []
    limit = min(len(proto_parts_list), len(proto_vis_list), int(proto_alpha.size))
    for k in range(limit):
        pp, pv = proto_parts_list[k], proto_vis_list[k]
        if pp is None or pv is None:
            continue
        pp_arr = pp if (isinstance(pp, np.ndarray) and pp.dtype == np.float32) else np.asarray(pp, dtype=np.float32)
        if pp_arr.shape != (n_parts, part_dim) or len(pv) != n_parts:
            continue
        valid_parts.append(pp_arr)
        valid_vis.append(pv)
        valid_idx.append(k)
    if not valid_parts:
        return None, 0.0

    p_arr = np.array(valid_parts, dtype=np.float32)
    v_arr = np.clip(np.array(valid_vis, dtype=np.float64), 0.0, 1.0)
    all_active = len(active_idx) == n_parts
    p_act = p_arr.transpose(1, 0, 2) if all_active else p_arr[:, active_idx, :].transpose(1, 0, 2)
    q_act = q_parts[:, :, None] if all_active else q_parts[active_idx, :, None]
    dots = np.matmul(p_act, q_act)[:, :, 0].T
    m_mat = (v_arr if all_active else v_arr[:, active_idx]) * np.array(qv if all_active else [qv[p] for p in active_idx], dtype=np.float64)
    alphas = np.asarray(proto_alpha, dtype=np.float64)
    alphas = alphas if len(valid_idx) == alphas.size else alphas[valid_idx]
    return _aggregate_part_matrix(dots, m_mat, alphas, n_parts, beta_part, tau)


def drm_distractor_penalty(
    query: np.ndarray,
    ram_score: float,
    drm_vectors: Optional[np.ndarray],
    beta: float = HOPFIELD_BETA,
    lam: float = DRM_PENALTY_LAMBDA,
    delta0: float = DRM_MARGIN_DELTA,
    min_activation: float = DRM_MIN_ACTIVATION,
    max_penalty: float = DRM_MAX_PENALTY,
) -> Tuple[float, float]:
    """Định lý 3 — RAM + DRM Contrastive Distractor Attention; trả `(drm_penalty, drm_attn)`."""
    q_vec = _as_unit_vector(query) if (drm_vectors is not None and query is not None) else None
    d_mat = _as_f32_2d(drm_vectors, q_vec.shape[0]) if q_vec is not None else None
    if q_vec is None or d_mat is None:
        return 0.0, 0.0

    sims = [0.0 if (not math.isfinite(d) or d < 0.0) else (1.0 if d > 1.0 else float(d)) for d in (d_mat @ q_vec).tolist()]
    if len(sims) == 1:
        s_drm = sims[0]
    else:
        beta_f = float(beta)
        z_max = beta_f * max(sims)
        ws = [math.exp(beta_f * s - z_max) for s in sims]
        raw_d = sum(w * s for w, s in zip(ws, sims)) / sum(ws)
        s_lo, s_hi = min(sims), max(sims)
        s_drm = s_lo if raw_d < s_lo else (s_hi if raw_d > s_hi else raw_d)

    if s_drm < float(min_activation):
        return 0.0, s_drm
    excess = max(0.0, s_drm - float(ram_score) + float(delta0))
    return float(min(max(0.0, float(max_penalty)), max(0.0, float(lam)) * excess)), s_drm


def collect_drm_vectors(
    mb: Any,
    track: Any,
    expected_dim: int,
    max_distractors: int = 12,
) -> Optional[np.ndarray]:
    """Gom tối đa `max_distractors` `mean_feature` đơn vị từ `track.coexisted_ids` (ưu tiên `active` -> `hits`)."""
    coex_ids = getattr(track, "coexisted_ids", None) if (mb is not None and track is not None) else None
    if not coex_ids or expected_dim <= 0 or max_distractors <= 0:
        return None
    self_id = getattr(track, "track_id", None)
    active = getattr(mb, "active_tracks", None) or {}
    dormant = getattr(mb, "dormant_tracks", None) or {}
    lost = getattr(mb, "lost_tracks", None) or {}

    ranked: List[Tuple[int, int, int, int, np.ndarray]] = []
    for cid in coex_ids:
        if cid == self_id:
            continue
        other = active.get(cid)
        prio, sub_prio = (1, 1) if other is not None else ((0, 1) if cid in dormant else (0, 0))
        if other is None:
            other = dormant.get(cid, lost.get(cid))
        if other is None:
            continue
        unit_vec = _as_unit_vector(getattr(other, "mean_feature", None))
        if unit_vec is None or unit_vec.shape[0] != expected_dim:
            continue
        tie_id = -int(cid) if isinstance(cid, (int, np.integer)) else 0
        ranked.append((prio, int(getattr(other, "hits", 0)), sub_prio, tie_id, unit_vec))

    if not ranked:
        return None
    ranked.sort(key=lambda item: (item[0], item[1], item[2], item[3]), reverse=True)
    return np.array([item[4] for item in ranked[: int(max_distractors)]], dtype=np.float32)


def score_track_mini_attention(
    query: np.ndarray,
    pool: Sequence[Any],
    cand_parts: Optional[np.ndarray] = None,
    cand_vis: Optional[np.ndarray] = None,
    drm_vectors: Optional[np.ndarray] = None,
    part_blend_eta: float = PART_BLEND_ETA,
) -> Tuple[float, int, Dict[str, float]]:
    """Chấm điểm trọn bộ 3 tầng Mini-Attention; trả `(final_score, best_anchor_frame, debug_dict)`."""
    empty_dbg = {"hopfield": 0.0, "part": 0.0, "part_cov": 0.0, "eta": 0.0, "drm_attn": 0.0, "drm_pen": 0.0}
    q_vec = _as_unit_vector(query) if (pool and query is not None) else None
    if q_vec is None:
        return 0.0, -1, empty_dbg

    dim = q_vec.shape[0]
    vecs, quals, counts, anchors = [], [], [], []
    part_vecs: List[Optional[np.ndarray]] = []
    part_vis: List[Optional[np.ndarray]] = []
    use_parts = cand_parts is not None and cand_vis is not None
    for proto in pool:
        vec = getattr(proto, "vector", None)
        if vec is None or vec.size != dim:
            continue
        vecs.append(vec if (isinstance(vec, np.ndarray) and vec.dtype == np.float32 and vec.ndim == 1) else np.asarray(vec, dtype=np.float32).reshape(-1))
        quals.append(float(getattr(proto, "quality_score", 0.75)))
        counts.append(float(getattr(proto, "count", 1)))
        anchors.append(int(getattr(proto, "anchor_frame_idx", -1)))
        if use_parts:
            part_vecs.append(getattr(proto, "part_vectors", None))
            part_vis.append(getattr(proto, "part_vis", None))
    if not vecs:
        return 0.0, -1, empty_dbg

    s_hop, best_idx, alpha = hopfield_quality_attention(q_vec, np.array(vecs, dtype=np.float32), quals, counts)
    best_anchor = anchors[best_idx] if 0 <= best_idx < len(anchors) else -1
    part_score, part_cov = part_visibility_cross_attention(cand_parts, cand_vis, part_vecs, part_vis, alpha) if use_parts else (None, 0.0)
    base_eta = 0.0 if part_blend_eta < 0.0 else (1.0 if part_blend_eta > 1.0 else float(part_blend_eta))
    if part_score is not None and base_eta > 0.0:
        eta_eff = max(base_eta, PART_BLEND_ETA_OCCLUDED) if _is_clear_partial_occlusion(cand_vis) else base_eta
        s_ram = min(1.0, max(0.0, (1.0 - eta_eff) * s_hop + eta_eff * part_score))
    else:
        eta_eff, s_ram = 0.0, s_hop

    drm_pen, drm_attn = drm_distractor_penalty(q_vec, s_ram, drm_vectors)
    final_score = min(1.0, max(0.0, s_ram - drm_pen))
    return final_score, best_anchor, {
        "hopfield": s_hop,
        "part": float(part_score) if part_score is not None else 0.0,
        "part_cov": part_cov,
        "eta": eta_eff,
        "drm_attn": drm_attn,
        "drm_pen": drm_pen,
    }
