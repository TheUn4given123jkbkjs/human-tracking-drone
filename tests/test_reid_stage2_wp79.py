"""
Bộ kiểm thử đối kháng đồ thị & phản biện toán học cho Pha 7 / GĐ2 (WP79 & WP80):
Tầng 4c `OnlineIdentityConsolidator` (Must-Link / Cannot-Link Union-Find),
Cổng Không-Thời Gian, Bảo vệ `locked_id`, Nén Prototype cũ (`> 15s`) & Trần Bể `lost_tracks` (`<= 24`).

1. Cụm 1 — Đồ thị Union-Find Must-Link / Cannot-Link & Tấn công Bắc cầu (Anti-Transitive-Hijack):
   - Positive: Hợp nhất chuỗi bản sao 3 mắt xích `A(#1) ~ B(#2) ~ C(#3)` (`sim=0.86`) -> gộp về gốc `#1`,
     `len(lost_tracks)==1`, `find(1)==find(2)==find(3)==1`, `consolidated_unique_people==1`,
     `id_remap_table` cập nhật `2->1, 3->1`, sự kiện `CLONE_MERGED` có `layer=="4c"`.
   - Attack 1a (Bắc cầu xuôi `A~B` trước khi `A CL C`): `1 CL 3`, `sim(1,2)=0.90, sim(2,3)=0.88, sim(1,3)=0.85`
     -> gộp `2->1`, CHẶN TUYỆT ĐỐI `#3` (`find(1)!=find(3)`, `consolidated_unique_people==2`).
   - Attack 1b (Bắc cầu đảo ngược `B~C` trước): `1 CL 3`, `sim(2,3)=0.95 > sim(1,2)=0.86, sim(1,3)=0.70`
     -> gộp `3->2` trước, kế thừa hai chiều `cannot_link[2] <-> cannot_link[1]` để chặn `2->1` ở bước sau;
     kèm ca 4 nút cầu đôi (`1 CL 4`, `1~2` & `3~4` gộp song song rồi chặn `3~1`).
   - Attack 1c (Cannot-Link lịch sử vĩnh viễn): `record_coexistence({1, 3})` dù `tr.coexisted_ids` rỗng
     -> `can_merge(1, 3) is False` và từ chối gộp (kể cả sau khi ghép bản sao trung gian).

2. Cụm 2 — Ranh giới Ngưỡng Must-Link (`0.82`), Cổng Không-Thời Gian & Ưu tiên Gốc Khóa (`locked_id`):
   - Knife-Edge `0.82`: parametrize `0.815` (chặn) vs `0.825` (gộp) + chặn ca `max_p_sim=0.85` nhưng `mean_sim=0.72 < 0.76`.
   - Attack 2a (Spatio-Temporal Teleport): `sim=0.84 < 0.88`, `dist=1150px` trong `1280x720`, `dt_sep=0.3s`
     -> BỊ CHẶN (`merged==0`); đối chứng gần (`90px, 1.0s`) -> GỘP; đối chứng siêu khớp (`sim=0.90>=0.88`) -> GỘP;
     đối chứng rời mép (`exited_border=True`) -> GỘP.
   - Attack 2b (Bảo vệ `locked_id`): `#1` (unlocked) + `#5` (`is_locked=True`), `sim=0.92`
     -> `#5` PHẢI là gốc sống sót (`5 in lost_tracks`, `1 not in lost_tracks`, `find(1)==5`, `id_remap_table -> 5`).

3. Cụm 3 — Lost-Pool Prototype Pruning (`> 15s`), Hard Pool Cap (`<= 24`), End-to-End Telemetry & Hiệu năng:
   - Stale Pruning (`> 15s -> top-3`): `#1` (10 proto gồm anchor vàng `q=0.96, count=60` ở giữa, `lost=16s`) -> còn đúng 3 proto,
     giữ anchor vàng, bảo toàn chuẩn L2 `| ||m||_2 - 1 | < 1e-5`; đối chứng `#2` tươi (`5s`) giữ 10 proto,
     `#3` đang khóa (`is_locked=True, 20s`) được bảo toàn 10 proto.
   - Hard Cap (`<= 24`) & Bảo vệ `locked_id`: 30 track trực giao vào `lost_tracks`, trong đó `#7` (`is_locked=True, hits=1, lost=50s`)
     -> `len==24`, `#7` sống sót 100%, 6 track yếu cũ nhất bị loại trước, đủ 6 `LOST_CAP_EVICT` (`layer=="4c"`), 0 rác `id_remap_table`.
   - End-to-End `process_frame()` + `BBoxTelemetryStore` (`consolidated_unique_people < unique_canonical_ids`,
     `l4_memory["consolidated_people"]`) + Microbenchmark 24 lost tracks × 10 protos (608-D) `< 2.0 ms`.
"""

from __future__ import annotations

import math
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np
import pytest

from src.models.reid.identity_consolidator import OnlineIdentityConsolidator
from src.models.reid.memory_bank import AppearanceMemoryBank
from src.models.reid.prototype_gallery import TrackMemory, _Prototype
from src.models.telemetry import BBoxTelemetryStore

_DIM = 32
_HD_W, _HD_H = 1280, 720
_HD_DIAG = float(math.hypot(_HD_W, _HD_H))  # ≈ 1468.6048


# ---------------------------------------------------------------------------
# Công cụ Toán học Tất định (Cholesky Gram Construction & Stub Extractor)
# ---------------------------------------------------------------------------

def _basis(idx: int, dim: int = _DIM) -> np.ndarray:
    """Trả về vector đơn vị cơ sở chuẩn e_idx trong R^dim."""
    v = np.zeros(dim, dtype=np.float32)
    v[idx] = 1.0
    return v


def _vec_with_cos(u: np.ndarray, v_orth: np.ndarray, target_cos: float) -> np.ndarray:
    """Sinh vector đơn vị w = cos(theta)*u + sin(theta)*v_orth đạt đúng <u, w> == target_cos."""
    assert abs(float(np.dot(u, v_orth))) < 1e-6, "u và v_orth phải trực giao"
    assert -1.0 <= target_cos <= 1.0
    sin_val = math.sqrt(max(0.0, 1.0 - target_cos * target_cos))
    w = (target_cos * u + sin_val * v_orth).astype(np.float32)
    w /= float(np.linalg.norm(w))
    assert abs(float(np.dot(u, w)) - target_cos) < 1e-5
    assert abs(float(np.linalg.norm(w)) - 1.0) < 1e-5
    return w


def _vectors_from_gram(gram: Sequence[Sequence[float]], dim: int = _DIM) -> List[np.ndarray]:
    """Phân rã Cholesky G = L L^T tạo tập vector đơn vị trong R^dim khớp chính xác ma trận cosine mục tiêu."""
    g = np.asarray(gram, dtype=np.float64)
    chol = np.linalg.cholesky(g)
    n = g.shape[0]
    assert n <= dim
    vecs: List[np.ndarray] = []
    for i in range(n):
        v = np.zeros(dim, dtype=np.float32)
        v[:n] = chol[i].astype(np.float32)
        v /= float(np.linalg.norm(v))
        vecs.append(v)
    for i in range(n):
        for j in range(n):
            assert abs(float(np.dot(vecs[i], vecs[j])) - float(g[i, j])) < 1e-4, (
                f"Sai lệch cosine ({i},{j}): got {float(np.dot(vecs[i], vecs[j])):.5f} vs {g[i, j]:.5f}"
            )
    return vecs


class _DeterministicDeepExtractor:
    """Extractor giả lập tất định hoàn toàn (không cần GPU hay trọng số mạng)."""

    uses_deep_embedding: bool = True
    backend: str = "stub_deep_wp79"
    backend_info: str = "stub_deep_wp79 (32-D)"
    feature_dim: int = _DIM

    def __init__(self, vec_fn: Callable[[Tuple[int, int, int, int]], np.ndarray]):
        self._vec_fn = vec_fn

    def infer_slicing_mode(self, bbox: Tuple[int, int, int, int]) -> str:
        return "unified"

    def extract_batch(
        self,
        frame: np.ndarray,
        bboxes: Sequence[Tuple[int, int, int, int]],
        mode_overrides: Optional[Sequence[Optional[str]]] = None,
        **kwargs,
    ) -> List[np.ndarray]:
        out: List[np.ndarray] = []
        for b in bboxes:
            v = np.asarray(self._vec_fn(tuple(b)), dtype=np.float32).copy()
            n = float(np.linalg.norm(v))
            out.append(v / n if n > 1e-6 else v)
        return out

    def extract(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        mode_override: Optional[str] = None,
        **kwargs,
    ) -> np.ndarray:
        return self.extract_batch(frame, [bbox], mode_overrides=[mode_override], **kwargs)[0]


def _make_hd_textured_frame(w: int = _HD_W, h: int = _HD_H) -> np.ndarray:
    """Tạo khung hình HD 1280x720 sắc nét đều khắp khung để không bị loại bởi bộ lọc Laplacian."""
    rng = np.random.default_rng(202602)
    img = rng.integers(45, 210, size=(h, w, 3), dtype=np.uint8)
    img[::8, :, :] = 235
    img[:, ::8, :] = 25
    return img


def _make_bank(
    vec_fn: Optional[Callable[[Tuple[int, int, int, int]], np.ndarray]] = None,
    **overrides,
) -> AppearanceMemoryBank:
    fn = vec_fn if vec_fn is not None else (lambda _b: _basis(0))
    defaults = dict(
        feature_extractor=_DeterministicDeepExtractor(fn),
        similarity_thresh=0.58,
        partial_sim_thresh=0.52,
        dormant_grace_sec=0.35,
        border_exit_no_prox_sec=1.5,
        tentative_min_clean=3,
        tentative_max_frames=8,
        ambiguity_margin=0.05,
        adaptive_extraction=False,
        max_lost_sec=60.0,
        assumed_fps=30.0,
    )
    defaults.update(overrides)
    return AppearanceMemoryBank(**defaults)


def _make_lost_track(
    tid: int,
    vec: np.ndarray,
    bbox: Tuple[int, int, int, int] = (400, 160, 520, 480),
    first_frame: int = 1,
    last_frame: int = 30,
    hits: int = 30,
    lost_elapsed_sec: float = 3.0,
    exited_border: bool = False,
    is_locked: bool = False,
    quality: float = 0.85,
) -> TrackMemory:
    tr = TrackMemory(
        track_id=tid,
        initial_feature=vec,
        initial_bbox=bbox,
        frame_idx=first_frame,
        slicing_mode="unified",
        initial_quality=quality,
        uses_deep_embedding=True,
    )
    tr.first_seen_frame = int(first_frame)
    tr.last_seen_frame = int(last_frame)
    tr.hits = int(hits)
    tr.lost_elapsed_sec = float(lost_elapsed_sec)
    tr.exited_border = bool(exited_border)
    tr.is_locked = bool(is_locked)
    return tr


def _box_at_center(cx: int, cy: int, w: int = 120, h: int = 320) -> Tuple[int, int, int, int]:
    return (cx - w // 2, cy - h // 2, cx + w // 2, cy + h // 2)


# ===========================================================================
# CỤM 1 — ĐỒ THỊ UNION-FIND MUST-LINK / CANNOT-LINK & ANTI-TRANSITIVE-HIJACK
# ===========================================================================

def test_cluster1_positive_3_link_clone_chain_merges_to_oldest_root() -> None:
    """
    [Positive] Chuỗi bản sao 3 mắt xích A(#1) ~ B(#2) (`sim=0.86`) và B(#2) ~ C(#3) (`sim=0.86`),
    không có Cannot-Link, vị trí gần hợp lý:
    -> Cả 3 gộp về gốc `#1`, `len(mb.lost_tracks) == 1`, `1 in mb.lost_tracks`,
       `find(1) == find(2) == find(3) == 1`, `consolidated_unique_people == 1`,
       `id_remap_table` cập nhật `2->1, 3->1`, mọi sự kiện `CLONE_MERGED` có `layer == "4c"`.
    """
    v1, v2, v3 = _vectors_from_gram([
        [1.00, 0.86, 0.86],
        [0.86, 1.00, 0.86],
        [0.86, 0.86, 1.00],
    ])
    mb = _make_bank()
    mb.lost_tracks = {
        1: _make_lost_track(1, v1, bbox=_box_at_center(460, 320), first_frame=1, last_frame=30),
        2: _make_lost_track(2, v2, bbox=_box_at_center(480, 320), first_frame=40, last_frame=70),
        3: _make_lost_track(3, v3, bbox=_box_at_center(500, 320), first_frame=80, last_frame=110),
    }
    mb.next_canonical_id = 4
    mb.id_remap_table = {10: 1, 20: 2, 30: 3, 2: 2, 3: 3}

    evs: List[Dict] = []
    merged = mb.consolidator.consolidate_lost_pool(mb, frame_idx=120, frame_events=evs, frame_diag=_HD_DIAG)

    assert merged == 2, f"Chuỗi 3 bản sao phải gộp đúng 2 cạnh, got merged={merged}"
    assert len(mb.lost_tracks) == 1 and 1 in mb.lost_tracks
    assert mb.consolidator.find(1) == mb.consolidator.find(2) == mb.consolidator.find(3) == 1
    assert mb.consolidator.consolidated_unique_people == 1
    assert mb.consolidated_unique_people == 1
    assert mb.consolidator.get_alias_map() == {2: 1, 3: 1}
    assert mb.id_remap_table[20] == 1 and mb.id_remap_table[30] == 1
    assert mb.id_remap_table[2] == 1 and mb.id_remap_table[3] == 1
    assert mb.total_clone_merges == 2

    merge_evs = [ev for ev in evs if ev.get("type") == "CLONE_MERGED"]
    assert len(merge_evs) == 2
    assert all(ev.get("layer") == "4c" for ev in merge_evs), f"Mọi sự kiện CLONE_MERGED phải gắn layer='4c': {merge_evs}"
    assert all(ev.get("track_id") == 1 for ev in merge_evs)


def test_cluster1_attack1a_forward_transitive_hijack_blocked_by_cannot_link() -> None:
    """
    [Adversarial Attack 1a — Bắc cầu xuôi A~B trước khi A CL C]
    `#1` và `#3` từng đồng hiện diện (`1 CL 3`), `#2` sạch (chưa từng đồng hiện diện với ai);
    `sim(1,2)=0.90`, `sim(2,3)=0.88`, `sim(1,3)=0.85`:
    -> `#2` gộp vào `#1`, NHƯNG `#3` PHẢI BỊ CHẶN TUYỆT ĐỐI!
       `find(1) != find(3)`, `1 in mb.lost_tracks and 3 in mb.lost_tracks`, `consolidated_unique_people == 2`.
    """
    v1, v2, v3 = _vectors_from_gram([
        [1.00, 0.90, 0.85],
        [0.90, 1.00, 0.88],
        [0.85, 0.88, 1.00],
    ])
    tr1 = _make_lost_track(1, v1, bbox=_box_at_center(460, 320), first_frame=1, last_frame=30)
    tr2 = _make_lost_track(2, v2, bbox=_box_at_center(470, 320), first_frame=45, last_frame=75)
    tr3 = _make_lost_track(3, v3, bbox=_box_at_center(480, 320), first_frame=1, last_frame=30)
    tr1.coexisted_ids.add(3)
    tr3.coexisted_ids.add(1)

    mb = _make_bank()
    mb.lost_tracks = {1: tr1, 2: tr2, 3: tr3}
    mb.next_canonical_id = 4
    mb.id_remap_table = {10: 1, 20: 2, 30: 3}

    evs: List[Dict] = []
    merged = mb.consolidator.consolidate_lost_pool(mb, frame_idx=100, frame_events=evs, frame_diag=_HD_DIAG)

    assert merged == 1, f"Chỉ được phép gộp #2->#1, tuyệt đối chặn #3! got merged={merged}"
    assert mb.consolidator.find(1) == 1 and mb.consolidator.find(2) == 1
    assert mb.consolidator.find(3) == 3
    assert mb.consolidator.find(1) != mb.consolidator.find(3), "HIJACK BẮC CẦU! #1 và #3 vi phạm Cannot-Link!"
    assert 1 in mb.lost_tracks and 3 in mb.lost_tracks and 2 not in mb.lost_tracks
    assert mb.consolidator.can_merge(1, 3) is False
    assert mb.consolidator.consolidated_unique_people == 2
    assert mb.consolidated_unique_people == 2
    assert mb.id_remap_table[20] == 1 and mb.id_remap_table[30] == 3


def test_cluster1_attack1b_reverse_transitive_hijack_bc_first_propagates_cannot_link() -> None:
    """
    [Adversarial Attack 1b — Bắc cầu ĐẢO NGƯỢC B~C trước (khó hơn!)]
    `#1` và `#3` từng đồng hiện diện (`1 CL 3`), `#2` sạch;
    NHƯNG `sim(2,3)=0.95 > sim(1,2)=0.86` và `sim(1,3)=0.70`:
    -> Greedy highest-sim gộp `#3 -> #2` TRƯỚC; lúc này `cannot_link[#2]` PHẢI kế thừa `#1`
       và `cannot_link[#1]` PHẢI trỏ sang `#2` để chặn hoàn toàn việc gộp `#2 -> #1` ở bước kế tiếp!
       Kiểm chứng `find(2) == find(3) != find(1)`, `1 in mb.lost_tracks and 2 in mb.lost_tracks`,
       `consolidated_unique_people == 2`.
    """
    v1, v2, v3 = _vectors_from_gram([
        [1.00, 0.86, 0.70],
        [0.86, 1.00, 0.95],
        [0.70, 0.95, 1.00],
    ])
    tr1 = _make_lost_track(1, v1, bbox=_box_at_center(460, 320), first_frame=1, last_frame=30)
    tr2 = _make_lost_track(2, v2, bbox=_box_at_center(470, 320), first_frame=45, last_frame=75)
    tr3 = _make_lost_track(3, v3, bbox=_box_at_center(480, 320), first_frame=1, last_frame=30)
    tr1.coexisted_ids.add(3)
    tr3.coexisted_ids.add(1)

    mb = _make_bank()
    mb.lost_tracks = {1: tr1, 2: tr2, 3: tr3}
    mb.next_canonical_id = 4
    mb.id_remap_table = {10: 1, 20: 2, 30: 3}

    evs: List[Dict] = []
    merged = mb.consolidator.consolidate_lost_pool(mb, frame_idx=100, frame_events=evs, frame_diag=_HD_DIAG)

    assert merged == 1, f"Chỉ được gộp #3->#2 rồi PHẢI chặn #2->#1! got merged={merged}"
    assert mb.consolidator.find(2) == mb.consolidator.find(3) == 2
    assert mb.consolidator.find(1) == 1
    assert mb.consolidator.find(2) != mb.consolidator.find(1), "HIJACK ĐẢO NGƯỢC! Kế thừa Cannot-Link thất bại!"
    assert 1 in mb.lost_tracks and 2 in mb.lost_tracks and 3 not in mb.lost_tracks
    assert mb.consolidator.can_merge(1, 2) is False and mb.consolidator.can_merge(2, 1) is False
    assert 1 in mb.lost_tracks[2].coexisted_ids and 2 in mb.lost_tracks[1].coexisted_ids
    assert mb.consolidator.consolidated_unique_people == 2
    assert mb.consolidated_unique_people == 2
    assert mb.id_remap_table[30] == 2 and mb.id_remap_table[10] == 1


def test_cluster1_attack1b_bonus_4_node_parallel_double_merge_cl_bridge_blocked() -> None:
    """
    [Adversarial Attack 1b+ — Cầu 4 nút gộp song song]
    `1 CL 4`, cả `#2` và `#3` đều sạch: `sim(1,2)=0.95`, `sim(3,4)=0.94`, `sim(2,3)=0.90`:
    -> Pass 1 gộp song song `2->1` và `4->3`; Pass 2 PHẢI chặn tuyệt đối `3->1` do `cannot_link` lan truyền hai chiều!
    """
    v1, v2, v3, v4 = _vectors_from_gram([
        [1.00, 0.95, 0.86, 0.78],
        [0.95, 1.00, 0.90, 0.84],
        [0.86, 0.90, 1.00, 0.94],
        [0.78, 0.84, 0.94, 1.00],
    ])
    tr1 = _make_lost_track(1, v1, bbox=_box_at_center(440, 320), first_frame=1, last_frame=20)
    tr2 = _make_lost_track(2, v2, bbox=_box_at_center(450, 320), first_frame=30, last_frame=50)
    tr3 = _make_lost_track(3, v3, bbox=_box_at_center(460, 320), first_frame=60, last_frame=80)
    tr4 = _make_lost_track(4, v4, bbox=_box_at_center(470, 320), first_frame=1, last_frame=20)
    tr1.coexisted_ids.add(4)
    tr4.coexisted_ids.add(1)

    mb = _make_bank()
    mb.lost_tracks = {1: tr1, 2: tr2, 3: tr3, 4: tr4}
    mb.next_canonical_id = 5

    evs: List[Dict] = []
    merged = mb.consolidator.consolidate_lost_pool(mb, frame_idx=100, frame_events=evs, frame_diag=_HD_DIAG)

    assert merged == 2
    assert mb.consolidator.find(1) == mb.consolidator.find(2) == 1
    assert mb.consolidator.find(3) == mb.consolidator.find(4) == 3
    assert mb.consolidator.find(1) != mb.consolidator.find(3)
    assert mb.consolidator.can_merge(1, 3) is False
    assert set(mb.lost_tracks.keys()) == {1, 3}
    assert mb.consolidator.consolidated_unique_people == 2


def test_cluster1_attack1c_historical_cannot_link_never_forgotten() -> None:
    """
    [Adversarial Attack 1c — Cannot-Link lịch sử không bao giờ bị quên]
    Ghi nhận `record_coexistence({1, 3})` trong quá khứ ngay cả khi `tr1.coexisted_ids` và `tr3.coexisted_ids`
    rỗng (chưa được chép) và ngay cả khi một bản sao mới `#2` (cũng không có `coexisted_ids`) được ghép vào `#3`:
    -> `can_merge(1, 3) is False`, `consolidate_lost_pool` vẫn từ chối gộp `#1` với `#3` / `#2`.
    """
    e0, e1 = _basis(0), _basis(1)
    v1 = e0
    v3 = _vec_with_cos(e0, e1, 0.96)  # Ngoại hình gần như giống hệt!

    mb = _make_bank()
    mb.consolidator.record_coexistence({1, 3})
    assert mb.consolidator.can_merge(1, 3) is False
    assert mb.consolidator.can_merge(3, 1) is False

    # Cố tình để tr.coexisted_ids RỖNG để chứng minh DSU _cannot_link tự bảo vệ độc lập!
    tr1 = _make_lost_track(1, v1, bbox=_box_at_center(460, 320), first_frame=1, last_frame=30)
    tr3 = _make_lost_track(3, v3, bbox=_box_at_center(465, 320), first_frame=35, last_frame=60)
    assert len(tr1.coexisted_ids) == 0 and len(tr3.coexisted_ids) == 0

    mb.lost_tracks = {1: tr1, 3: tr3}
    mb.next_canonical_id = 4

    evs: List[Dict] = []
    merged = mb.consolidator.consolidate_lost_pool(mb, frame_idx=80, frame_events=evs, frame_diag=_HD_DIAG)
    assert merged == 0, "Cannot-Link lịch sử trong DSU PHẢI chặn gộp #1 và #3 dù tr.coexisted_ids rỗng!"
    assert set(mb.lost_tracks.keys()) == {1, 3}
    assert mb.consolidator.find(1) != mb.consolidator.find(3)

    # Tiếp tục thả thêm bản sao sạch #2 khớp cực mạnh với #3 (sim=0.99) và khớp #1 (sim=0.95)
    v2 = _vec_with_cos(v3, _basis(2), 0.99)
    tr2 = _make_lost_track(2, v2, bbox=_box_at_center(468, 320), first_frame=65, last_frame=90)
    assert len(tr2.coexisted_ids) == 0
    mb.lost_tracks[2] = tr2

    evs2: List[Dict] = []
    merged2 = mb.consolidator.consolidate_lost_pool(mb, frame_idx=100, frame_events=evs2, frame_diag=_HD_DIAG)
    assert merged2 == 1
    assert mb.consolidator.find(2) == mb.consolidator.find(3) == 2
    assert mb.consolidator.find(1) == 1
    assert mb.consolidator.can_merge(1, 2) is False
    assert set(mb.lost_tracks.keys()) == {1, 2}
    assert mb.consolidator.consolidated_unique_people == 2


# ===========================================================================
# CỤM 2 — RANH GIỚI NGƯỠNG 0.82, CỔNG KHÔNG-THỜI GIAN & BẢO VỆ LOCKED_ID
# ===========================================================================

@pytest.mark.parametrize("pair_sim,expected_merged", [(0.815, 0), (0.825, 1)])
def test_cluster2_knife_edge_must_link_threshold_082(pair_sim: float, expected_merged: int) -> None:
    """
    [Knife-Edge Threshold 0.82] Với 2 track có `mean_sim == max_p_sim`:
    - Tại `0.815 < 0.82`: KHÔNG gộp (`merged == 0`).
    - Tại `0.825 >= 0.82`: GỘP thành công (`merged == 1`).
    """
    e0, e1 = _basis(0), _basis(1)
    v1 = e0
    v2 = _vec_with_cos(e0, e1, pair_sim)

    mb = _make_bank()
    mb.lost_tracks = {
        1: _make_lost_track(1, v1, bbox=_box_at_center(460, 320), first_frame=1, last_frame=30),
        2: _make_lost_track(2, v2, bbox=_box_at_center(470, 320), first_frame=40, last_frame=70),
    }
    mb.next_canonical_id = 3

    evs: List[Dict] = []
    merged = mb.consolidator.consolidate_lost_pool(mb, frame_idx=90, frame_events=evs, frame_diag=_HD_DIAG)
    assert merged == expected_merged, f"Tại sim={pair_sim}: kỳ vọng merged={expected_merged}, got {merged}"
    if expected_merged == 0:
        assert set(mb.lost_tracks.keys()) == {1, 2}
        assert mb.consolidator.find(1) != mb.consolidator.find(2)
    else:
        assert set(mb.lost_tracks.keys()) == {1}
        assert mb.consolidator.find(2) == 1


def test_cluster2_mean_sim_guard_blocks_high_max_p_sim_with_low_mean_sim() -> None:
    """
    [Mean-Sim Guard] Dù tồn tại 1 cặp prototype có `max_p_sim = 0.85 >= 0.82`,
    nhưng `mean_sim = 0.72 < 0.76` (`0.82 - 0.06`) -> PHẢI BỊ CHẶN (`merged == 0`)!
    """
    e0, e1, e2, e3 = _basis(0), _basis(1), _basis(2), _basis(3)
    # Track 1: mean = e0, protos = [e0, vec(e0, e1, 0.85)]
    # Track 2: mean = vec(e0, e2, 0.72) -> mean_sim(1,2) == 0.72 < 0.76,
    #          NHƯNG có 1 prototype khớp chính xác 0.85 với e0 -> max_p_sim == 0.85 >= 0.82!
    tr1 = _make_lost_track(1, e0, bbox=_box_at_center(460, 320), first_frame=1, last_frame=30)
    tr2 = _make_lost_track(2, _vec_with_cos(e0, e2, 0.72), bbox=_box_at_center(470, 320), first_frame=40, last_frame=70)
    tr2.prototypes.append(
        _Prototype(vector=_vec_with_cos(e0, e3, 0.85), anchor_frame_idx=55, last_seen_frame=55, count=2, quality_score=0.80)
    )
    # Xác nhận chính xác thiết lập toán học: mean_sim == 0.72 < 0.76 và max_p_sim == 0.85 >= 0.82
    assert float(np.dot(tr1.mean_feature, tr2.mean_feature)) == pytest.approx(0.72, abs=1e-4)
    assert max(float(np.dot(pa.vector, pb.vector)) for pa in tr1.prototypes for pb in tr2.prototypes) == pytest.approx(0.85, abs=1e-4)

    mb = _make_bank()
    mb.lost_tracks = {1: tr1, 2: tr2}
    mb.next_canonical_id = 3

    evs: List[Dict] = []
    merged = mb.consolidator.consolidate_lost_pool(mb, frame_idx=90, frame_events=evs, frame_diag=_HD_DIAG)
    assert merged == 0, f"max_p_sim=0.85 nhưng mean_sim=0.72 < 0.76 PHẢI bị chặn! got merged={merged}"
    assert set(mb.lost_tracks.keys()) == {1, 2}


def test_cluster2_attack2a_spatio_temporal_teleport_blocked_with_controls() -> None:
    """
    [Adversarial Attack 2a — Spatio-Temporal Gate]
    - Attack: `sim = 0.84` (< 0.88), không `coexisted`, `exited_border = False`, khoảng cách `1150 px`
      trong khung `1280x720` (`frame_diag ≈ 1468.6`), `dt_sep = 0.3s` (9 frame @ 30fps) -> BỊ CHẶN (`merged == 0`)!
    - Đối chứng 1 (Gần & hợp lý): cùng `sim = 0.84`, cách `90 px` sau `1.0s` (30 frame) -> GỘP (`merged == 1`).
    - Đối chứng 2 (Siêu khớp ngoại hình): `sim = 0.90 >= 0.88` dù cách `1150 px` sau `0.3s` -> GỘP (`merged == 1`).
    - Đối chứng 3 (Rời mép `exited_border=True`): `sim = 0.84`, cách `1150 px` sau `0.3s` -> GỘP (`merged == 1`).
    """
    e0, e1 = _basis(0), _basis(1)
    v_a = e0
    v_b_084 = _vec_with_cos(e0, e1, 0.84)
    v_b_090 = _vec_with_cos(e0, e1, 0.90)

    # 1. Attack: 1150 px trong 0.3s (9 frame @ 30fps), sim = 0.84 < 0.88, exited_border = False
    mb_atk = _make_bank(assumed_fps=30.0)
    mb_atk.lost_tracks = {
        1: _make_lost_track(1, v_a, bbox=_box_at_center(60, 360), first_frame=1, last_frame=100, exited_border=False),
        2: _make_lost_track(2, v_b_084, bbox=_box_at_center(1210, 360), first_frame=109, last_frame=120, exited_border=False),
    }
    assert math.hypot(1210 - 60, 360 - 360) == pytest.approx(1150.0)
    evs_atk: List[Dict] = []
    assert mb_atk.consolidator.consolidate_lost_pool(mb_atk, frame_idx=130, frame_events=evs_atk, frame_diag=_HD_DIAG) == 0
    assert set(mb_atk.lost_tracks.keys()) == {1, 2}

    # 2. Control 1: cùng sim = 0.84 nhưng cách 90 px sau 1.0s (30 frame @ 30fps) -> GỘP
    mb_near = _make_bank(assumed_fps=30.0)
    mb_near.lost_tracks = {
        1: _make_lost_track(1, v_a, bbox=_box_at_center(400, 360), first_frame=1, last_frame=100, exited_border=False),
        2: _make_lost_track(2, v_b_084, bbox=_box_at_center(490, 360), first_frame=130, last_frame=145, exited_border=False),
    }
    evs_near: List[Dict] = []
    assert mb_near.consolidator.consolidate_lost_pool(mb_near, frame_idx=160, frame_events=evs_near, frame_diag=_HD_DIAG) == 1
    assert set(mb_near.lost_tracks.keys()) == {1} and mb_near.consolidator.find(2) == 1

    # 3. Control 2: sim = 0.90 >= 0.88 -> cho phép gộp toàn khung dù cách 1150 px sau 0.3s
    mb_strong = _make_bank(assumed_fps=30.0)
    mb_strong.lost_tracks = {
        1: _make_lost_track(1, v_a, bbox=_box_at_center(60, 360), first_frame=1, last_frame=100, exited_border=False),
        2: _make_lost_track(2, v_b_090, bbox=_box_at_center(1210, 360), first_frame=109, last_frame=120, exited_border=False),
    }
    evs_strong: List[Dict] = []
    assert mb_strong.consolidator.consolidate_lost_pool(mb_strong, frame_idx=130, frame_events=evs_strong, frame_diag=_HD_DIAG) == 1
    assert set(mb_strong.lost_tracks.keys()) == {1} and mb_strong.consolidator.find(2) == 1

    # 4. Control 3: exited_border = True -> cho phép gộp toàn khung ngay cả ở sim = 0.84
    mb_border = _make_bank(assumed_fps=30.0)
    mb_border.lost_tracks = {
        1: _make_lost_track(1, v_a, bbox=_box_at_center(60, 360), first_frame=1, last_frame=100, exited_border=True),
        2: _make_lost_track(2, v_b_084, bbox=_box_at_center(1210, 360), first_frame=109, last_frame=120, exited_border=False),
    }
    evs_border: List[Dict] = []
    assert mb_border.consolidator.consolidate_lost_pool(mb_border, frame_idx=130, frame_events=evs_border, frame_diag=_HD_DIAG) == 1
    assert set(mb_border.lost_tracks.keys()) == {1}


def test_cluster2_attack2b_locked_id_always_survives_as_root_over_smaller_id() -> None:
    """
    [Adversarial Attack 2b — Bảo vệ tuyệt đối `locked_id` làm gốc]
    `#1` (không khóa) và `#5` (`is_locked=True`) là bản sao (`sim = 0.92`, gần nhau):
    -> `#5` PHẢI là gốc sống sót (`5 in mb.lost_tracks`, `1 not in mb.lost_tracks`,
       `find(1) == 5`, `mb.id_remap_table` trỏ `1 -> 5`), KHÔNG BAO GIỜ gộp ngược `#5 -> #1`!
    """
    e0, e1 = _basis(0), _basis(1)
    v1 = e0
    v5 = _vec_with_cos(e0, e1, 0.92)

    mb = _make_bank()
    mb.lost_tracks = {
        1: _make_lost_track(1, v1, bbox=_box_at_center(460, 320), first_frame=1, last_frame=30, is_locked=False),
        5: _make_lost_track(5, v5, bbox=_box_at_center(480, 320), first_frame=40, last_frame=70, is_locked=True),
    }
    mb.locked_target_id = 5
    mb.next_canonical_id = 6
    mb.id_remap_table = {1: 1, 10: 1, 50: 5}

    evs: List[Dict] = []
    merged = mb.consolidator.consolidate_lost_pool(mb, frame_idx=100, frame_events=evs, frame_diag=_HD_DIAG)

    assert merged == 1
    assert 5 in mb.lost_tracks and 1 not in mb.lost_tracks, "CẤM gộp ngược locked_id #5 vào #1!"
    assert mb.lost_tracks[5].is_locked is True
    assert mb.consolidator.find(1) == 5 and mb.consolidator.find(5) == 5
    assert mb.id_remap_table[1] == 5 and mb.id_remap_table[10] == 5 and mb.id_remap_table[50] == 5
    assert mb.consolidator.consolidated_unique_people == 1
    assert any(
        ev.get("type") == "CLONE_MERGED" and ev.get("layer") == "4c" and ev.get("track_id") == 5 and ev.get("dropped_id") == 1
        for ev in evs
    )


# ===========================================================================
# CỤM 3 — PROTOTYPE PRUNING (> 15s), HARD CAP (<= 24), TELEMETRY & BENCHMARK
# ===========================================================================

def _build_10_proto_track(
    tid: int,
    lost_elapsed_sec: float,
    is_locked: bool = False,
    golden_idx: int = 4,
    zero_mean_feature: bool = False,
) -> Tuple[TrackMemory, np.ndarray]:
    """Tạo track 10 prototype với anchor vàng (q=0.96, count=60) nằm tại vị trí giữa danh sách."""
    base = _basis(tid % 16)
    tr = _make_lost_track(tid, base, lost_elapsed_sec=lost_elapsed_sec, is_locked=is_locked)
    tr.prototypes = []
    golden_vec = _vec_with_cos(base, _basis((tid + 1) % 16), 0.77)
    for idx in range(10):
        if idx == golden_idx:
            tr.prototypes.append(
                _Prototype(vector=golden_vec.copy(), anchor_frame_idx=50, last_seen_frame=80, count=60, quality_score=0.96)
            )
        else:
            v_i = _vec_with_cos(base, _basis((tid + 2 + idx) % _DIM), 0.55 + 0.03 * idx)
            tr.prototypes.append(
                _Prototype(
                    vector=v_i,
                    anchor_frame_idx=10 + idx,
                    last_seen_frame=20 + idx,
                    count=1 + (idx % 5),
                    quality_score=0.45 + 0.03 * idx,
                )
            )
    if zero_mean_feature:
        tr.mean_feature = np.array([], dtype=np.float32)
    else:
        tr.mean_feature = base.copy()
    return tr, golden_vec


def test_cluster3_stale_prototype_pruning_over_15s_preserves_anchor_fresh_and_locked() -> None:
    """
    [Stale Prototype Pruning > 15.0s -> top-3]
    - Track không khóa `#1` có 10 prototype (anchor vàng `q=0.96, count=60` ở giữa danh sách), `lost=16.0s > 15.0s`:
      -> nén xuống đúng 3 prototype, anchor vàng `count=60` PHẢI được giữ lại, `| ||mean_feature||_2 - 1 | < 1e-5`.
    - Đối chứng 1: Track tươi `#2` (`lost=5.0s <= 15.0s`) giữ nguyên toàn bộ 10 prototype.
    - Đối chứng 2: Track đang khóa `#3` (`is_locked=True, lost=20.0s`) KHÔNG bị cắt xén (giữ nguyên 10 prototype).
    - Kiểm chứng thêm: Track cũ `#4` có `mean_feature` rỗng được tái dựng với chuẩn đơn vị L2 `| ||m||_2 - 1 | < 1e-5`.
    """
    tr1, golden_vec1 = _build_10_proto_track(1, lost_elapsed_sec=16.0, is_locked=False, golden_idx=4)
    tr2, _ = _build_10_proto_track(2, lost_elapsed_sec=5.0, is_locked=False, golden_idx=4)
    tr3, _ = _build_10_proto_track(3, lost_elapsed_sec=20.0, is_locked=True, golden_idx=4)
    tr4, golden_vec4 = _build_10_proto_track(4, lost_elapsed_sec=18.0, is_locked=False, golden_idx=5, zero_mean_feature=True)

    mb = _make_bank()
    mb.lost_tracks = {1: tr1, 2: tr2, 3: tr3, 4: tr4}
    evs: List[Dict] = []

    pruned, evicted = mb.consolidator.prune_and_cap_lost_pool(mb, frame_idx=500, frame_events=evs, frame_diag=_HD_DIAG)

    assert pruned == 14, f"2 track cũ không khóa (#1, #4) phải cắt đúng 7+7=14 proto, got {pruned}"
    assert evicted == 0

    # Track #1: đúng 3 prototype, giữ anchor vàng count=60 & chuẩn L2 của mean_feature
    assert len(tr1.prototypes) == 3
    assert any(p.count == 60 and p.quality_score == pytest.approx(0.96) and float(np.dot(p.vector, golden_vec1)) > 0.9999 for p in tr1.prototypes), (
        "Anchor vàng (count=60, q=0.96) PHẢI được bảo toàn khi nén stale!"
    )
    assert abs(float(np.linalg.norm(tr1.mean_feature)) - 1.0) < 1e-5

    # Track #2 tươi (5s): giữ nguyên 10 prototype
    assert len(tr2.prototypes) == 10

    # Track #3 đang khóa (20s): bảo vệ hoàn toàn theo Định lý 4
    assert len(tr3.prototypes) == 10

    # Track #4 có mean_feature ban đầu rỗng: tái dựng & bảo toàn chuẩn đơn vị L2
    assert len(tr4.prototypes) == 3
    assert any(p.count == 60 and float(np.dot(p.vector, golden_vec4)) > 0.9999 for p in tr4.prototypes)
    assert tr4.mean_feature.size == _DIM
    assert abs(float(np.linalg.norm(tr4.mean_feature)) - 1.0) < 1e-5


def test_cluster3_hard_lost_pool_cap_24_protects_locked_evicts_weakest_and_cleans_remap() -> None:
    """
    [Hard Lost-Pool Cap <= 24 & Bảo vệ `locked_id`]
    Đưa 30 track trực giao (không gộp được) vào `mb.lost_tracks`:
    - `#7`: `is_locked=True, hits=1, lost_elapsed_sec=50.0` (điểm ưu tiên thấp nhất nếu không khóa).
    - 6 track yếu cũ (`#25..#30`): `hits=5, lost_elapsed_sec=40.0`.
    - 23 track mới mạnh (`#1..#6, #8..#24`): `hits=200, lost_elapsed_sec=2.0`.
    Chạy `prune_and_cap_lost_pool`:
    -> `len(mb.lost_tracks) == 24`, `#7` ĐƯỢC BẢO TOÀN 100%, đúng 6 track yếu cũ `#25..#30` bị loại,
       phát đủ 6 sự kiện `LOST_CAP_EVICT` (`layer=="4c"`), và `mb.id_remap_table` không còn rác trỏ tới ID bị loại!
    """
    mb = _make_bank()
    weak_ids = set(range(25, 31))
    strong_ids = set(range(1, 25)) - {7}

    for tid in range(1, 31):
        vec = _basis(tid - 1, dim=32)
        if tid == 7:
            tr = _make_lost_track(tid, vec, hits=1, lost_elapsed_sec=50.0, is_locked=True)
        elif tid in weak_ids:
            tr = _make_lost_track(tid, vec, hits=5, lost_elapsed_sec=40.0, is_locked=False)
        else:
            tr = _make_lost_track(tid, vec, hits=200, lost_elapsed_sec=2.0, is_locked=False)
        mb.lost_tracks[tid] = tr
        mb.id_remap_table[100 + tid] = tid
        mb.consolidator.register_id(tid)
    mb.locked_target_id = 7
    mb.next_canonical_id = 31

    evs: List[Dict] = []
    _, evicted = mb.consolidator.prune_and_cap_lost_pool(mb, frame_idx=600, frame_events=evs, frame_diag=_HD_DIAG)

    assert evicted == 6
    assert len(mb.lost_tracks) == 24
    assert 7 in mb.lost_tracks, "Mục tiêu khóa #7 PHẢI được bảo toàn 100% dù hits=1, lost=50s!"
    assert strong_ids.issubset(set(mb.lost_tracks.keys())), "Các track mới mạnh không được bị loại trước track yếu cũ!"
    assert weak_ids.isdisjoint(set(mb.lost_tracks.keys())), f"6 track yếu cũ phải bị loại hết: còn {weak_ids & set(mb.lost_tracks.keys())}"

    evict_evs = [ev for ev in evs if ev.get("type") == "LOST_CAP_EVICT"]
    assert len(evict_evs) == 6
    assert all(ev.get("layer") == "4c" for ev in evict_evs)
    assert {ev["track_id"] for ev in evict_evs} == weak_ids

    # Đảm bảo id_remap_table không còn rác trỏ tới bất kỳ ID đã bị loại nào
    assert all(cid not in weak_ids for cid in mb.id_remap_table.values()), (
        f"id_remap_table vẫn còn rác trỏ tới track đã bị loại: {mb.id_remap_table}"
    )
    assert mb.id_remap_table[107] == 7


def test_cluster3_end_to_end_process_frame_telemetry_and_microbenchmark() -> None:
    """
    [End-to-End `AppearanceMemoryBank.process_frame()` + `BBoxTelemetryStore` + Microbenchmark]
    - Phần A: Chạy chuỗi frame thật qua `process_frame()` sinh 2 canonical ID rời rạc (`#1`, `#2`)
      của cùng 1 người (không đồng hiện diện), đưa cả 2 vào `lost_tracks` để Tầng 4c hợp nhất:
      -> `summary["consolidated_unique_people"] < summary["unique_canonical_ids"]`,
         `consolidated_unique_people == 1`, `BBoxTelemetryStore` ghi nhận `l4_memory["consolidated_people"] == 1`.
    - Phần B: Microbenchmark trung bình `consolidate_lost_pool + prune_and_cap_lost_pool`
      trên 24 lost tracks × 10 prototypes (608-D thật) phải `< 2.0 ms`.
    """
    # --- Phần A: End-to-End process_frame() + BBoxTelemetryStore ---
    frame = _make_hd_textured_frame()
    e0, e1 = _basis(0), _basis(1)
    v_person_main = e0
    # Góc lưng tạm thời khác xa mặt trước (0.48 < 0.58) khiến hệ thống cấp ID mới #2,
    # sau đó người đó quay lại góc mặt chính (v_person_main) nên #2 học được góc chính và mean tiến sát e0!
    v_person_back = _vec_with_cos(e0, e1, 0.48)
    state = {"vec": v_person_main}

    mb = _make_bank(
        lambda _b: state["vec"],
        dormant_grace_sec=0.30,
        tentative_min_clean=3,
        tentative_max_frames=4,
        assumed_fps=10.0,
    )
    dt = 0.1
    box_a = _box_at_center(460, 320)
    box_b = _box_at_center(490, 320)

    # 1. Người #1 xuất hiện sạch 6 frame (raw#10) -> rời khỏi khung vào lost_tracks
    f_idx = 1
    for _ in range(6):
        out = mb.process_frame(frame, f_idx, [{"raw_id": 10, "bbox": box_a, "conf": 0.92}], dt=dt)
        assert out[0]["track_id"] == 1
        f_idx += 1
    for _ in range(6):  # 0.6s > dormant 0.30s -> #1 vào lost_tracks
        mb.process_frame(frame, f_idx, [], dt=dt)
        f_idx += 1
    assert 1 in mb.lost_tracks

    # 2. Người đó quay lại từ góc lưng (sim=0.48 < 0.58) với raw#20 trong 5 frame sạch -> promote thành NEW_ID #2
    state["vec"] = v_person_back
    cid2 = -1
    for _ in range(6):
        out = mb.process_frame(frame, f_idx, [{"raw_id": 20, "bbox": box_b, "conf": 0.92}], dt=dt)
        cid2 = out[0]["track_id"]
        f_idx += 1
    assert cid2 == 2, f"Phải sinh ID rời rạc #2 khi quay lưng sim=0.48, got {cid2}"
    assert 1 in mb.lost_tracks and 2 in mb.active_tracks

    # 3. Khi đang active (#2), người đó quay sang góc chính (v_person_main) trong 18 frame
    #    -> nạp thêm prototype góc chính và kéo mean_feature của #2 lại gần #1 (> 0.85)
    state["vec"] = v_person_main
    for _ in range(18):
        out = mb.process_frame(frame, f_idx, [{"raw_id": 20, "bbox": box_b, "conf": 0.92}], dt=dt)
        assert out[0]["track_id"] == 2
        f_idx += 1
    assert float(np.dot(mb.active_tracks[2].mean_feature, mb.lost_tracks[1].mean_feature)) >= 0.82

    # 4. #2 rời khung -> đi qua dormant -> vào lost_tracks -> Tầng 4c TỰ ĐỘNG hợp nhất #2 -> #1!
    merged_event_seen = False
    for _ in range(6):
        mb.process_frame(frame, f_idx, [], dt=dt)
        if any(ev.get("type") == "CLONE_MERGED" and ev.get("layer") == "4c" for ev in mb.last_frame_events):
            merged_event_seen = True
        f_idx += 1

    summary = mb.get_summary()
    assert merged_event_seen, "Tầng 4c phải tự động phát CLONE_MERGED (layer='4c') khi #2 vào lost_tracks!"
    assert summary["unique_canonical_ids"] == 2
    assert summary["consolidated_unique_people"] == 1
    assert summary["consolidated_unique_people"] < summary["unique_canonical_ids"]
    assert summary["total_clone_merges"] >= 1
    assert set(mb.lost_tracks.keys()) == {1}

    # 5. Kiểm chứng BBoxTelemetryStore ghi nhận đúng `l4_memory["consolidated_people"]` & `consolidated_unique_people`
    store = BBoxTelemetryStore()
    store.start_session("wp79_e2e", model="yolo26n_seg_uav_v2", source_type="file")
    store.record_frame(
        frame_idx=f_idx,
        raw_detections=[],
        stabilized=[],
        status_meta={"state": "live", "frame_w": _HD_W, "frame_h": _HD_H, "fps": 30.0},
        layer_metrics={
            "mem_active": summary["active_tracks_count"],
            "mem_dormant": summary["dormant_tracks_count"],
            "mem_lost": summary["lost_tracks_count"],
            "consolidated_people": mb.consolidated_unique_people,
            "proto_total": summary["total_prototypes"],
            "reid_ms": mb.last_reid_ms,
        },
        layer4_events=mb.last_frame_events,
    )
    snap = store.get_snapshot()
    assert snap["layers_latest"]["l4_memory"]["consolidated_people"] == 1
    assert snap["consolidated_unique_people"] == 1

    # --- Phần B: Microbenchmark 24 lost tracks × 10 prototypes (608-D thật) ---
    bench_dim = 608
    rng = np.random.default_rng(79080)
    # 24 cụm trực giao (mỗi track chiếm 25 chiều riêng trong 608-D -> sim chéo == 0.0, quét đủ toàn bộ ma trận cặp!)
    mb_bench = _make_bank()
    for tid in range(1, 25):
        lo, hi = (tid - 1) * 25, tid * 25
        base = np.zeros(bench_dim, dtype=np.float32)
        raw_b = rng.standard_normal(25).astype(np.float32)
        base[lo:hi] = raw_b / float(np.linalg.norm(raw_b))
        tr = _make_lost_track(tid, base, lost_elapsed_sec=8.0, hits=40)
        tr.prototypes = []
        for k in range(10):
            pk = np.zeros(bench_dim, dtype=np.float32)
            raw_k = rng.standard_normal(25).astype(np.float32)
            pk[lo:hi] = raw_k / float(np.linalg.norm(raw_k))
            tr.prototypes.append(
                _Prototype(vector=pk, anchor_frame_idx=k + 1, last_seen_frame=k + 10, count=k + 1, quality_score=0.75)
            )
        mb_bench.lost_tracks[tid] = tr
        mb_bench.consolidator.register_id(tid)
    mb_bench.consolidator.record_coexistence({1, 2, 3, 4})

    # Warmup 5 vòng
    for w in range(5):
        mb_bench.consolidator.consolidate_lost_pool(mb_bench, frame_idx=w, frame_events=[], frame_diag=_HD_DIAG)
        mb_bench.consolidator.prune_and_cap_lost_pool(mb_bench, frame_idx=w, frame_events=[], frame_diag=_HD_DIAG)

    n_runs = 50
    t0 = time.perf_counter()
    for r in range(n_runs):
        evs_b: List[Dict] = []
        mb_bench.consolidator.consolidate_lost_pool(mb_bench, frame_idx=1000 + r, frame_events=evs_b, frame_diag=_HD_DIAG)
        mb_bench.consolidator.prune_and_cap_lost_pool(mb_bench, frame_idx=1000 + r, frame_events=evs_b, frame_diag=_HD_DIAG)
    avg_ms = (time.perf_counter() - t0) * 1000.0 / n_runs
    assert avg_ms < 2.0, f"Hiệu năng Tầng 4c vượt ngưỡng 2.0 ms: avg={avg_ms:.3f} ms trên 24 lost × 10 protos (608-D)"
