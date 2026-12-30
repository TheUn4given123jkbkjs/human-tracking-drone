"""
Tầng Model — Kho dữ liệu Telemetry Đa Tầng 7+5 (`BBoxTelemetryStore`) và Chỉ số Hiệu năng (`TrackingMetrics`).
Thuần dữ liệu & toán học (`O(1)` running sums, `compute_rms_accel`) — 0 phụ thuộc HTTP hay Matplotlib.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from itertools import islice
import json
import logging
import math
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from src.config import DEFAULT_MODEL, DEFAULT_OUTPUT_DIR, DEFAULT_TELEMETRY_DIR, PROJECT_ROOT
from src.models.geometry import bbox_side_length, compute_iou, xyxy_to_cxcywh


def compute_rms_accel(
    vals: Sequence[Optional[float]],
    frame_nums: Optional[Sequence[int]] = None,
    max_gap: Optional[int] = 2,
) -> float:
    """Tính RMS gia tốc (sai phân bậc 2) trên chuỗi các điểm hợp lệ liên tiếp."""
    if frame_nums is None or max_gap is None:
        pts_v = [float(v) for v in vals if v is not None]
        if len(pts_v) < 3:
            return 0.0
        acc = [abs((pts_v[i + 1] - pts_v[i]) - (pts_v[i] - pts_v[i - 1])) for i in range(1, len(pts_v) - 1)]
        return math.sqrt(sum(a * a for a in acc) / len(acc)) if acc else 0.0

    pts = [(int(frame_nums[i]), float(vals[i])) for i in range(len(vals)) if vals[i] is not None]
    if len(pts) < 3:
        return 0.0
    acc = [
        abs((pts[i + 1][1] - pts[i][1]) - (pts[i][1] - pts[i - 1][1]))
        for i in range(1, len(pts) - 1)
        if (pts[i][0] - pts[i - 1][0]) <= max_gap and (pts[i + 1][0] - pts[i][0]) <= max_gap
    ]
    return math.sqrt(sum(a * a for a in acc) / len(acc)) if acc else 0.0


@dataclass
class TrackingMetrics:
    """Lưu trữ chỉ số hiệu năng thời gian thực bằng tổng chạy `O(1)` (không rò RAM qua 8h+ chạy live)."""

    total_frames: int = 0
    total_time_ms: float = 0.0
    unique_track_ids: Set[int] = field(default_factory=set)
    total_detections: int = 0
    _sum_inf_ms: float = 0.0
    _sum_post_ms: float = 0.0

    @property
    def average_fps(self) -> float:
        return (self.total_frames / (self.total_time_ms / 1000.0)) if self.total_time_ms > 0 else 0.0

    @property
    def avg_inference_ms(self) -> float:
        return (self._sum_inf_ms / self.total_frames) if self.total_frames > 0 else 0.0

    @property
    def avg_postprocess_ms(self) -> float:
        return (self._sum_post_ms / self.total_frames) if self.total_frames > 0 else 0.0

    @property
    def avg_active_targets(self) -> float:
        return (self.total_detections / self.total_frames) if self.total_frames > 0 else 0.0

    def record_frame(self, inf_ms: float, post_ms: float, active_count: int, ids: List[int]) -> None:
        self.total_frames += 1
        self._sum_inf_ms += float(inf_ms)
        self._sum_post_ms += float(post_ms)
        self.total_detections += int(active_count)
        for tid in ids:
            self.unique_track_ids.add(tid)


class BBoxTelemetryStore:
    """Kho dữ liệu Telemetry Đa Tầng 7+5 thuần Model (nhận renderer PNG tùy chọn qua Dependency Injection)."""

    def __init__(self, maxlen: int = 1200, png_renderer: Optional[Callable[..., Any]] = None):
        self._lock = threading.Lock()
        self._export_lock = threading.Lock()
        self._png_renderer = png_renderer
        self._history: deque = deque(maxlen=maxlen)
        self._max_session_events: int = 10000
        self._session_events: deque = deque(maxlen=self._max_session_events)
        self._event_counts: Dict[str, int] = {}
        self._prototype_bank: Dict[str, Any] = {}
        self._layers_latest: Dict[str, Any] = {}
        self._edge_resources: Dict[str, Any] = {}
        self._total_frames: int = 0
        self._any_raw: int = 0
        self._any_stab: int = 0
        self._ff_events: int = 0
        self._occ_ff_events: int = 0
        self._spike_events: int = 0
        self._track_hits: Dict[int, int] = {}
        self._session_tag: str = ""
        self._t0: float = time.perf_counter()
        self._last_export: Optional[Dict[str, str]] = None
        self._snap_cache: Optional[Tuple[Any, Dict[str, Any]]] = None
        self._meta: Dict[str, Any] = {
            "state": "idle", "model": DEFAULT_MODEL, "source_type": "", "fps": 0.0,
            "people": 0, "locked_id": None, "frame_w": 0, "frame_h": 0, "record_path": None,
        }

    def attach_png_renderer(self, renderer: Optional[Callable[..., Any]]) -> None:
        self._png_renderer = renderer

    def _reset_counters_locked(self) -> None:
        for col in (
            self._history, self._session_events, self._event_counts,
            self._prototype_bank, self._layers_latest, self._edge_resources, self._track_hits,
        ):
            col.clear()
        self._total_frames = self._any_raw = self._any_stab = 0
        self._ff_events = self._occ_ff_events = self._spike_events = 0
        self._snap_cache = None
        self._t0 = time.perf_counter()

    def start_session(
        self, session_tag: str, model: str = DEFAULT_MODEL, source_type: str = "", record_path: Optional[str] = None
    ) -> None:
        with self._lock:
            self._reset_counters_locked()
            self._session_tag = session_tag
            self._meta.update({
                "state": "starting", "model": model, "source_type": source_type,
                "record_path": record_path, "fps": 0.0, "people": 0,
            })

    @staticmethod
    def _extract_tracks_and_crossover(
        stabilized: List[Dict[str, Any]],
    ) -> Tuple[Dict[int, Dict[str, Any]], int, int, int, bool]:
        tracks_snap: Dict[int, Dict[str, Any]] = {}
        ff_this = occ_ff_this = sp_this = 0
        stab_boxes = []
        for sd in stabilized:
            tid = int(sd["track_id"])
            scx, scy, _, _ = xyxy_to_cxcywh(sd["bbox"])
            sL = bbox_side_length(sd["bbox"])
            rb = sd.get("raw_bbox")
            rcx, rcy, rL = (*xyxy_to_cxcywh(rb)[:2], bbox_side_length(rb)) if rb is not None else (None, None, None)
            is_ff = bool(sd.get("is_forward_fill", False))
            is_occ = bool(sd.get("is_occluded_hold", False)) and is_ff
            is_sp = bool(sd.get("flagged_spike", False))
            ff_this += int(is_ff)
            occ_ff_this += int(is_occ)
            sp_this += int(is_sp)
            tracks_snap[tid] = {
                "rx": round(rcx, 1) if rcx is not None else None,
                "ry": round(rcy, 1) if rcy is not None else None,
                "rL": round(rL, 1) if rL is not None else None,
                "sx": round(scx, 1), "sy": round(scy, 1), "sL": round(sL, 1),
                "ff": is_ff, "occ_ff": is_occ, "sp": is_sp,
            }
            stab_boxes.append(sd["bbox"])

        cap_n = min(len(stab_boxes), 6)
        has_crossover = any(
            compute_iou(stab_boxes[i], stab_boxes[j]) > 0.0 for i in range(cap_n) for j in range(i + 1, cap_n)
        )
        return tracks_snap, ff_this, occ_ff_this, sp_this, has_crossover

    @staticmethod
    def _build_layers_latest(
        frame_idx: int,
        t_rel: float,
        n_raw: int,
        ff_this: int,
        occ_ff_this: int,
        sp_this: int,
        status_meta: Dict[str, Any],
        lm: Dict[str, Any],
    ) -> Dict[str, Any]:
        return {
            "frame": frame_idx,
            "t": t_rel,
            "l1_source": {
                "fps": status_meta.get("fps", 0.0),
                "ai_fps": round(float(lm.get("ai_fps", status_meta.get("ai_fps", 0.0))), 1),
                "source_fps": round(float(lm.get("source_fps", status_meta.get("source_fps", 0.0))), 1),
                "ai_work_ms": round(float(lm.get("ai_work_ms", 0.0)), 2),
                "dt_ms": round(float(lm.get("step_dt_ms", 0.0)), 1),
                "res": f"{status_meta.get('frame_w', 0)}x{status_meta.get('frame_h', 0)}",
            },
            "l2_pan": {
                "dx": round(float(lm.get("cam_dx", 0.0)), 1),
                "dy": round(float(lm.get("cam_dy", 0.0)), 1),
                "mag": round(float(lm.get("pan_mag", 0.0)), 1),
                "resp": round(float(lm.get("pan_resp", 0.0)), 2),
                "ms": round(float(lm.get("gme_ms", 0.0)), 2),
            },
            "l3_yolo": {
                "n_raw": n_raw,
                "inf_ms": round(float(lm.get("inf_ms", 0.0)), 2),
                "post_ms": round(float(lm.get("post_ms", 0.0)), 2),
            },
            "l4_memory": {
                "active": int(lm.get("mem_active", 0)),
                "dormant": int(lm.get("mem_dormant", 0)),
                "lost": int(lm.get("mem_lost", 0)),
                "consolidated_people": int(lm.get("consolidated_people", 0)),
                "proto_total": int(lm.get("proto_total", 0)),
                "ema_locked": int(lm.get("ema_locked_this", 0)),
                "reid_total": int(lm.get("reid_total", 0)),
                "ms": round(float(lm.get("track_ms", 0.0)), 2),
                "reid_ms": round(float(lm.get("reid_ms", 0.0)), 2),
            },
            "l5_stabilizer": {
                "hold": ff_this - occ_ff_this,
                "occ_hold": occ_ff_this,
                "spikes": sp_this,
                "ms": round(float(lm.get("stab_ms", 0.0)), 2),
            },
            "l6_c2": {
                "fsm": str(lm.get("fsm_state", "SEARCH_ALL_IDS")),
                "locked_id": status_meta.get("locked_id"),
                "offset": lm.get("center_offset"),
            },
            "l7_output": {
                "encode_ms": round(float(lm.get("encode_ms", 0.0)), 2),
                "h264_q": int(lm.get("h264_q", 0)),
                "recording": bool(lm.get("recording", False)),
            },
        }

    def record_frame(
        self,
        frame_idx: int,
        raw_detections: List[Dict[str, Any]],
        stabilized: List[Dict[str, Any]],
        status_meta: Dict[str, Any],
        layer_metrics: Optional[Dict[str, Any]] = None,
        layer4_events: Optional[List[Dict[str, Any]]] = None,
        prototype_bank: Optional[Dict[str, Any]] = None,
        edge_resources: Optional[Dict[str, Any]] = None,
    ) -> None:
        tracks_snap, ff_this, occ_ff_this, sp_this, has_crossover = self._extract_tracks_and_crossover(stabilized)
        lm = dict(layer_metrics) if layer_metrics else {}
        t_rel = round(time.perf_counter() - self._t0, 2)

        with self._lock:
            self._total_frames += 1
            self._any_raw += int(bool(raw_detections))
            self._any_stab += int(bool(stabilized))
            self._ff_events += ff_this
            self._occ_ff_events += occ_ff_this
            self._spike_events += sp_this
            for tid in tracks_snap:
                if tid > 0:
                    self._track_hits[tid] = self._track_hits.get(tid, 0) + 1
            self._meta.update({
                "state": status_meta.get("state", "live"),
                "model": status_meta.get("model", self._meta["model"]),
                "source_type": status_meta.get("source_type", self._meta["source_type"]),
                "fps": status_meta.get("fps", 0.0),
                "ai_fps": status_meta.get("ai_fps", 0.0),
                "source_fps": status_meta.get("source_fps", 0.0),
                "people": len(stabilized),
                "locked_id": status_meta.get("locked_id"),
                "frame_w": status_meta.get("frame_w", 0),
                "frame_h": status_meta.get("frame_h", 0),
                "record_path": status_meta.get("record_path", self._meta["record_path"]),
            })
            if lm:
                self._layers_latest = self._build_layers_latest(
                    frame_idx, t_rel, len(raw_detections), ff_this, occ_ff_this, sp_this, status_meta, lm
                )
            if layer4_events:
                for ev in layer4_events:
                    ev_copy = dict(ev)
                    ev_copy.setdefault("f", frame_idx)
                    ev_copy.setdefault("t", t_rel)
                    etype = str(ev_copy.get("type", "INFO"))
                    self._event_counts[etype] = self._event_counts.get(etype, 0) + 1
                    self._session_events.append(ev_copy)
            if prototype_bank is not None:
                self._prototype_bank = prototype_bank
            if edge_resources is not None:
                self._edge_resources = dict(edge_resources)

            self._history.append({
                "f": frame_idx, "t": t_rel, "any_raw": bool(raw_detections), "any_stab": bool(stabilized),
                "locked_id": status_meta.get("locked_id"), "crossover": has_crossover, "tracks": tracks_snap,
                "m": {
                    "inf": round(float(lm.get("inf_ms", 0.0)), 2), "gme": round(float(lm.get("gme_ms", 0.0)), 2),
                    "trk": round(float(lm.get("track_ms", 0.0)), 2), "reid": round(float(lm.get("reid_ms", 0.0)), 2),
                    "ai": round(float(lm.get("ai_work_ms", 0.0)), 2), "stb": round(float(lm.get("stab_ms", 0.0)), 2),
                    "enc": round(float(lm.get("encode_ms", 0.0)), 2), "pan": round(float(lm.get("pan_mag", 0.0)), 1),
                    "act": int(lm.get("mem_active", len(raw_detections))), "lst": int(lm.get("mem_lost", 0)),
                },
            })
            self._snap_cache = None

    def on_session_end(self, auto_export: bool = False) -> None:
        with self._lock:
            self._meta["state"] = "idle"
            self._snap_cache = None
            should_export = auto_export and self._total_frames >= 5
        if should_export:
            try:
                self.export(save_png=True)
            except Exception:
                logging.exception("Debug dashboard auto-export telemetry failed")

    def clear(self) -> Dict[str, Any]:
        with self._lock:
            self._reset_counters_locked()
        return {"ok": True}

    @staticmethod
    def _filter_events(raw_evs: List[Dict[str, Any]], ef: str, ev_lim: int) -> List[Dict[str, Any]]:
        if ef == "ALL":
            return raw_evs
        if ef == "REID":
            match_fn = lambda e: e.get("type") in ("REID_OK", "REMAP_CHANGE", "NEW_ID", "TENTATIVE_WAIT", "REID_AMBIGUOUS")
        elif ef == "REMAP":
            match_fn = lambda e: e.get("type") in ("REMAP_CHANGE", "ID_PINGPONG", "REID_REJECT", "REID_AMBIGUOUS")
        elif ef == "PROTO":
            match_fn = lambda e: str(e.get("type", "")).startswith("PROTO_") or e.get("type") == "BORDER_CLIP_SKIP"
        else:
            match_fn = lambda e: e.get("type") == ef
        if ev_lim <= 0:
            return [e for e in raw_evs if match_fn(e)]
        out: List[Dict[str, Any]] = []
        for ev in reversed(raw_evs):
            if match_fn(ev):
                out.append(ev)
                if len(out) >= ev_lim:
                    break
        out.reverse()
        return out

    @staticmethod
    def _compute_selected_series(
        hist: List[Dict[str, Any]], locked: Optional[int]
    ) -> Tuple[List[int], List[int], List[bool], Dict[str, Dict[str, Any]], float]:
        win_hits: Dict[int, int] = {}
        for item in hist:
            for tid in item["tracks"]:
                win_hits[tid] = win_hits.get(tid, 0) + 1
        ordered = [tid for tid, _ in sorted(win_hits.items(), key=lambda kv: (-kv[1], kv[0]))]
        if locked is not None and locked in win_hits:
            ordered = [locked] + [t for t in ordered if t != locked]
        selected_ids = ordered[:2]

        frames = [item["f"] for item in hist]
        crossovers = [item["crossover"] for item in hist]
        raw_j_list, stb_j_list = [], []
        series: Dict[str, Dict[str, Any]] = {}
        for tid in selected_ids:
            rx, ry, rL, sx, sy, sL, ff, occ_ff, sp = [], [], [], [], [], [], [], [], []
            for item in hist:
                td = item["tracks"].get(tid)
                rx.append(td["rx"] if td else None); ry.append(td["ry"] if td else None); rL.append(td["rL"] if td else None)
                sx.append(td["sx"] if td else None); sy.append(td["sy"] if td else None); sL.append(td["sL"] if td else None)
                ff.append(td["ff"] if td else False); occ_ff.append(td.get("occ_ff", False) if td else False); sp.append(td["sp"] if td else False)
            rj = math.hypot(compute_rms_accel(rx, frames), compute_rms_accel(ry, frames))
            sj = math.hypot(
                compute_rms_accel([sx[i] if rx[i] is not None else None for i in range(len(rx))], frames),
                compute_rms_accel([sy[i] if ry[i] is not None else None for i in range(len(ry))], frames),
            )
            if rj > 1e-6:
                raw_j_list.append(rj)
                stb_j_list.append(sj)
            series[str(tid)] = {
                "rx": rx, "ry": ry, "rL": rL, "sx": sx, "sy": sy, "sL": sL, "ff": ff, "occ_ff": occ_ff, "sp": sp,
                "ff_count": sum(1 for v in ff if v), "occ_ff_count": sum(1 for v in occ_ff if v), "sp_count": sum(1 for v in sp if v),
            }
        jitter_red = 0.0
        if raw_j_list:
            avg_r = sum(raw_j_list) / len(raw_j_list)
            avg_s = sum(stb_j_list) / len(stb_j_list)
            jitter_red = round(100.0 * (avg_r - avg_s) / max(avg_r, 1e-6), 1)
        return selected_ids, frames, crossovers, series, jitter_red

    def get_snapshot(self, limit: int = 600, event_limit: int = 200, event_filter: str = "ALL") -> Dict[str, Any]:
        hist_lim = max(20, min(1200, int(limit)))
        ev_lim = int(event_limit) if event_limit else 0
        ef = (event_filter or "ALL").upper()
        with self._lock:
            cache_key = (self._total_frames, self._meta.get("state"), hist_lim, ev_lim, ef)
            if self._snap_cache is not None and self._snap_cache[0] == cache_key:
                return self._snap_cache[1]
            n_hist = len(self._history)
            hist = list(islice(self._history, max(0, n_hist - hist_lim), n_hist))
            total_f, any_raw, any_stab = self._total_frames, self._any_raw, self._any_stab
            ff_total, occ_ff_total, sp_total = self._ff_events, self._occ_ff_events, self._spike_events
            total_tracked_ids = len(self._track_hits)
            st = dict(self._meta)
            last_exp = dict(self._last_export) if self._last_export else None
            layers_latest, ev_counts, proto_bank = dict(self._layers_latest), dict(self._event_counts), dict(self._prototype_bank)
            edge_res = dict(self._edge_resources)
            ev_total = len(self._session_events)
            raw_evs = (
                list(islice(self._session_events, max(0, ev_total - ev_lim), ev_total))
                if (ef == "ALL" and ev_lim > 0)
                else list(self._session_events)
            )

        evs_slice = self._filter_events(raw_evs, ef, ev_lim)
        locked = st.get("locked_id")
        selected_ids, frames, crossovers, series, jitter_red = self._compute_selected_series(hist, locked)
        layer_series = {
            k: [item["m"].get(mk, 0.0) for item in hist]
            for k, mk in (
                ("inf_ms", "inf"), ("gme_ms", "gme"), ("track_ms", "trk"), ("reid_ms", "reid"), ("ai_work_ms", "ai"),
                ("stab_ms", "stb"), ("encode_ms", "enc"), ("pan_mag", "pan"), ("active_cnt", "act"), ("lost_cnt", "lst"),
            )
        }
        snap_out = {
            "state": st.get("state", "idle"), "model": st.get("model", DEFAULT_MODEL), "source_type": st.get("source_type", ""),
            "fps": st.get("fps", 0.0), "ai_fps": st.get("ai_fps", 0.0), "source_fps": st.get("source_fps", 0.0),
            "people": st.get("people", 0), "locked_id": locked, "frame_w": st.get("frame_w", 0), "frame_h": st.get("frame_h", 0),
            "total_frames": total_f,
            "raw_coverage_pct": round(100.0 * any_raw / total_f, 1) if total_f > 0 else 0.0,
            "stab_coverage_pct": round(100.0 * any_stab / total_f, 1) if total_f > 0 else 0.0,
            "ff_events": ff_total, "occ_ff_events": occ_ff_total, "spike_events": sp_total,
            "jitter_reduction_pct": jitter_red, "selected_ids": selected_ids, "frames": frames,
            "crossovers": crossovers, "series": series, "layers_latest": layers_latest, "layer_series": layer_series,
            "session_events": evs_slice, "session_event_total": ev_total, "event_counts": ev_counts,
            "prototype_bank": proto_bank, "edge_resources": edge_res, "record_path": st.get("record_path"),
            "videos_dir": str(PROJECT_ROOT / DEFAULT_OUTPUT_DIR), "telemetry_dir": str(PROJECT_ROOT / DEFAULT_TELEMETRY_DIR),
            "last_export": last_exp, "total_tracked_ids": total_tracked_ids,
            "consolidated_unique_people": int(layers_latest.get("l4_memory", {}).get("consolidated_people") or total_tracked_ids),
        }
        with self._lock:
            if self._total_frames == total_f:
                self._snap_cache = (cache_key, snap_out)
        return snap_out

    def export(self, save_png: bool = True) -> Dict[str, Any]:
        """Xuất JSON (và tùy chọn PNG qua `self._png_renderer` được tiêm từ tầng View)."""
        with self._export_lock:
            snap = self.get_snapshot(limit=1200, event_limit=0, event_filter="ALL")
            tel_dir = PROJECT_ROOT / DEFAULT_TELEMETRY_DIR
            tel_dir.mkdir(parents=True, exist_ok=True)
            with self._lock:
                tag = self._session_tag or f"session_{time.strftime('%Y%m%d_%H%M%S')}"
            json_path = tel_dir / f"telemetry_{tag}.json"
            tmp_json = tel_dir / f".telemetry_{tag}.json.tmp"
            tmp_json.write_text(json.dumps(snap, indent=2, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp_json, json_path)

            png_path_str = None
            if save_png and self._png_renderer is not None and snap["frames"] and snap["selected_ids"]:
                try:
                    plot_series = {
                        tid: {
                            "raw_x": snap["series"][str(tid)]["rx"], "raw_y": snap["series"][str(tid)]["ry"],
                            "raw_L": snap["series"][str(tid)]["rL"], "stb_x": snap["series"][str(tid)]["sx"],
                            "stb_y": snap["series"][str(tid)]["sy"], "stb_L": snap["series"][str(tid)]["sL"],
                            "ff": [i for i, v in enumerate(snap["series"][str(tid)]["ff"]) if v],
                            "spikes": [i for i, v in enumerate(snap["series"][str(tid)]["sp"]) if v],
                        }
                        for tid in snap["selected_ids"]
                    }
                    cf_set = {i for i, v in enumerate(snap["crossovers"]) if v}
                    png_path = tel_dir / f"bbox_flagging_{tag}.png"
                    self._png_renderer(
                        n_frames=len(snap["frames"]),
                        selected_ids=snap["selected_ids"],
                        plot_series=plot_series,
                        crossover_frames=cf_set,
                        title=f"BBOX Flagging Check ({snap['model']}, {snap['source_type']}, N={len(snap['frames'])}) — Debug Monitor",
                        output_png=png_path,
                    )
                    png_path_str = str(png_path)
                except Exception:
                    logging.exception("Export debug telemetry PNG failed")

            info = {"ok": True, "json_path": str(json_path), "png_path": png_path_str}
            with self._lock:
                self._last_export = {"json_path": str(json_path), "png_path": png_path_str or ""}
            return info
