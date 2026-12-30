"""
Tầng Model — Kho dữ liệu Telemetry Đa Tầng 7+5 (`BBoxTelemetryStore`) và Chỉ số Hiệu năng (`TrackingMetrics`).
Thuần dữ liệu & toán học (`O(1)` running sums, `compute_rms_accel`) — 0 phụ thuộc HTTP hay Matplotlib.
"""

from __future__ import annotations

from collections import deque
from itertools import islice
import json
import logging
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.config import DEFAULT_MODEL, DEFAULT_OUTPUT_DIR, DEFAULT_TELEMETRY_DIR, PROJECT_ROOT
from src.models.telemetry_metrics import (
    TrackingMetrics,
    build_layer_series,
    build_layers_latest,
    compute_rms_accel,
    compute_selected_series,
    extract_tracks_and_crossover,
    filter_telemetry_events,
)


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
        tracks_snap, ff_this, occ_ff_this, sp_this, has_crossover = extract_tracks_and_crossover(stabilized)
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
                self._layers_latest = build_layers_latest(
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

        evs_slice = filter_telemetry_events(raw_evs, ef, ev_lim)
        locked = st.get("locked_id")
        selected_ids, frames, crossovers, series, jitter_red = compute_selected_series(hist, locked)
        layer_series = build_layer_series(hist)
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


__all__ = [
    "BBoxTelemetryStore",
    "TrackingMetrics",
    "compute_rms_accel",
]
