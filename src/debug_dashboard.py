"""
Debug Dashboard độc lập — Biểu đồ BBOX Flagging & Telemetry Thời Gian Thực.

Tách biệt hoàn toàn khỏi `src/web_dashboard.py`:
- `BBoxTelemetryStore`: Nhận dữ liệu thô vs đã ổn định 1€ Filter từng frame qua callback nhẹ,
  tính toán Coverage (%), Forward-Fill, Spike bất thường, Jitter RMS và giao thoa IoU,
  tự động / chủ động xuất tệp JSON + ảnh PNG 3 tầng vào `outputs/telemetry/`.
- `create_debug_server`: Server HTTP độc lập tại `http://127.0.0.1:8767` phục vụ cửa sổ
  biểu đồ thời gian thực (`web/telemetry.html` + `web/telemetry.js`).
"""

import argparse
from collections import deque
from itertools import islice
import json
import logging
import math
import os
import subprocess
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.error import URLError
from urllib.parse import parse_qs, urlsplit
from urllib.request import ProxyHandler, build_opener

from src.bbox_stabilizer import bbox_side_length, compute_iou, xyxy_to_cxcywh
from src.config import DEFAULT_MODEL, DEFAULT_OUTPUT_DIR, DEFAULT_TELEMETRY_DIR

ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT / "web"
_DIRECT_OPENER = build_opener(ProxyHandler({}))


class BBoxTelemetryStore:
    """Kho dữ liệu Telemetry BBox thời gian thực (tách khỏi lõi GCS web_dashboard)."""

    def __init__(self, maxlen: int = 1200):
        self._lock = threading.Lock()
        self._export_lock = threading.Lock()
        self._history: deque = deque(maxlen=maxlen)
        self._max_session_events: int = 10000
        self._session_events: deque = deque(maxlen=self._max_session_events)
        self._event_counts: Dict[str, int] = {}
        self._prototype_bank: Dict[str, Any] = {}
        self._layers_latest: Dict[str, Any] = {}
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
        self._meta: Dict[str, Any] = {
            "state": "idle",
            "model": DEFAULT_MODEL,
            "source_type": "",
            "fps": 0.0,
            "people": 0,
            "locked_id": None,
            "frame_w": 0,
            "frame_h": 0,
            "record_path": None,
        }

    def start_session(self, session_tag: str, model: str = DEFAULT_MODEL, source_type: str = "", record_path: Optional[str] = None):
        with self._lock:
            self._history.clear()
            self._session_events.clear()
            self._event_counts.clear()
            self._prototype_bank.clear()
            self._layers_latest.clear()
            self._total_frames = 0
            self._any_raw = 0
            self._any_stab = 0
            self._ff_events = 0
            self._occ_ff_events = 0
            self._spike_events = 0
            self._track_hits.clear()
            self._session_tag = session_tag
            self._t0 = time.perf_counter()
            self._meta.update({
                "state": "starting",
                "model": model,
                "source_type": source_type,
                "record_path": record_path,
                "fps": 0.0,
                "people": 0,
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
    ):
        tracks_snap: Dict[int, Dict[str, Any]] = {}
        ff_this = 0
        occ_ff_this = 0
        sp_this = 0
        stab_boxes = []

        for sd in stabilized:
            tid = int(sd["track_id"])
            scx, scy, _, _ = xyxy_to_cxcywh(sd["bbox"])
            sL = bbox_side_length(sd["bbox"])
            rb = sd.get("raw_bbox")
            if rb is not None:
                rcx, rcy, _, _ = xyxy_to_cxcywh(rb)
                rL = bbox_side_length(rb)
            else:
                rcx = rcy = rL = None
            is_ff = bool(sd.get("is_forward_fill", False))
            is_occ_ff = bool(sd.get("is_occluded_hold", False)) and is_ff
            is_sp = bool(sd.get("flagged_spike", False))
            if is_ff:
                ff_this += 1
            if is_occ_ff:
                occ_ff_this += 1
            if is_sp:
                sp_this += 1
            tracks_snap[tid] = {
                "rx": round(rcx, 1) if rcx is not None else None,
                "ry": round(rcy, 1) if rcy is not None else None,
                "rL": round(rL, 1) if rL is not None else None,
                "sx": round(scx, 1),
                "sy": round(scy, 1),
                "sL": round(sL, 1),
                "ff": is_ff,
                "occ_ff": is_occ_ff,
                "sp": is_sp,
            }
            stab_boxes.append(sd["bbox"])

        has_crossover = False
        for i_b in range(min(len(stab_boxes), 6)):
            for j_b in range(i_b + 1, min(len(stab_boxes), 6)):
                if compute_iou(stab_boxes[i_b], stab_boxes[j_b]) > 0.0:
                    has_crossover = True
                    break
            if has_crossover:
                break

        lm = dict(layer_metrics) if layer_metrics else {}
        t_rel = round(time.perf_counter() - self._t0, 2)

        with self._lock:
            self._total_frames += 1
            if raw_detections:
                self._any_raw += 1
            if stabilized:
                self._any_stab += 1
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
                self._layers_latest = {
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
                        "n_raw": len(raw_detections),
                        "inf_ms": round(float(lm.get("inf_ms", 0.0)), 2),
                        "post_ms": round(float(lm.get("post_ms", 0.0)), 2),
                    },
                    "l4_memory": {
                        "active": int(lm.get("mem_active", 0)),
                        "dormant": int(lm.get("mem_dormant", 0)),
                        "lost": int(lm.get("mem_lost", 0)),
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

            self._history.append({
                "f": frame_idx,
                "t": t_rel,
                "any_raw": bool(raw_detections),
                "any_stab": bool(stabilized),
                "locked_id": status_meta.get("locked_id"),
                "crossover": has_crossover,
                "tracks": tracks_snap,
                "m": {
                    "inf": round(float(lm.get("inf_ms", 0.0)), 2),
                    "gme": round(float(lm.get("gme_ms", 0.0)), 2),
                    "trk": round(float(lm.get("track_ms", 0.0)), 2),
                    "reid": round(float(lm.get("reid_ms", 0.0)), 2),
                    "ai": round(float(lm.get("ai_work_ms", 0.0)), 2),
                    "stb": round(float(lm.get("stab_ms", 0.0)), 2),
                    "enc": round(float(lm.get("encode_ms", 0.0)), 2),
                    "pan": round(float(lm.get("pan_mag", 0.0)), 1),
                    "act": int(lm.get("mem_active", len(raw_detections))),
                    "lst": int(lm.get("mem_lost", 0)),
                },
            })
            self._snap_cache = None

    def on_session_end(self, auto_export: bool = False):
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
            self._history.clear()
            self._session_events.clear()
            self._event_counts.clear()
            self._prototype_bank.clear()
            self._layers_latest.clear()
            self._total_frames = 0
            self._any_raw = 0
            self._any_stab = 0
            self._ff_events = 0
            self._occ_ff_events = 0
            self._spike_events = 0
            self._track_hits.clear()
            self._snap_cache = None
            self._t0 = time.perf_counter()
        return {"ok": True}

    def get_snapshot(self, limit: int = 600, event_limit: int = 200, event_filter: str = "ALL") -> Dict[str, Any]:
        hist_lim = max(20, min(1200, int(limit)))
        ev_lim = int(event_limit) if event_limit else 0
        ef = (event_filter or "ALL").upper()
        with self._lock:
            cache = getattr(self, "_snap_cache", None)
            cache_key = (self._total_frames, self._meta.get("state"), hist_lim, ev_lim, ef)
            if cache is not None and cache[0] == cache_key:
                return cache[1]
            n_hist = len(self._history)
            start_idx = max(0, n_hist - hist_lim)
            hist = list(islice(self._history, start_idx, n_hist))
            total_f = self._total_frames
            any_raw = self._any_raw
            any_stab = self._any_stab
            ff_total = self._ff_events
            occ_ff_total = self._occ_ff_events
            sp_total = self._spike_events
            total_tracked_ids = len(self._track_hits)
            st = dict(self._meta)
            last_exp = dict(self._last_export) if self._last_export else None
            layers_latest = dict(self._layers_latest)
            ev_counts = dict(self._event_counts)
            proto_bank = dict(self._prototype_bank)
            ev_total = len(self._session_events)
            # Chỉ sao chép tham chiếu ngắn gọn dưới lock, đẩy toàn bộ lọc event ra ngoài lock (WP43)
            if ef == "ALL" and ev_lim > 0:
                start_ev = max(0, ev_total - ev_lim)
                raw_evs = list(islice(self._session_events, start_ev, ev_total))
            else:
                raw_evs = list(self._session_events)

        if ef == "ALL":
            evs_slice = raw_evs
        else:
            if ef == "REID":
                match_fn = lambda e: e.get("type") in ("REID_OK", "REMAP_CHANGE", "NEW_ID", "TENTATIVE_WAIT", "REID_AMBIGUOUS")
            elif ef == "REMAP":
                match_fn = lambda e: e.get("type") in ("REMAP_CHANGE", "ID_PINGPONG", "REID_REJECT", "REID_AMBIGUOUS")
            elif ef == "PROTO":
                match_fn = lambda e: str(e.get("type", "")).startswith("PROTO_") or e.get("type") == "BORDER_CLIP_SKIP"
            else:
                match_fn = lambda e: e.get("type") == ef
            if ev_lim > 0:
                evs_slice = []
                for ev in reversed(raw_evs):
                    if match_fn(ev):
                        evs_slice.append(ev)
                        if len(evs_slice) >= ev_lim:
                            break
                evs_slice.reverse()
            else:
                evs_slice = [e for e in raw_evs if match_fn(e)]

        win_hits: Dict[int, int] = {}
        for item in hist:
            for tid in item["tracks"]:
                win_hits[tid] = win_hits.get(tid, 0) + 1
        ordered = [tid for tid, _ in sorted(win_hits.items(), key=lambda kv: (-kv[1], kv[0]))]
        locked = st.get("locked_id")
        if locked is not None and locked in win_hits:
            ordered = [locked] + [t for t in ordered if t != locked]
        selected_ids = ordered[:2]

        def _rms_acc(vals, f_nums, max_gap: int = 2):
            pts = [(f_nums[i], vals[i]) for i in range(len(vals)) if vals[i] is not None]
            if len(pts) < 3:
                return 0.0
            acc = [
                abs((pts[i + 1][1] - pts[i][1]) - (pts[i][1] - pts[i - 1][1]))
                for i in range(1, len(pts) - 1)
                if (pts[i][0] - pts[i - 1][0]) <= max_gap and (pts[i + 1][0] - pts[i][0]) <= max_gap
            ]
            if not acc:
                return 0.0
            return math.sqrt(sum(a * a for a in acc) / len(acc))

        raw_j_list, stb_j_list = [], []
        series: Dict[str, Dict[str, Any]] = {}
        frames = [item["f"] for item in hist]
        crossovers = [item["crossover"] for item in hist]
        layer_series = {
            "inf_ms": [item["m"]["inf"] for item in hist],
            "gme_ms": [item["m"]["gme"] for item in hist],
            "track_ms": [item["m"]["trk"] for item in hist],
            "reid_ms": [item["m"].get("reid", 0.0) for item in hist],
            "ai_work_ms": [item["m"].get("ai", 0.0) for item in hist],
            "stab_ms": [item["m"]["stb"] for item in hist],
            "encode_ms": [item["m"]["enc"] for item in hist],
            "pan_mag": [item["m"]["pan"] for item in hist],
            "active_cnt": [item["m"]["act"] for item in hist],
            "lost_cnt": [item["m"]["lst"] for item in hist],
        }

        for tid in selected_ids:
            rx, ry, rL, sx, sy, sL, ff, occ_ff, sp = [], [], [], [], [], [], [], [], []
            for item in hist:
                td = item["tracks"].get(tid)
                if td:
                    rx.append(td["rx"]); ry.append(td["ry"]); rL.append(td["rL"])
                    sx.append(td["sx"]); sy.append(td["sy"]); sL.append(td["sL"])
                    ff.append(td["ff"]); occ_ff.append(td.get("occ_ff", False)); sp.append(td["sp"])
                else:
                    rx.append(None); ry.append(None); rL.append(None)
                    sx.append(None); sy.append(None); sL.append(None)
                    ff.append(False); occ_ff.append(False); sp.append(False)
            rj = math.hypot(_rms_acc(rx, frames), _rms_acc(ry, frames))
            sj = math.hypot(
                _rms_acc([sx[i] if rx[i] is not None else None for i in range(len(rx))], frames),
                _rms_acc([sy[i] if ry[i] is not None else None for i in range(len(ry))], frames),
            )
            if rj > 1e-6:
                raw_j_list.append(rj)
                stb_j_list.append(sj)
            series[str(tid)] = {
                "rx": rx, "ry": ry, "rL": rL,
                "sx": sx, "sy": sy, "sL": sL,
                "ff": ff, "occ_ff": occ_ff, "sp": sp,
                "ff_count": sum(1 for v in ff if v),
                "occ_ff_count": sum(1 for v in occ_ff if v),
                "sp_count": sum(1 for v in sp if v),
            }

        jitter_red = 0.0
        if raw_j_list:
            avg_r = sum(raw_j_list) / len(raw_j_list)
            avg_s = sum(stb_j_list) / len(stb_j_list)
            jitter_red = round(100.0 * (avg_r - avg_s) / max(avg_r, 1e-6), 1)

        snap_out = {
            "state": st.get("state", "idle"),
            "model": st.get("model", DEFAULT_MODEL),
            "source_type": st.get("source_type", ""),
            "fps": st.get("fps", 0.0),
            "ai_fps": st.get("ai_fps", 0.0),
            "source_fps": st.get("source_fps", 0.0),
            "people": st.get("people", 0),
            "locked_id": locked,
            "frame_w": st.get("frame_w", 0),
            "frame_h": st.get("frame_h", 0),
            "total_frames": total_f,
            "raw_coverage_pct": round(100.0 * any_raw / total_f, 1) if total_f > 0 else 0.0,
            "stab_coverage_pct": round(100.0 * any_stab / total_f, 1) if total_f > 0 else 0.0,
            "ff_events": ff_total,
            "occ_ff_events": occ_ff_total,
            "spike_events": sp_total,
            "jitter_reduction_pct": jitter_red,
            "selected_ids": selected_ids,
            "frames": frames,
            "crossovers": crossovers,
            "series": series,
            "layers_latest": layers_latest,
            "layer_series": layer_series,
            "session_events": evs_slice,
            "session_event_total": ev_total,
            "event_counts": ev_counts,
            "prototype_bank": proto_bank,
            "record_path": st.get("record_path"),
            "videos_dir": str(ROOT / DEFAULT_OUTPUT_DIR),
            "telemetry_dir": str(ROOT / DEFAULT_TELEMETRY_DIR),
            "last_export": last_exp,
            "total_tracked_ids": total_tracked_ids,
        }
        with self._lock:
            if self._total_frames == total_f:
                self._snap_cache = (cache_key, snap_out)
        return snap_out

    def export(self, save_png: bool = True) -> Dict[str, Any]:
        """Xuất JSON (kèm trọn bộ sự kiện Tầng 4 toàn phiên + Prototype Bank) & ảnh PNG 3 tầng vào `outputs/telemetry/`."""
        with self._export_lock:
            snap = self.get_snapshot(limit=1200, event_limit=0, event_filter="ALL")
            tel_dir = ROOT / DEFAULT_TELEMETRY_DIR
            tel_dir.mkdir(parents=True, exist_ok=True)
            with self._lock:
                tag = self._session_tag or f"session_{time.strftime('%Y%m%d_%H%M%S')}"
            json_path = tel_dir / f"telemetry_{tag}.json"
            tmp_json = tel_dir / f".telemetry_{tag}.json.tmp"
            tmp_json.write_text(json.dumps(snap, indent=2, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp_json, json_path)

            png_path_str = None
            if save_png and snap["frames"] and snap["selected_ids"]:
                try:
                    from scripts.analyze_bbox_stability import _plot_bbox_flagging_chart

                    plot_series = {}
                    for tid in snap["selected_ids"]:
                        s = snap["series"][str(tid)]
                        plot_series[tid] = {
                            "raw_x": s["rx"], "raw_y": s["ry"], "raw_L": s["rL"],
                            "stb_x": s["sx"], "stb_y": s["sy"], "stb_L": s["sL"],
                            "ff": [i for i, v in enumerate(s["ff"]) if v],
                            "spikes": [i for i, v in enumerate(s["sp"]) if v],
                        }
                    cf_set = {i for i, v in enumerate(snap["crossovers"]) if v}
                    png_path = tel_dir / f"bbox_flagging_{tag}.png"
                    _plot_bbox_flagging_chart(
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


class DebugRequestHandler(BaseHTTPRequestHandler):
    """HTTP Handler độc lập cho Debug Dashboard (biểu đồ thời gian thực)."""

    timeout = 5.0

    def _send_headers(self):
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'",
        )

    def reply(self, code: int, content: bytes = b"", mime: str = "application/json"):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self._send_headers()
        self.end_headers()
        if content:
            self.wfile.write(content)

    def reply_json(self, code: int, payload: Dict[str, Any]):
        self.reply(code, json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def _read_json_body(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0 or length > 65536:
            return {}
        try:
            data = json.loads(self.rfile.read(length).decode("utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def do_GET(self):
        if self.headers.get("Host") != self.server.host:
            self.reply(403)
            return

        path = self.path.split("?", 1)[0]
        store: BBoxTelemetryStore = self.server.store

        if path == "/api/identity":
            self.reply_json(200, {"app": "debug-dashboard", "version": "1.2"})
        elif path == "/api/pulse":
            self.server.last_client = time.monotonic()
            self.reply(204)
        elif path == "/api/telemetry":
            qs = parse_qs(urlsplit(self.path).query)
            try:
                lim = int(qs.get("limit", ["300"])[0]) if "limit" in qs else 300
                ev_lim = int(qs.get("event_limit", ["200"])[0]) if "event_limit" in qs else 200
            except (ValueError, TypeError):
                self.reply_json(400, {"error": "invalid_query_params"})
                return
            ev_flt = qs.get("event_filter", ["ALL"])[0] if "event_filter" in qs else "ALL"
            self.reply_json(200, store.get_snapshot(limit=lim, event_limit=ev_lim, event_filter=ev_flt))
        else:
            files = {
                "/": ("telemetry.html", "text/html"),
                "/telemetry.html": ("telemetry.html", "text/html"),
                "/telemetry.js": ("telemetry.js", "text/javascript"),
                "/style.css": ("style.css", "text/css"),
            }
            resource = files.get(path)
            if resource and (WEB_DIR / resource[0]).is_file():
                name, mime = resource
                self.reply(200, (WEB_DIR / name).read_bytes(), f"{mime}; charset=utf-8")
            else:
                self.reply(404)

    def do_POST(self):
        if self.headers.get("Host") != self.server.host or self.headers.get("Origin") != self.server.url:
            self.reply(403)
            return
        body = self._read_json_body()

        path = self.path.split("?", 1)[0]
        store: BBoxTelemetryStore = self.server.store

        if path == "/api/telemetry/clear":
            self.reply_json(200, store.clear())
        elif path == "/api/telemetry/export":
            self.reply_json(200, store.export(save_png=bool(body.get("save_png", True))))
        else:
            self.reply(404)

    def log_message(self, _format, *_arguments):
        pass


def open_debug_window(url: str):
    """Mở cửa sổ Debug BBOX Monitor độc lập bằng Edge --app."""
    for folder in (os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles")):
        if folder:
            edge = Path(folder) / "Microsoft" / "Edge" / "Application" / "msedge.exe"
            if edge.is_file():
                subprocess.Popen([str(edge), f"--app={url}", "--window-size=1120,760"])
                return
    webbrowser.open(url)


def create_debug_server(store: Optional[BBoxTelemetryStore] = None, port: int = 8767) -> ThreadingHTTPServer:
    """Khởi tạo server Debug Dashboard độc lập (hỗ trợ port=0 cho unit test)."""
    server = ThreadingHTTPServer(("127.0.0.1", port), DebugRequestHandler)
    actual_port = server.server_address[1]
    server.host = f"127.0.0.1:{actual_port}"
    server.url = f"http://{server.host}"
    server.store = store if store is not None else BBoxTelemetryStore()
    server.last_client = time.monotonic()
    return server


def start_debug_dashboard_background(
    store: BBoxTelemetryStore, port: int = 8767, open_browser: bool = True
) -> Optional[ThreadingHTTPServer]:
    """Khởi chạy Debug Dashboard trên luồng nền song song với Web GCS chính."""
    (ROOT / DEFAULT_TELEMETRY_DIR).mkdir(parents=True, exist_ok=True)
    url = f"http://127.0.0.1:{port}"
    try:
        server = create_debug_server(store=store, port=port)
    except OSError:
        try:
            with _DIRECT_OPENER.open(url + "/api/identity", timeout=1) as resp:
                if json.load(resp).get("app") == "debug-dashboard" and open_browser:
                    open_debug_window(url)
        except (URLError, ValueError):
            pass
        return None

    threading.Thread(target=server.serve_forever, daemon=True).start()
    if open_browser:
        threading.Timer(0.55, open_debug_window, args=(server.url,)).start()
    return server


def main():
    cli = argparse.ArgumentParser(description="Debug Dashboard — Real-Time BBOX Flagging Monitor")
    cli.add_argument("--port", type=int, default=8767, help="Cổng Debug Dashboard (mặc định: 8767)")
    cli.add_argument("--no-browser", action="store_true", help="Không tự mở cửa sổ")
    args = cli.parse_args()

    (ROOT / DEFAULT_TELEMETRY_DIR).mkdir(parents=True, exist_ok=True)
    server = create_debug_server(port=args.port)
    if not args.no_browser:
        threading.Timer(0.25, open_debug_window, args=(server.url,)).start()
    print(f"[*] Debug BBOX Dashboard đang chạy tại: {server.url}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
