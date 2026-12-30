"""
Tầng Model — Bộ Giám Sát Tài Nguyên Biên & Tiến Trình `0-Dependency` (`EdgeResourceMonitor`, WP90).
Đo RAM tiến trình (Windows `psapi` / Linux `/proc/self/status`), VRAM GPU (tùy chọn `torch.cuda`),
CPU %, số luồng, dung lượng Memory Bank (KB), ngưỡng ngân sách RAM Pi 5 và độ trễ 8 tầng (`p50/p95/max`).
"""

from __future__ import annotations

from collections import deque
import ctypes
import logging
import math
import os
import platform
import sys
import threading
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple

try:
    import numpy as np  # noqa: F401
except Exception:
    np = None  # type: ignore[assignment]

try:
    import torch
except Exception:
    torch = None  # type: ignore[assignment]

DEFAULT_STAGE_KEYS: Tuple[str, ...] = (
    "inf_ms",
    "post_ms",
    "gme_ms",
    "track_ms",
    "reid_ms",
    "stab_ms",
    "encode_ms",
    "ai_work_ms",
)


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


_WIN_GET_CURRENT_PROCESS = None
_WIN_GET_PROCESS_MEMORY_INFO = None
if sys.platform == "win32":
    try:
        _k32 = ctypes.windll.kernel32
        _k32.GetCurrentProcess.restype = ctypes.c_void_p
        _psapi = ctypes.windll.psapi
        _psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_ProcessMemoryCounters),
            ctypes.c_ulong,
        ]
        _psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        _WIN_GET_CURRENT_PROCESS = _k32.GetCurrentProcess
        _WIN_GET_PROCESS_MEMORY_INFO = _psapi.GetProcessMemoryInfo
    except Exception:
        _WIN_GET_CURRENT_PROCESS = None
        _WIN_GET_PROCESS_MEMORY_INFO = None


def _read_linux_memory_mb() -> Tuple[float, float]:
    rss_kb = 0.0
    hwm_kb = 0.0
    try:
        with open("/proc/self/status", "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        rss_kb = float(parts[1])
                elif line.startswith("VmHWM:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        hwm_kb = float(parts[1])
                if rss_kb > 0.0 and hwm_kb > 0.0:
                    break
    except Exception:
        return 0.0, 0.0
    rss_mb = rss_kb / 1024.0
    peak_mb = max(rss_mb, hwm_kb / 1024.0)
    return rss_mb, peak_mb


def _read_windows_memory_mb() -> Tuple[float, float]:
    if _WIN_GET_CURRENT_PROCESS is None or _WIN_GET_PROCESS_MEMORY_INFO is None:
        return 0.0, 0.0
    try:
        pmc = _ProcessMemoryCounters()
        pmc.cb = ctypes.sizeof(pmc)
        handle = _WIN_GET_CURRENT_PROCESS()
        if not _WIN_GET_PROCESS_MEMORY_INFO(handle, ctypes.byref(pmc), pmc.cb):
            return 0.0, 0.0
        rss_mb = float(pmc.WorkingSetSize) / 1048576.0
        peak_mb = max(rss_mb, float(pmc.PeakWorkingSetSize) / 1048576.0)
        return rss_mb, peak_mb
    except Exception:
        return 0.0, 0.0


def _read_process_memory_mb() -> Tuple[float, float]:
    if sys.platform.startswith("linux"):
        return _read_linux_memory_mb()
    if sys.platform == "win32":
        return _read_windows_memory_mb()
    return 0.0, 0.0


def _read_vram_mb() -> Tuple[float, float]:
    if torch is None:
        return 0.0, 0.0
    try:
        if not torch.cuda.is_available():
            return 0.0, 0.0
        alloc = float(torch.cuda.memory_allocated()) / 1048576.0
        reserved = float(torch.cuda.memory_reserved()) / 1048576.0
        return alloc, reserved
    except Exception:
        return 0.0, 0.0


def _estimate_memory_bank_kb(memory_bank: Any) -> float:
    if memory_bank is None:
        return 0.0
    for attr in ("consolidator", "_consolidator"):
        cons = getattr(memory_bank, attr, None)
        est_fn = getattr(cons, "estimate_memory_bank_kb", None) if cons is not None else None
        if callable(est_fn):
            try:
                val = float(est_fn(memory_bank))
                if math.isfinite(val) and val >= 0.0:
                    return val
            except Exception:
                pass
    total_bytes = 0
    try:
        for pool_name in ("active_tracks", "dormant_tracks", "lost_tracks"):
            pool = getattr(memory_bank, pool_name, None)
            if not isinstance(pool, dict):
                continue
            for tr in list(pool.values()):
                mf = getattr(tr, "mean_feature", None)
                if mf is not None and hasattr(mf, "nbytes"):
                    total_bytes += int(mf.nbytes)
                for proto in list(getattr(tr, "prototypes", ()) or ()):
                    for vec_attr in ("vector", "part_vectors", "part_vis"):
                        arr = getattr(proto, vec_attr, None)
                        if arr is not None and hasattr(arr, "nbytes"):
                            total_bytes += int(arr.nbytes)
    except Exception:
        return 0.0
    return total_bytes / 1024.0


def _percentile_sorted(sorted_vals: List[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return sorted_vals[0]
    pos = (q / 100.0) * (n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def _summarize_window(vals: Iterable[float]) -> Dict[str, float]:
    s = sorted(vals)
    if not s:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
    mean_v = sum(s) / len(s)
    return {
        "mean": round(mean_v, 2),
        "p50": round(_percentile_sorted(s, 50.0), 2),
        "p95": round(_percentile_sorted(s, 95.0), 2),
        "max": round(s[-1], 2),
    }


class EdgeResourceMonitor:
    """Bộ giám sát tài nguyên tiến trình & phân rã độ trễ 8 tầng 0-dependency cho Windows & Raspberry Pi 5."""

    def __init__(
        self,
        ram_budget_mb: float = 4096.0,
        sample_interval_sec: float = 1.0,
        log_interval_sec: float = 10.0,
        history_len: int = 300,
    ):
        self.ram_budget_mb = max(1.0, float(ram_budget_mb))
        self.sample_interval_sec = max(0.05, float(sample_interval_sec))
        self.log_interval_sec = max(0.0, float(log_interval_sec))
        self.history_len = max(10, int(history_len))
        self._lock = threading.Lock()
        self._pid: int = os.getpid()
        self._cpu_count: int = os.cpu_count() or 1
        self._arch: str = platform.machine() or "unknown"
        self._stage_windows: Dict[str, deque] = {}
        self._last_stats: Dict[str, Any] = {}
        self._cached_snapshot: Dict[str, Any] = {}
        self._steps: int = 0
        self._t0: float = 0.0
        self._last_wall_time: float = 0.0
        self._last_cpu_time: float = 0.0
        self._last_cpu_pct: float = 0.0
        self._last_sample_ts: float = 0.0
        self._last_log_ts: float = 0.0
        self.reset()

    def reset(self) -> None:
        now = time.perf_counter()
        cpu_now = time.process_time()
        with self._lock:
            self._stage_windows = {k: deque(maxlen=self.history_len) for k in DEFAULT_STAGE_KEYS}
            self._steps = 0
            self._t0 = now
            self._last_wall_time = now
            self._last_cpu_time = cpu_now
            self._last_cpu_pct = 0.0
            self._last_sample_ts = 0.0
            self._last_log_ts = 0.0
            self._last_stats = {}
            self._cached_snapshot = {}

    def _probe_stats_unlocked(self, now: float, memory_bank: Any = None) -> Dict[str, Any]:
        rss_mb, peak_rss_mb = _read_process_memory_mb()
        vram_alloc_mb, vram_reserved_mb = _read_vram_mb()
        cpu_now = time.process_time()
        wall_dt = now - self._last_wall_time
        if wall_dt > 1e-4:
            cpu_pct = max(0.0, 100.0 * (cpu_now - self._last_cpu_time) / wall_dt)
            self._last_wall_time = now
            self._last_cpu_time = cpu_now
            self._last_cpu_pct = cpu_pct
        else:
            cpu_pct = self._last_cpu_pct
        mb_kb = _estimate_memory_bank_kb(memory_bank)
        ram_budget_pct = round(100.0 * rss_mb / max(1.0, self.ram_budget_mb), 1)
        if ram_budget_pct >= 90.0:
            ram_pressure = "CRITICAL"
        elif ram_budget_pct >= 75.0:
            ram_pressure = "WARN"
        else:
            ram_pressure = "OK"
        stats = {
            "rss_mb": round(rss_mb, 2),
            "peak_rss_mb": round(peak_rss_mb, 2),
            "vram_alloc_mb": round(vram_alloc_mb, 2),
            "vram_reserved_mb": round(vram_reserved_mb, 2),
            "cpu_pct": round(cpu_pct, 1),
            "pid": self._pid,
            "active_threads": threading.active_count(),
            "cpu_count": self._cpu_count,
            "arch": self._arch,
            "memory_bank_kb": round(mb_kb, 2),
            "ram_budget_mb": round(self.ram_budget_mb, 1),
            "ram_budget_pct": ram_budget_pct,
            "ram_pressure": ram_pressure,
            "steps": self._steps,
            "uptime_sec": round(max(0.0, now - self._t0), 1),
        }
        self._last_stats = stats
        self._last_sample_ts = now
        return stats

    def _build_stage_latency_unlocked(self) -> Dict[str, Dict[str, float]]:
        out: Dict[str, Dict[str, float]] = {}
        for key, dq in self._stage_windows.items():
            if dq:
                out[key] = _summarize_window(dq)
        return out

    def sample_process_stats(self, memory_bank: Any = None) -> Dict[str, Any]:
        now = time.perf_counter()
        with self._lock:
            return dict(self._probe_stats_unlocked(now, memory_bank=memory_bank))

    def record_step(self, timings: Dict[str, float], memory_bank: Any = None) -> Dict[str, Any]:
        now = time.perf_counter()
        log_line: Optional[str] = None
        with self._lock:
            self._steps += 1
            if timings:
                for k, v in timings.items():
                    if v is None:
                        continue
                    try:
                        fv = float(v)
                    except (TypeError, ValueError):
                        continue
                    if not math.isfinite(fv):
                        continue
                    dq = self._stage_windows.get(k)
                    if dq is None:
                        dq = deque(maxlen=self.history_len)
                        self._stage_windows[k] = dq
                    dq.append(fv)

            if self._last_sample_ts == 0.0 or (now - self._last_sample_ts) >= self.sample_interval_sec:
                stats = self._probe_stats_unlocked(now, memory_bank=memory_bank)
                snap = dict(stats)
                snap["stage_latency_ms"] = self._build_stage_latency_unlocked()
                self._cached_snapshot = snap
            else:
                snap = self._cached_snapshot

            if self.log_interval_sec > 0.0 and (
                self._last_log_ts == 0.0 or (now - self._last_log_ts) >= self.log_interval_sec
            ):
                self._last_log_ts = now
                log_line = self._format_summary_from_dict(snap)

        if log_line is not None:
            logging.info("[EdgeMonitor] %s", log_line)
        return dict(snap)

    def get_summary(self) -> Dict[str, Any]:
        now = time.perf_counter()
        with self._lock:
            stats = dict(self._last_stats) if self._last_stats else self._probe_stats_unlocked(now)
            stats["steps"] = self._steps
            stats["uptime_sec"] = round(max(0.0, now - self._t0), 1)
            stats["stage_latency_ms"] = self._build_stage_latency_unlocked()
            return stats

    @staticmethod
    def _format_summary_from_dict(summary: Dict[str, Any]) -> str:
        rss = float(summary.get("rss_mb", 0.0))
        peak = float(summary.get("peak_rss_mb", 0.0))
        budget = float(summary.get("ram_budget_mb", 4096.0))
        pct = float(summary.get("ram_budget_pct", 0.0))
        pressure = str(summary.get("ram_pressure", "OK"))
        vram = float(summary.get("vram_alloc_mb", 0.0))
        cpu = float(summary.get("cpu_pct", 0.0))
        thr = int(summary.get("active_threads", 0))
        mb_kb = float(summary.get("memory_bank_kb", 0.0))
        stages = summary.get("stage_latency_ms") or {}
        ai_p95 = float((stages.get("ai_work_ms") or {}).get("p95", 0.0))
        inf_p95 = float((stages.get("inf_ms") or {}).get("p95", 0.0))
        gme_p95 = float((stages.get("gme_ms") or {}).get("p95", 0.0))
        return (
            f"RAM={rss:.1f}/{budget:.0f}MB ({pct:.1f}% {pressure}, peak={peak:.1f}MB) "
            f"VRAM={vram:.1f}MB CPU={cpu:.1f}% thr={thr} MBank={mb_kb:.1f}KB "
            f"p95[ai={ai_p95:.1f}ms inf={inf_p95:.1f}ms gme={gme_p95:.1f}ms]"
        )

    def format_summary_line(self) -> str:
        return self._format_summary_from_dict(self.get_summary())
