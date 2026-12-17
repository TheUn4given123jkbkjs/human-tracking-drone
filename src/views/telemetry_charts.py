"""
Tầng View — Vẽ Biểu đồ BBOX Flagging 3 Tầng bằng Matplotlib OO API (`Figure` + `FigureCanvasAgg`).

Tách hoàn toàn khỏi `scripts/analyze_bbox_stability.py` để bản đóng gói Portable ZIP
và Debug Monitor xuất ảnh PNG độc lập không bị phụ thuộc ngược `src -> scripts`.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Set

import numpy as np

from src.models.telemetry import compute_rms_accel


def _shade_crossover_spans(ax: Any, crossover_frames: Set[int]) -> None:
    if not crossover_frames:
        return
    sorted_cf = sorted(crossover_frames)
    start = prev = sorted_cf[0]
    for cf in sorted_cf[1:] + [None]:
        if cf is None or cf > prev + 1:
            ax.axvspan(start, prev + 1, color="#fff3cd", alpha=0.55, zorder=0)
            if cf is not None:
                start = prev = cf
        else:
            prev = cf


def plot_bbox_flagging_chart(
    n_frames: int,
    selected_ids: List[int],
    plot_series: Dict[int, Dict[str, Any]],
    crossover_frames: Set[int],
    title: str,
    output_png: Path,
) -> None:
    """Vẽ biểu đồ BBOX Flagging 3 tầng bằng Matplotlib OO API (an toàn đa luồng, không dùng `pyplot`)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    frames = np.arange(n_frames)
    fig = Figure(figsize=(15, 9), dpi=140, facecolor="white")
    FigureCanvasAgg(fig)
    axes = fig.subplots(3, 1, sharex=True)

    colors = ["#c96d2d", "#2c7fb8", "#238b45", "#8856a7"]
    ff_markers = ["x", "^", "s", "o"]
    spike_colors = ["#d62728", "#6a3d9a", "#e6550d", "#3182bd"]
    y_specs = [
        ("raw_x", "stb_x", "Tọa độ X tâm bbox (px)"),
        ("raw_y", "stb_y", "Tọa độ Y tâm bbox (px)"),
        ("raw_L", "stb_L", "Độ dài cạnh bbox L = √(w·h) (px)"),
    ]

    for ax_idx, (rk, sk, ylabel) in enumerate(y_specs):
        ax = axes[ax_idx]
        ax.set_ylabel(ylabel, fontsize=10, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.set_xlim(0, max(1, n_frames - 1))
        _shade_crossover_spans(ax, crossover_frames)

        for idx, tid in enumerate(selected_ids):
            ps = plot_series[tid]
            col = colors[idx % len(colors)]
            spk_col = spike_colors[idx % len(spike_colors)]
            raw_arr = np.array([np.nan if v is None else v for v in ps[rk]], dtype=float)
            stb_arr = np.array([np.nan if v is None else v for v in ps[sk]], dtype=float)

            valid_raw = ~np.isnan(raw_arr)
            if np.any(valid_raw):
                ax.plot(frames[valid_raw], raw_arr[valid_raw], color=col, alpha=0.32, linewidth=1.0,
                        linestyle="--", label=f"Raw YOLO #{tid}" if ax_idx == 0 else None)
            ax.plot(frames, stb_arr, color=col, alpha=0.95, linewidth=1.45,
                    label=f"Stabilized #{tid}" if ax_idx == 0 else None)

            if ps["ff"]:
                ff_x = np.array(ps["ff"], dtype=int)
                ax.scatter(ff_x, stb_arr[ff_x], marker=ff_markers[idx % len(ff_markers)], s=28,
                           color=spk_col, alpha=0.85, zorder=4,
                           label=f"#{tid} forward-fill ({len(ps['ff'])}f)" if ax_idx == 0 else None)
            if ps["spikes"]:
                sp_x = np.array(ps["spikes"], dtype=int)
                ax.scatter(sp_x, raw_arr[sp_x], marker="D", facecolors="none", edgecolors=spk_col,
                           linewidths=1.3, s=42, zorder=5,
                           label=f"#{tid} flagged spike ({len(ps['spikes'])})" if ax_idx == 0 else None)

    axes[0].set_title(title, fontsize=12, fontweight="bold", pad=10)
    axes[0].legend(loc="upper right", ncol=3, fontsize=8.2, framealpha=0.9)
    axes[2].set_xlabel(
        "Frame index (nền vàng = giao thoa giữa 2 mục tiêu; ×/▲ = forward-fill; ◇ = spike bất thường)",
        fontsize=10,
        fontweight="bold",
    )
    fig.tight_layout()
    output_png = Path(output_png)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    tmp_png = Path(str(output_png) + ".tmp.png")
    fig.savefig(tmp_png, bbox_inches="tight")
    fig.clear()
    os.replace(tmp_png, output_png)


_plot_bbox_flagging_chart = plot_bbox_flagging_chart

__all__ = ["compute_rms_accel", "plot_bbox_flagging_chart", "_plot_bbox_flagging_chart"]
