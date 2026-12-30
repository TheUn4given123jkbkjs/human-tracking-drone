#!/usr/bin/env python3
"""
Trình kiểm chứng toàn vẹn & xuất bảng phản biện khoa học từ kho bất biến `benchmarks/`.

Sử dụng:
    python benchmarks/build_paper_tables.py --verify-weights
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = BENCH_DIR / "MANIFEST.json"
LEDGER_DIR = BENCH_DIR / "ledger"
TABLES_DIR = BENCH_DIR / "tables"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest(manifest: Dict[str, Any], check_disk_weights: bool) -> List[str]:
    errors: List[str] = []
    for mid, meta in manifest.get("models", {}).items():
        if not meta.get("end2end_nms_free", False):
            errors.append(f"Model {mid} missing end2end_nms_free=true")
        if check_disk_weights:
            p = ROOT / str(meta["path"])
            if not p.is_file():
                errors.append(f"Missing weight on disk for {mid}: {p}")
                continue
            got = sha256_file(p)
            exp = str(meta["sha256"])
            if got != exp:
                errors.append(f"SHA-256 mismatch for {mid}: got={got[:12]} exp={exp[:12]}")
    return errors


def load_ledger(subdir: str) -> List[Dict[str, Any]]:
    folder = LEDGER_DIR / subdir
    if not folder.is_dir():
        return []
    out: List[Dict[str, Any]] = []
    for p in sorted(folder.glob("*.json")):
        out.append(json.loads(p.read_text(encoding="utf-8")))
    return out


def verify_nms_free(records: List[Dict[str, Any]]) -> List[str]:
    errors: List[str] = []
    for rec in records:
        eid = rec.get("exp_id", "unknown")
        for key in ("rows", "videos"):
            for item in rec.get(key, []):
                if int(item.get("nms_calls", -1)) != 0:
                    errors.append(f"{eid}: nms_calls={item.get('nms_calls')} on {item}")
    return errors


def _fmt(val: Any, suffix: str = "") -> str:
    if val is None:
        return "N/A"
    if isinstance(val, float):
        return f"{val:.2f}{suffix}"
    return f"{val}{suffix}"


def write_detector_tables(records: List[Dict[str, Any]]) -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    md_lines = ["# Bảng Đối Chứng Detector Đa Miền (NMS-Free = 0)", ""]
    csv_rows: List[Dict[str, Any]] = []
    for rec in records:
        md_lines.append(f"## {rec['exp_id']} ({rec.get('hardware', '')})")
        if rec["exp_id"].endswith("4way"):
            md_lines.append("| Model | VD B50 | PD B50 | COCO B50 | SAR4 B50 | ADV5 B50 | Mean B50 | Mean M50 | Inf ms | NMS |")
            md_lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
            for r in rec["rows"]:
                md_lines.append(
                    f"| {r['label']} | {_fmt(r['vd_box50'], '%')} | {_fmt(r['pd_box50'], '%')} | "
                    f"{_fmt(r['coco_box50'], '%')} | {_fmt(r['sar4_box50'], '%')} | {_fmt(r['adv5_box50'], '%')} | "
                    f"**{_fmt(r['mean_box50'], '%')}** | **{_fmt(r['mean_msk50'], '%')}** | {_fmt(r['inf_ms'])} | {r['nms_calls']} |"
                )
                csv_rows.append({"exp_id": rec["exp_id"], **r})
        else:
            md_lines.append("| Model | VD B50 | VD Dis50 | PD B50 | VD M50 | PD M50 | Inf ms | NMS |")
            md_lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
            for r in rec["rows"]:
                md_lines.append(
                    f"| {r['label']} | {_fmt(r['vd_box50'], '%')} | {_fmt(r['vd_dis50'], '%')} | "
                    f"{_fmt(r['pd_box50'], '%')} | {_fmt(r['vd_msk50'], '%')} | {_fmt(r['pd_msk50'], '%')} | "
                    f"{_fmt(r['inf_ms'])} | {r['nms_calls']} |"
                )
        md_lines.append("")
    (TABLES_DIR / "detector_multidomain.md").write_text("\n".join(md_lines), encoding="utf-8")
    if csv_rows:
        keys = list(csv_rows[0].keys())
        with (TABLES_DIR / "detector_4way.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(csv_rows)


def write_ablation_tables(records: List[Dict[str, Any]]) -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    md_lines = ["# Bảng Đối Chứng Ablation Pipeline (Pha 8 -> Pha 9)", ""]
    csv_rows: List[Dict[str, Any]] = []
    for rec in records:
        md_lines.append(f"## {rec['exp_id']} — {rec.get('phase', '')} (`{rec.get('git_commit', '')}`)")
        md_lines.append("| Video | Model | Frames | Unique IDs | Lock % | REID_OK | FPS | MB KB | NMS |")
        md_lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for v in rec["videos"]:
            md_lines.append(
                f"| {v['video']} | {v['model']} | {v['frames']} | {v['unique_ids']} | "
                f"{_fmt(v.get('lock_pct'), '%')} | {_fmt(v.get('reid_ok'))} | {_fmt(v.get('fps'))} | "
                f"{_fmt(v.get('memory_bank_kb'))} | {v['nms_calls']} |"
            )
            csv_rows.append({
                "exp_id": rec["exp_id"],
                "git_commit": rec.get("git_commit", ""),
                "video": v["video"],
                "model": v["model"],
                "frames": v["frames"],
                "unique_ids": v["unique_ids"],
                "lock_pct": v.get("lock_pct", ""),
                "reid_ok": v.get("reid_ok", ""),
                "fps": v.get("fps", ""),
                "memory_bank_kb": v.get("memory_bank_kb", ""),
                "nms_calls": v["nms_calls"],
            })
        md_lines.append("")
    (TABLES_DIR / "pipeline_ablation.md").write_text("\n".join(md_lines), encoding="utf-8")
    if csv_rows:
        keys = list(csv_rows[0].keys())
        with (TABLES_DIR / "pipeline_ablation.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(csv_rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify & export scientific benchmark tables.")
    parser.add_argument("--verify-weights", action="store_true", help="Verify SHA-256 of local weights on disk.")
    args = parser.parse_args()

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    det_records = load_ledger("01_detector_multidomain")
    abl_records = load_ledger("02_ablation_pipeline")

    errors = verify_manifest(manifest, check_disk_weights=args.verify_weights)
    errors.extend(verify_nms_free(det_records + abl_records))
    if errors:
        for err in errors:
            print(f"[FAIL] {err}")
        return 1

    write_detector_tables(det_records)
    write_ablation_tables(abl_records)
    print(
        f"[OK] Verified {len(manifest['models'])} models, {len(det_records)} detector ledgers, "
        f"{len(abl_records)} pipeline ledgers (NMS=0). Tables exported to {TABLES_DIR}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
