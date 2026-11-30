#!/usr/bin/env python3
"""Independent error analysis, overlay verification, and h<32px sensitivity audit.

Authored by: Pham Duc Tho (2A202603182) — Group NHOMVINT023 (Day 16 Track A).

This script runs fully offline using only the repository's committed artifacts
(data_manifest.csv, evidence/selected.csv, evidence/verification_details.csv,
outputs/summary.json, outputs/inference_cache.json, and evidence/overlays/*.png).

Core checks & analyses:
1. Height-threshold sensitivity sweep (h < 16, 24, 32, 48, 64 px) on top-20
   baseline vs proposed selections, cross-checked against outputs/summary.json
   (including exact hypergeometric p-value for h < 32 px).
2. Visual overlay verification audit for all 7 committed PNG overlays
   (file integrity via PNG IHDR, pool role, non-ND license, rank/verified match).
3. Quantitative FP / FN root-cause analysis & IoA (inside_ratio) filter diagnostic:
   - FP #1 (coco-000000013291): tile-cut / sub-box overlap inside SSDlite320 boxes.
   - FP #2 (coco-000000005001): COCO crowd-annotation cap (n_gt_person=13) with
     real background small persons outside SSDlite320 boxes.
   - Baseline Miss (coco-000000017029): 0 GT persons, zero detector disagreement.
   - Pool Missed FN (coco-000000001000): occluded small persons, SAHI=0 pulls
     hybrid score below top-20 cutoff.
4. Exports structured JSON report (evidence/error_sensitivity_audit.json) and
   a 2-panel visualization (evidence/charts/error_sensitivity_analysis.png).

Usage:
    python src/analyze_error_sensitivity.py
    python src/analyze_error_sensitivity.py --no-plot
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import struct
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT_DIR / "data_manifest.csv"
SELECTED_PATH = ROOT_DIR / "evidence" / "selected.csv"
DETAILS_PATH = ROOT_DIR / "evidence" / "verification_details.csv"
SUMMARY_PATH = ROOT_DIR / "outputs" / "summary.json"
CACHE_PATH = ROOT_DIR / "outputs" / "inference_cache.json"
OVERLAYS_DIR = ROOT_DIR / "evidence" / "overlays"
REPORT_OUT_PATH = ROOT_DIR / "evidence" / "error_sensitivity_audit.json"
CHART_OUT_PATH = ROOT_DIR / "evidence" / "charts" / "error_sensitivity_analysis.png"

CONF_THRESH_PRIMARY = 0.30
IOU_THRESH = 0.50
SMALL_HEIGHT_PX = 64.0
IOA_FILTER_THRESH = 0.80
SENSITIVITY_THRESHOLDS = [16.0, 24.0, 32.0, 48.0, 64.0]

EXPECTED_OVERLAYS: list[dict[str, Any]] = [
    {
        "filename": "proposed_hit_1_coco-000000014439.png",
        "sample_id": "coco-000000014439",
        "category": "proposed_hit",
        "expected_method": "proposed",
        "expected_rank": 3,
        "expected_verified": True,
        "expected_n_fn_small": 8,
    },
    {
        "filename": "proposed_hit_2_coco-000000007511.png",
        "sample_id": "coco-000000007511",
        "category": "proposed_hit",
        "expected_method": "proposed",
        "expected_rank": 5,
        "expected_verified": True,
        "expected_n_fn_small": 12,
    },
    {
        "filename": "proposed_hit_3_coco-000000018491.png",
        "sample_id": "coco-000000018491",
        "category": "proposed_hit",
        "expected_method": "proposed",
        "expected_rank": 8,
        "expected_verified": True,
        "expected_n_fn_small": 1,
    },
    {
        "filename": "proposed_fp_1_coco-000000013291.png",
        "sample_id": "coco-000000013291",
        "category": "proposed_fp_subbox",
        "expected_method": "proposed",
        "expected_rank": 7,
        "expected_verified": False,
        "expected_n_fn_small": 0,
    },
    {
        "filename": "proposed_fp_2_coco-000000005001.png",
        "sample_id": "coco-000000005001",
        "category": "proposed_fp_missing_gt",
        "expected_method": "proposed",
        "expected_rank": 16,
        "expected_verified": False,
        "expected_n_fn_small": 0,
    },
    {
        "filename": "baseline_miss_1_coco-000000017029.png",
        "sample_id": "coco-000000017029",
        "category": "baseline_miss",
        "expected_method": "baseline",
        "expected_rank": 5,
        "expected_verified": False,
        "expected_n_fn_small": 0,
    },
    {
        "filename": "pool_missed_fn_1_coco-000000001000.png",
        "sample_id": "coco-000000001000",
        "category": "pool_missed_fn",
        "expected_method": None,
        "expected_rank": None,
        "expected_verified": None,
        "expected_n_fn_small": 2,
    },
]


def read_png_dimensions(path: Path) -> tuple[int, int]:
    """Read width and height from a PNG file header using pure Python stdlib."""
    with path.open("rb") as f:
        header = f.read(24)
    if len(header) < 24 or header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
        raise ValueError(f"Invalid PNG header: {path}")
    width, height = struct.unpack(">II", header[16:24])
    return int(width), int(height)


def box_area(box: list[float]) -> float:
    return max(0.0, float(box[2]) - float(box[0])) * max(0.0, float(box[3]) - float(box[1]))


def box_intersection(a: list[float], b: list[float]) -> float:
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)


def box_iou(a: list[float], b: list[float]) -> float:
    inter = box_intersection(a, b)
    if inter <= 0.0:
        return 0.0
    union = box_area(a) + box_area(b) - inter
    return inter / union if union > 0.0 else 0.0


def box_ioa(inner: list[float], outer: list[float]) -> float:
    """Intersection over Area of `inner` (fraction of `inner` inside `outer`)."""
    area_inner = box_area(inner)
    if area_inner <= 0.0:
        return 0.0
    return box_intersection(inner, outer) / area_inner


def hypergeom_sf_gte(k_obs: int, n_pop: int, n_pos: int, n_draw: int) -> float:
    """Exact P(X >= k_obs) for X ~ Hypergeometric(N=n_pop, K=n_pos, n=n_draw)."""
    denom = math.comb(n_pop, n_draw)
    upper = min(n_pos, n_draw)
    prob = 0.0
    for k in range(k_obs, upper + 1):
        if 0 <= n_draw - k <= n_pop - n_pos:
            prob += (math.comb(n_pos, k) * math.comb(n_pop - n_pos, n_draw - k)) / denom
    return prob


def parse_heights(raw: str) -> list[float]:
    raw = raw.strip()
    if not raw:
        return []
    return [float(tok) for tok in raw.split("|") if tok.strip()]


def load_manifest() -> dict[str, dict[str, str]]:
    with MANIFEST_PATH.open("r", encoding="utf-8", newline="") as f:
        return {row["sample_id"]: row for row in csv.DictReader(f)}


def load_verification_details() -> dict[str, list[dict[str, Any]]]:
    by_method: dict[str, list[dict[str, Any]]] = {"baseline": [], "proposed": []}
    with DETAILS_PATH.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            heights = parse_heights(row["missed_small_heights_px"])
            by_method[row["method"]].append(
                {
                    "method": row["method"],
                    "rank": int(row["rank"]),
                    "sample_id": row["sample_id"],
                    "coco_id": row["coco_id"],
                    "license_ref": row["license_ref"],
                    "verified": row["verified"] == "true",
                    "n_gt_person": int(row["n_gt_person"]),
                    "n_gt_small_lt64": int(row["n_gt_small_lt64"]),
                    "n_fn_small_lt64": int(row["n_fn_small_lt64"]),
                    "missed_small_heights_px": heights,
                    "s_hybrid": float(row["s_hybrid"]),
                    "s_fpn": float(row["s_fpn"]),
                    "s_sahi": float(row["s_sahi"]),
                    "s_unc": float(row["s_unc"]),
                    "s_emb": float(row["s_emb"]),
                }
            )
    return by_method


def load_selected() -> dict[tuple[str, str], dict[str, str]]:
    out: dict[tuple[str, str], dict[str, str]] = {}
    with SELECTED_PATH.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            out[(row["method"], row["sample_id"])] = row
    return out


def compute_ioa_diagnostics(
    item: dict[str, Any],
    ioa_thresh: float = IOA_FILTER_THRESH,
) -> dict[str, Any]:
    """Inspect unmatched small FPN/SAHI boxes and measure their containment (IoA)
    inside primary SSDlite320 boxes (conf >= 0.30)."""
    prim_boxes = [p["box"] for p in item["ssd_person"] if float(p["score"]) >= CONF_THRESH_PRIMARY]

    def inspect_source(preds: list[dict[str, Any]]) -> dict[str, Any]:
        unmatched_small: list[dict[str, Any]] = []
        for p in preds:
            bx = [float(v) for v in p["box"]]
            bh = bx[3] - bx[1]
            if bh >= SMALL_HEIGHT_PX:
                continue
            max_iou = max((box_iou(bx, pb) for pb in prim_boxes), default=0.0)
            if max_iou >= IOU_THRESH:
                continue
            max_ioa = max((box_ioa(bx, pb) for pb in prim_boxes), default=0.0)
            unmatched_small.append(
                {
                    "box": [round(v, 2) for v in bx],
                    "height_px": round(bh, 2),
                    "score": round(float(p["score"]), 5),
                    "max_iou_prim": round(max_iou, 4),
                    "max_ioa_prim": round(max_ioa, 4),
                    "is_subbox": max_ioa >= ioa_thresh,
                }
            )
        unmatched_small.sort(key=lambda x: x["score"], reverse=True)
        raw_score = unmatched_small[0]["score"] if unmatched_small else 0.0
        filtered = [c for c in unmatched_small if not c["is_subbox"]]
        filtered_score = filtered[0]["score"] if filtered else 0.0
        return {
            "raw_score": round(raw_score, 6),
            "filtered_score": round(filtered_score, 6),
            "n_unmatched_small": len(unmatched_small),
            "n_subbox_flagged": sum(1 for c in unmatched_small if c["is_subbox"]),
            "top_candidate": unmatched_small[0] if unmatched_small else None,
            "all_candidates": unmatched_small,
        }

    return {
        "n_primary_ssd_boxes": len(prim_boxes),
        "fpn": inspect_source(item["fpn_person"]),
        "sahi": inspect_source(item["sahi_person"]),
    }


def compute_dev_seed_emb_sim(item: dict[str, Any], dev_seed_embs: list[list[float]]) -> float:
    emb = item["resnet18_emb"]
    best = 0.0
    for seed_emb in dev_seed_embs:
        dot = sum(a * b for a, b in zip(emb, seed_emb))
        if dot > best:
            best = dot
    return round(best, 6)


def compute_low_conf_unc(item: dict[str, Any]) -> float:
    prim_boxes = [p["box"] for p in item["ssd_person"] if float(p["score"]) >= CONF_THRESH_PRIMARY]
    best = 0.0
    for p in item["ssd_person"]:
        sc = float(p["score"])
        if sc >= CONF_THRESH_PRIMARY:
            continue
        bx = [float(v) for v in p["box"]]
        if (bx[3] - bx[1]) >= SMALL_HEIGHT_PX:
            continue
        if any(box_iou(bx, pb) >= IOU_THRESH for pb in prim_boxes):
            continue
        if sc > best:
            best = sc
    return round(min(1.0, best / CONF_THRESH_PRIMARY) if best > 0.0 else 0.0, 6)


def run_error_sensitivity_audit() -> dict[str, Any]:
    errors: list[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            errors.append(msg)

    manifest = load_manifest()
    details = load_verification_details()
    selected = load_selected()
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    cache_images = json.loads(CACHE_PATH.read_text(encoding="utf-8"))["images"]

    baseline_rows = details["baseline"]
    proposed_rows = details["proposed"]
    check(len(baseline_rows) == 20, f"Expected 20 baseline rows, got {len(baseline_rows)}")
    check(len(proposed_rows) == 20, f"Expected 20 proposed rows, got {len(proposed_rows)}")

    # 1. Height-threshold sensitivity sweep
    sensitivity_sweep: list[dict[str, Any]] = []
    for thresh in SENSITIVITY_THRESHOLDS:
        b_hits = sum(1 for r in baseline_rows if any(h < thresh for h in r["missed_small_heights_px"]))
        p_hits = sum(1 for r in proposed_rows if any(h < thresh for h in r["missed_small_heights_px"]))
        b_pct = round(100.0 * b_hits / len(baseline_rows), 2)
        p_pct = round(100.0 * p_hits / len(proposed_rows), 2)
        delta_pp = round(p_pct - b_pct, 2)
        lift = round(p_hits / b_hits, 2) if b_hits > 0 else None
        b_instances = sum(
            sum(1 for h in r["missed_small_heights_px"] if h < thresh) for r in baseline_rows
        )
        p_instances = sum(
            sum(1 for h in r["missed_small_heights_px"] if h < thresh) for r in proposed_rows
        )
        sensitivity_sweep.append(
            {
                "threshold_px": int(thresh),
                "baseline_hits": b_hits,
                "baseline_pct": b_pct,
                "proposed_hits": p_hits,
                "proposed_pct": p_pct,
                "delta_pp": delta_pp,
                "lift": lift,
                "baseline_missed_instances": b_instances,
                "proposed_missed_instances": p_instances,
            }
        )

    # Cross-check h<64 and h<32 against outputs/summary.json
    row_64 = next(r for r in sensitivity_sweep if r["threshold_px"] == 64)
    row_32 = next(r for r in sensitivity_sweep if r["threshold_px"] == 32)
    check(
        row_64["baseline_hits"] == summary["primary_k20"]["baseline_hits"]
        and row_64["proposed_hits"] == summary["primary_k20"]["proposed_hits"],
        "h<64px sensitivity hits mismatch outputs/summary.json",
    )
    check(
        row_32["baseline_hits"] == summary["sensitivity_lt32_k20"]["baseline_hits"]
        and row_32["proposed_hits"] == summary["sensitivity_lt32_k20"]["proposed_hits"]
        and abs(row_32["delta_pp"] - summary["sensitivity_lt32_k20"]["delta_pp"]) < 1e-6,
        "h<32px sensitivity hits mismatch outputs/summary.json",
    )

    pool_lt32 = summary["pool_prevalence_lt32"]
    hypergeom_p_lt32 = hypergeom_sf_gte(
        row_32["proposed_hits"], pool_lt32["total"], pool_lt32["count"], 20
    )

    # Missed small person height distribution across top-20
    def summarize_heights(rows: list[dict[str, Any]]) -> dict[str, Any]:
        all_h = [h for r in rows for h in r["missed_small_heights_px"]]
        return {
            "total_missed_small_instances": len(all_h),
            "images_with_error": sum(1 for r in rows if r["n_fn_small_lt64"] > 0),
            "min_height_px": round(min(all_h), 1) if all_h else None,
            "median_height_px": round(statistics.median(all_h), 1) if all_h else None,
            "mean_height_px": round(statistics.mean(all_h), 1) if all_h else None,
            "max_height_px": round(max(all_h), 1) if all_h else None,
            "count_lt_16px": sum(1 for h in all_h if h < 16.0),
            "count_16_32px": sum(1 for h in all_h if 16.0 <= h < 32.0),
            "count_32_64px": sum(1 for h in all_h if 32.0 <= h < 64.0),
        }

    height_distribution = {
        "baseline_top20": summarize_heights(baseline_rows),
        "proposed_top20": summarize_heights(proposed_rows),
    }

    # 2. Visual overlay verification audit (7 overlays)
    overlay_audit: list[dict[str, Any]] = []
    details_lookup = {(r["method"], r["sample_id"]): r for r in baseline_rows + proposed_rows}
    for spec in EXPECTED_OVERLAYS:
        fpath = OVERLAYS_DIR / spec["filename"]
        exists = fpath.exists()
        check(exists, f"Missing overlay PNG: {spec['filename']}")
        width, height, size_kb = 0, 0, 0.0
        if exists:
            width, height = read_png_dimensions(fpath)
            size_kb = round(fpath.stat().st_size / 1024.0, 1)
            check(width > 0 and height > 0, f"Invalid dimensions for {spec['filename']}")

        sid = spec["sample_id"]
        man_row = manifest.get(sid)
        check(man_row is not None, f"Overlay {sid} missing from data_manifest.csv")
        license_ref = man_row["license_ref"] if man_row else ""
        if man_row:
            check(man_row["role"] == "pool", f"Overlay {sid} role={man_row['role']}, expected pool")
            check(man_row["rights_status"] == "allowed", f"Overlay {sid} rights_status!=allowed")
            check(
                "ND" not in license_ref and "NoDerivs" not in license_ref,
                f"Overlay {sid} has ND license: {license_ref}",
            )

        if spec["expected_method"] is not None:
            det = details_lookup.get((spec["expected_method"], sid))
            sel = selected.get((spec["expected_method"], sid))
            check(det is not None, f"Overlay {sid} missing from verification_details.csv")
            check(sel is not None, f"Overlay {sid} missing from selected.csv")
            if det:
                check(det["rank"] == spec["expected_rank"], f"Overlay {sid} rank mismatch")
                check(det["verified"] == spec["expected_verified"], f"Overlay {sid} verified mismatch")
                check(
                    det["n_fn_small_lt64"] == spec["expected_n_fn_small"],
                    f"Overlay {sid} n_fn_small_lt64 mismatch",
                )
            if sel:
                expected_ref = f"evidence/overlays/{spec['filename']}"
                check(sel["reference"] == expected_ref, f"selected.csv reference mismatch for {sid}")

        overlay_audit.append(
            {
                "filename": spec["filename"],
                "sample_id": sid,
                "category": spec["category"],
                "png_width": width,
                "png_height": height,
                "file_size_kb": size_kb,
                "license_ref": license_ref,
                "expected_method": spec["expected_method"],
                "expected_rank": spec["expected_rank"],
                "expected_verified": spec["expected_verified"],
                "expected_n_fn_small": spec["expected_n_fn_small"],
            }
        )

    # 3. Quantitative FP / FN root-cause & IoA (inside_ratio) filter audit
    dev_seed_embs = [cache_images[sid]["resnet18_emb"] for sid in summary["dev_seed_ids"]]
    top20_ioa_impact: list[dict[str, Any]] = []
    for row in proposed_rows:
        sid = row["sample_id"]
        diag = compute_ioa_diagnostics(cache_images[sid], IOA_FILTER_THRESH)
        filtered_hybrid = round(
            0.50 * diag["fpn"]["filtered_score"]
            + 0.25 * diag["sahi"]["filtered_score"]
            + 0.15 * row["s_unc"]
            + 0.10 * max(0.0, row["s_emb"]),
            6,
        )
        top20_ioa_impact.append(
            {
                "rank": row["rank"],
                "sample_id": sid,
                "verified": row["verified"],
                "n_gt_person": row["n_gt_person"],
                "n_fn_small_lt64": row["n_fn_small_lt64"],
                "s_hybrid_raw": row["s_hybrid"],
                "s_hybrid_ioa_filtered": filtered_hybrid,
                "delta_hybrid": round(filtered_hybrid - row["s_hybrid"], 6),
                "s_fpn_raw": row["s_fpn"],
                "s_fpn_filtered": diag["fpn"]["filtered_score"],
                "s_sahi_raw": row["s_sahi"],
                "s_sahi_filtered": diag["sahi"]["filtered_score"],
                "fpn_subbox_flagged": diag["fpn"]["n_subbox_flagged"],
                "sahi_subbox_flagged": diag["sahi"]["n_subbox_flagged"],
                "top_fpn_candidate": diag["fpn"]["top_candidate"],
                "top_sahi_candidate": diag["sahi"]["top_candidate"],
            }
        )

    fp1_diag = next(x for x in top20_ioa_impact if x["sample_id"] == "coco-000000013291")
    fp2_diag = next(x for x in top20_ioa_impact if x["sample_id"] == "coco-000000005001")
    check(
        fp1_diag["sahi_subbox_flagged"] >= 1
        and fp1_diag["s_sahi_filtered"] < fp1_diag["s_sahi_raw"],
        "Expected IoA>=0.80 filter to catch SAHI tile-cut sub-box on coco-000000013291",
    )
    check(
        fp2_diag["n_gt_person"] == 13
        and fp2_diag["s_fpn_filtered"] == fp2_diag["s_fpn_raw"],
        "Expected coco-000000005001 to have n_gt_person=13 and non-subbox FPN detections",
    )

    # Pool Missed FN (coco-000000001000)
    fn_item = cache_images["coco-000000001000"]
    fn_diag = compute_ioa_diagnostics(fn_item, IOA_FILTER_THRESH)
    fn_emb = compute_dev_seed_emb_sim(fn_item, dev_seed_embs)
    fn_unc = compute_low_conf_unc(fn_item)
    fn_hybrid = round(
        0.50 * fn_diag["fpn"]["raw_score"]
        + 0.25 * fn_diag["sahi"]["raw_score"]
        + 0.15 * fn_unc
        + 0.10 * max(0.0, fn_emb),
        6,
    )
    rank20_cutoff = proposed_rows[-1]["s_hybrid"]
    check(
        fn_diag["sahi"]["raw_score"] == 0.0 and fn_hybrid < rank20_cutoff,
        "Expected coco-000000001000 to have s_sahi=0.0 and s_hybrid < rank-20 cutoff",
    )

    # Baseline Miss (coco-000000017029)
    base_miss = details_lookup[("baseline", "coco-000000017029")]
    check(
        base_miss["n_gt_person"] == 0 and base_miss["s_fpn"] == 0.0 and base_miss["s_sahi"] == 0.0,
        "Expected baseline miss coco-000000017029 to have 0 GT persons and zero FPN/SAHI signals",
    )

    # How many true-positive images in top-20 keep s_hybrid_ioa_filtered >= rank-20 cutoff?
    tp_items = [x for x in top20_ioa_impact if x["verified"]]
    tp_unchanged_count = sum(1 for x in tp_items if abs(x["delta_hybrid"]) < 1e-6)

    report = {
        "schema": "day16-trackA-error-sensitivity-v1",
        "auditor": "Pham Duc Tho (2A202603182)",
        "status": "passed" if not errors else "failed",
        "errors": errors,
        "sensitivity_sweep_k20": sensitivity_sweep,
        "sensitivity_lt32_stats": {
            "pool_prevalence_lt32": pool_lt32,
            "baseline_hits": row_32["baseline_hits"],
            "baseline_pct": row_32["baseline_pct"],
            "proposed_hits": row_32["proposed_hits"],
            "proposed_pct": row_32["proposed_pct"],
            "delta_pp": row_32["delta_pp"],
            "lift": row_32["lift"],
            "exact_hypergeom_p_value": float(f"{hypergeom_p_lt32:.4e}"),
        },
        "height_distribution_top20": height_distribution,
        "overlay_audit": overlay_audit,
        "error_case_diagnostics": {
            "ioa_filter_threshold": IOA_FILTER_THRESH,
            "rank20_hybrid_cutoff": rank20_cutoff,
            "fp_1_subbox_coco_13291": fp1_diag,
            "fp_2_missing_gt_coco_5001": fp2_diag,
            "baseline_miss_coco_17029": {
                "rank": base_miss["rank"],
                "n_gt_person": base_miss["n_gt_person"],
                "s_hybrid": base_miss["s_hybrid"],
                "s_fpn": base_miss["s_fpn"],
                "s_sahi": base_miss["s_sahi"],
            },
            "pool_missed_fn_coco_1000": {
                "sample_id": "coco-000000001000",
                "s_fpn": fn_diag["fpn"]["raw_score"],
                "s_sahi": fn_diag["sahi"]["raw_score"],
                "s_unc": fn_unc,
                "s_emb": fn_emb,
                "s_hybrid": fn_hybrid,
                "gap_to_rank20_cutoff": round(rank20_cutoff - fn_hybrid, 6),
            },
            "tp_top20_unchanged_by_ioa_filter": tp_unchanged_count,
            "tp_top20_total": len(tp_items),
        },
        "top20_proposed_ioa_impact": top20_ioa_impact,
    }
    return report


def render_chart(report: dict[str, Any], out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sweep = report["sensitivity_sweep_k20"]
    thresholds = [f"<{r['threshold_px']}px" for r in sweep]
    x_pos = list(range(len(thresholds)))
    prop_pcts = [r["proposed_pct"] for r in sweep]
    base_pcts = [r["baseline_pct"] for r in sweep]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=160)
    fig.patch.set_facecolor("white")

    # Panel A: Height-Threshold Sensitivity Curve (Precision@20)
    ax1.plot(
        x_pos,
        prop_pcts,
        marker="o",
        linewidth=2.5,
        markersize=7,
        color="#1d4ed8",
        label="Proposed: Hybrid + DivGuard",
    )
    ax1.plot(
        x_pos,
        base_pcts,
        marker="s",
        linewidth=2.2,
        markersize=6.5,
        linestyle="--",
        color="#dc2626",
        label="Baseline: Random (seed=16)",
    )
    ax1.fill_between(x_pos, base_pcts, prop_pcts, color="#93c5fd", alpha=0.22)

    for i, (bp, pp) in enumerate(zip(base_pcts, prop_pcts)):
        ax1.annotate(
            f"{pp:.0f}%",
            (i, pp),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color="#1e3a8a",
        )
        ax1.annotate(
            f"{bp:.0f}%",
            (i, bp),
            textcoords="offset points",
            xytext=(0, -14),
            ha="center",
            fontsize=8.5,
            color="#991b1b",
        )

    # Highlight h < 32 px and h < 64 px deltas
    idx_32 = 2
    idx_64 = 4
    ax1.annotate(
        "+75.0 pp\n(16/20 vs 1/20)",
        xy=(idx_32, 42.5),
        ha="center",
        va="center",
        fontsize=8.5,
        fontweight="bold",
        color="#1e3a8a",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#eff6ff", edgecolor="#3b82f6", lw=1),
    )
    ax1.annotate(
        "+65.0 pp\n(18/20 vs 5/20)",
        xy=(idx_64 - 0.35, 57.5),
        ha="center",
        va="center",
        fontsize=8.5,
        fontweight="bold",
        color="#1e3a8a",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#eff6ff", edgecolor="#3b82f6", lw=1),
    )

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(thresholds, fontsize=9.5)
    ax1.set_ylim(-10, 108)
    ax1.set_xlabel("Target Small-Person Height Threshold (px)", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Precision@20 (%)", fontsize=10, fontweight="bold")
    ax1.set_title("A. Sensitivity Sweep: Proposed vs Baseline (K = 20)", fontsize=11, fontweight="bold")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="upper left", fontsize=8.8, frameon=True)

    # Panel B: Top-20 Proposed Breakdown (Missed Small Persons & FP Root-Causes)
    top20 = report["top20_proposed_ioa_impact"]
    ranks = [r["rank"] for r in top20]
    fn_counts = [r["n_fn_small_lt64"] for r in top20]
    bar_colors = []
    for r in top20:
        if r["sample_id"] == "coco-000000013291":
            bar_colors.append("#ef4444")  # FP #1 sub-box
        elif r["sample_id"] == "coco-000000005001":
            bar_colors.append("#f59e0b")  # FP #2 COCO missing GT
        else:
            bar_colors.append("#2563eb")  # Verified TP

    bars = ax2.bar(ranks, fn_counts, color=bar_colors, edgecolor="#1e293b", linewidth=0.6)
    for bar, r in zip(bars, top20):
        if r["n_fn_small_lt64"] > 0:
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.25,
                str(r["n_fn_small_lt64"]),
                ha="center",
                va="bottom",
                fontsize=8,
                color="#1e293b",
            )

    # Annotate the two FP cases directly at y=0
    fp1 = report["error_case_diagnostics"]["fp_1_subbox_coco_13291"]
    ax2.annotate(
        f"FP #1 (rank 7: 13291)\nSub-box IoA\nSAHI {fp1['s_sahi_raw']:.2f}→{fp1['s_sahi_filtered']:.2f}",
        xy=(7, 0.2),
        xytext=(7.3, 6.2),
        ha="center",
        fontsize=7.8,
        fontweight="bold",
        color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#fef2f2", edgecolor="#ef4444", lw=1),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.2),
    )
    ax2.annotate(
        "FP #2 (rank 16: 5001)\nCOCO Missing GT\n(n_gt=13, crowd cap)",
        xy=(16, 0.2),
        xytext=(15.5, 9.2),
        ha="center",
        fontsize=7.8,
        fontweight="bold",
        color="#92400e",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#fffbeb", edgecolor="#f59e0b", lw=1),
        arrowprops=dict(arrowstyle="->", color="#d97706", lw=1.2),
    )

    total_prop_fn = report["height_distribution_top20"]["proposed_top20"]["total_missed_small_instances"]
    total_base_fn = report["height_distribution_top20"]["baseline_top20"]["total_missed_small_instances"]
    ax2.set_xticks(ranks)
    ax2.set_ylim(0, 14.2)
    ax2.set_xlabel("Proposed Top-20 Rank", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Missed Small Persons (h < 64 px)", fontsize=10, fontweight="bold")
    ax2.set_title(
        f"B. Top-20 Proposed Error Capture ({total_prop_fn} vs {total_base_fn} Baseline) & FP Diagnosis",
        fontsize=10.5,
        fontweight="bold",
    )
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5)

    fig.suptitle(
        "Day 16 Track A — Height Sensitivity (h < 32 px) & Visual Error Audit (NHOMVINT023)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run h<32px sensitivity audit, 7-overlay verification, and FP/FN IoA analysis."
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip matplotlib chart generation (pure Python stdlib mode).",
    )
    args = parser.parse_args()

    report = run_error_sensitivity_audit()
    REPORT_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if not args.no_plot:
        render_chart(report, CHART_OUT_PATH)

    lt32 = report["sensitivity_lt32_stats"]
    hdist = report["height_distribution_top20"]
    fp1 = report["error_case_diagnostics"]["fp_1_subbox_coco_13291"]
    fp2 = report["error_case_diagnostics"]["fp_2_missing_gt_coco_5001"]
    fn1 = report["error_case_diagnostics"]["pool_missed_fn_coco_1000"]

    print(
        f"[INFO] Sensitivity h<32px: proposed={lt32['proposed_hits']}/20 ({lt32['proposed_pct']:.1f}%) "
        f"vs baseline={lt32['baseline_hits']}/20 ({lt32['baseline_pct']:.1f}%), "
        f"delta=+{lt32['delta_pp']:.1f} pp, p_hypergeom={lt32['exact_hypergeom_p_value']:.4e}"
    )
    print(
        f"[INFO] Missed small person instances in top-20: "
        f"proposed={hdist['proposed_top20']['total_missed_small_instances']} "
        f"(median={hdist['proposed_top20']['median_height_px']} px) "
        f"vs baseline={hdist['baseline_top20']['total_missed_small_instances']} "
        f"(median={hdist['baseline_top20']['median_height_px']} px)"
    )
    print(
        f"[INFO] FP #1 coco-000000013291 (sub-box): IoA>=0.80 drops SAHI "
        f"{fp1['s_sahi_raw']:.4f} -> {fp1['s_sahi_filtered']:.4f}, "
        f"hybrid {fp1['s_hybrid_raw']:.4f} -> {fp1['s_hybrid_ioa_filtered']:.4f}"
    )
    print(
        f"[INFO] FP #2 coco-000000005001 (COCO missing GT): n_gt_person={fp2['n_gt_person']}, "
        f"FPN={fp2['s_fpn_raw']:.4f} unchanged by IoA filter ({fp2['s_fpn_filtered']:.4f})"
    )
    print(
        f"[INFO] Pool Missed FN coco-000000001000: s_fpn={fn1['s_fpn']:.4f}, "
        f"s_sahi={fn1['s_sahi']:.4f}, s_hybrid={fn1['s_hybrid']:.4f} "
        f"(gap={fn1['gap_to_rank20_cutoff']:.4f} below rank-20 cutoff)"
    )
    print(f"[INFO] Verified {len(report['overlay_audit'])}/7 overlay PNGs (all pool, non-ND).")
    print(f"[INFO] Wrote audit report: {REPORT_OUT_PATH}")
    if not args.no_plot:
        print(f"[INFO] Wrote analysis chart: {CHART_OUT_PATH}")

    if report["errors"]:
        for err in report["errors"]:
            print(f"[FAIL] {err}")
        sys.exit(1)

    print("[PASS] ERROR & SENSITIVITY AUDIT PASSED (0 errors).")


if __name__ == "__main__":
    main()
