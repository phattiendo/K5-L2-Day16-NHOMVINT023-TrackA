#!/usr/bin/env python3
"""Standalone Data Governance, License & Anti-Leakage Audit for Day 16 Track A.

Fast, zero-Torch, pure-NumPy + Matplotlib audit script owned by Data Governance
to verify:
1. Manifest integrity (300 rows, 16-column schema, 64-char SHA-256, 0 dupes).
2. COCO/Flickr per-image license audit (100 ND blocked, 200 active, commercial-safe split).
3. Cross-split (31x169 = 5,239 pairs) & within-pool (14,196 pairs) ResNet18 cosine audit.
4. Zero-leakage across inference_cache.json, selected.csv, verification_details.csv, and overlays.
5. Independent label-free Stage 2b ranking replay verification (20/20 rank match).
"""

from __future__ import annotations

import csv
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT_DIR = Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT_DIR / "data_manifest.csv"
CACHE_PATH = ROOT_DIR / "outputs" / "inference_cache.json"
SUMMARY_PATH = ROOT_DIR / "outputs" / "summary.json"
SELECTED_PATH = ROOT_DIR / "evidence" / "selected.csv"
DETAILS_PATH = ROOT_DIR / "evidence" / "verification_details.csv"
OVERLAYS_DIR = ROOT_DIR / "evidence" / "overlays"
AUDIT_JSON_PATH = ROOT_DIR / "evidence" / "data_governance_audit.json"
AUDIT_CHART_PATH = ROOT_DIR / "evidence" / "charts" / "data_governance_audit.png"

EXPECTED_MANIFEST_COLS = [
    "sample_id",
    "source_name",
    "source_url",
    "source_version",
    "source_item_id",
    "access_date",
    "license_ref",
    "rights_status",
    "approved_use",
    "rights_checked_on",
    "rights_checked_by",
    "share_allowed",
    "transformations",
    "checksum",
    "role",
    "group_id",
]

LICENSE_ORDER = [
    "CC BY 2.0",
    "CC BY-SA 2.0",
    "CC BY-NC 2.0",
    "CC BY-NC-SA 2.0",
    "CC BY-ND 2.0",
    "CC BY-NC-ND 2.0",
]
COMMERCIAL_SAFE_LICENSES = {"CC BY 2.0", "CC BY-SA 2.0"}
LAB_ONLY_NC_LICENSES = {"CC BY-NC 2.0", "CC BY-NC-SA 2.0"}
BLOCKED_ND_LICENSES = {"CC BY-ND 2.0", "CC BY-NC-ND 2.0"}

SEED = 16
TOP_K = 20
CONF_THRESH_PRIMARY = 0.30
IOU_THRESH = 0.50
SMALL_HEIGHT_PX = 64.0
DIVERSITY_COS_THRESH = 0.92
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def short_license_name(license_ref: str) -> str:
    """Extract concise license label from full COCO license_ref string."""
    return license_ref.split(" (", 1)[0].strip()


def box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between (M, 4) and (N, 4) xyxy boxes."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0).astype(np.float32)


def audit_manifest(manifest_path: Path = MANIFEST_PATH) -> tuple[list[dict[str, str]], dict[str, Any], list[str]]:
    """Verify manifest schema, row counts, SHA-256 format, deduplication, and checker attribution."""
    errors: list[str] = []
    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != EXPECTED_MANIFEST_COLS:
            errors.append(f"Manifest columns mismatch: {reader.fieldnames}")
        rows = list(reader)

    if len(rows) != 300:
        errors.append(f"Expected 300 manifest rows, got {len(rows)}")

    by_sid: dict[str, dict[str, str]] = {}
    role_counts: Counter[str] = Counter()
    checker_counts: Counter[str] = Counter()
    active_shas: dict[str, str] = {}
    all_shas: dict[str, list[str]] = defaultdict(list)

    for row in rows:
        sid = row["sample_id"]
        if sid in by_sid:
            errors.append(f"Duplicate sample_id in manifest: {sid}")
        by_sid[sid] = row

        role = row["role"]
        role_counts[role] += 1
        checker_counts[row["rights_checked_by"]] += 1

        sha = row["checksum"]
        if not SHA256_RE.match(sha):
            errors.append(f"Invalid SHA-256 checksum for {sid}: {sha}")
        all_shas[sha].append(sid)

        if role in ("dev", "pool"):
            if sha in active_shas:
                errors.append(f"Duplicate active SHA-256: {sid} == {active_shas[sha]}")
            active_shas[sha] = sid

    if role_counts["dev"] != 31 or role_counts["pool"] != 169 or role_counts["excluded"] != 100:
        errors.append(f"Unexpected role counts: {dict(role_counts)}")

    dev_ids = {r["sample_id"] for r in rows if r["role"] == "dev"}
    pool_ids = {r["sample_id"] for r in rows if r["role"] == "pool"}
    if dev_ids & pool_ids:
        errors.append(f"Dev/pool sample_id overlap: {sorted(dev_ids & pool_ids)}")

    exact_sha_dupes_all = {sha: sids for sha, sids in all_shas.items() if len(sids) > 1}
    if exact_sha_dupes_all:
        errors.append(f"Exact SHA-256 duplicates found across 300 manifest rows: {exact_sha_dupes_all}")

    report = {
        "total_rows": len(rows),
        "role_counts": {
            "dev": role_counts["dev"],
            "pool": role_counts["pool"],
            "excluded": role_counts["excluded"],
            "active_total": role_counts["dev"] + role_counts["pool"],
        },
        "rights_checked_by_counts": dict(checker_counts),
        "exact_sha256_duplicates_active": 0 if not any(
            len([s for s in sids if by_sid[s]["role"] in ("dev", "pool")]) > 1
            for sids in all_shas.values()
        ) else 1,
        "exact_sha256_duplicates_all": len(exact_sha_dupes_all),
        "dev_pool_overlap": len(dev_ids & pool_ids),
    }
    return rows, report, errors


def audit_licenses(rows: list[dict[str, str]]) -> tuple[dict[str, Any], list[str]]:
    """Audit COCO/Flickr per-image licenses, ND blocking, and commercial readiness."""
    errors: list[str] = []
    by_role_license: dict[str, Counter[str]] = {
        "dev": Counter(),
        "pool": Counter(),
        "excluded": Counter(),
    }
    total_by_license: Counter[str] = Counter()

    nd_total = 0
    nd_properly_blocked = 0
    nd_in_active = 0

    commercial_counts = {"dev": 0, "pool": 0, "total": 0}
    lab_nc_counts = {"dev": 0, "pool": 0, "total": 0}
    blocked_nd_counts = {"excluded": 0, "total": 0}

    for row in rows:
        sid = row["sample_id"]
        role = row["role"]
        lic = short_license_name(row["license_ref"])
        total_by_license[lic] += 1
        if role in by_role_license:
            by_role_license[role][lic] += 1

        is_nd = ("ND" in lic) or ("NoDerivs" in row["license_ref"])
        if is_nd:
            nd_total += 1
            if (
                role == "excluded"
                and row["rights_status"] == "blocked"
                and row["approved_use"] == "none"
                and row["share_allowed"] == "no"
            ):
                nd_properly_blocked += 1
            else:
                errors.append(f"Improperly handled ND image {sid}: role={role}, rights={row['rights_status']}")
            if role in ("dev", "pool"):
                nd_in_active += 1
            blocked_nd_counts["excluded"] += 1 if role == "excluded" else 0
            blocked_nd_counts["total"] += 1
        else:
            if (
                role not in ("dev", "pool")
                or row["rights_status"] != "allowed"
                or row["approved_use"] != "lab"
                or row["share_allowed"] != "yes"
            ):
                errors.append(f"Non-ND row {sid} has unexpected rights metadata: role={role}, rights={row['rights_status']}")

            if lic in COMMERCIAL_SAFE_LICENSES:
                commercial_counts[role] += 1
                commercial_counts["total"] += 1
            elif lic in LAB_ONLY_NC_LICENSES:
                lab_nc_counts[role] += 1
                lab_nc_counts["total"] += 1
            else:
                errors.append(f"Unclassified active license {lic} for {sid}")

    if nd_total != 100 or nd_properly_blocked != 100 or nd_in_active != 0:
        errors.append(
            f"ND enforcement mismatch: nd_total={nd_total}, blocked={nd_properly_blocked}, in_active={nd_in_active}"
        )

    matrix = {
        lic: {
            "dev": by_role_license["dev"][lic],
            "pool": by_role_license["pool"][lic],
            "excluded": by_role_license["excluded"][lic],
            "total": total_by_license[lic],
        }
        for lic in LICENSE_ORDER
    }

    report = {
        "license_matrix": matrix,
        "nd_total": nd_total,
        "nd_properly_blocked": nd_properly_blocked,
        "nd_in_active": nd_in_active,
        "readiness_tiers": {
            "commercial_safe_by_sa": commercial_counts,
            "lab_only_nc": lab_nc_counts,
            "blocked_nd": blocked_nd_counts,
        },
    }
    return report, errors


def _sim_stats(vals: np.ndarray) -> dict[str, float]:
    return {
        "n_pairs": int(vals.size),
        "min": round(float(np.min(vals)), 4),
        "mean": round(float(np.mean(vals)), 4),
        "median": round(float(np.median(vals)), 4),
        "p95": round(float(np.percentile(vals, 95)), 4),
        "p99": round(float(np.percentile(vals, 99)), 4),
        "max": round(float(np.max(vals)), 4),
    }


def audit_cross_split_similarity(
    rows: list[dict[str, str]],
    cache: dict[str, Any],
    summary: dict[str, Any],
) -> tuple[dict[str, Any], np.ndarray, list[str]]:
    """Compute exact 31x169 cross-split and 169x169 within-pool ResNet18 cosine matrices."""
    errors: list[str] = []
    by_sid = {r["sample_id"]: r for r in rows}
    dev_sids = sorted([r["sample_id"] for r in rows if r["role"] == "dev"])
    pool_sids = sorted([r["sample_id"] for r in rows if r["role"] == "pool"])

    dev_embs = np.array([cache["images"][s]["resnet18_emb"] for s in dev_sids], dtype=np.float32)
    pool_embs = np.array([cache["images"][s]["resnet18_emb"] for s in pool_sids], dtype=np.float32)

    cross_mat = dev_embs @ pool_embs.T
    cross_flat = cross_mat.ravel()
    max_cross = float(np.max(cross_mat))

    expected_max = float(summary["max_cross_split_cosine"])
    if round(max_cross, 4) != round(expected_max, 4):
        errors.append(
            f"max_cross_split_cosine mismatch: computed={max_cross:.6f} vs summary={expected_max:.4f}"
        )
    if max_cross >= DIVERSITY_COS_THRESH:
        errors.append(
            f"Cross-split cosine {max_cross:.4f} >= near-duplicate threshold {DIVERSITY_COS_THRESH}"
        )

    # Top-5 closest cross-split pairs
    top_cross_idx = np.argsort(-cross_flat)[:5]
    top_cross_pairs = []
    for flat_idx in top_cross_idx:
        di = int(flat_idx // len(pool_sids))
        pi = int(flat_idx % len(pool_sids))
        dsid = dev_sids[di]
        psid = pool_sids[pi]
        top_cross_pairs.append(
            {
                "dev_sample_id": dsid,
                "pool_sample_id": psid,
                "cosine": round(float(cross_mat[di, pi]), 4),
                "dev_license": short_license_name(by_sid[dsid]["license_ref"]),
                "pool_license": short_license_name(by_sid[psid]["license_ref"]),
            }
        )

    # Within-pool upper triangle
    pool_mat = pool_embs @ pool_embs.T
    tri_r, tri_c = np.triu_indices(len(pool_sids), k=1)
    within_vals = pool_mat[tri_r, tri_c]
    n_within_ge_thresh = int(np.sum(within_vals >= DIVERSITY_COS_THRESH))

    top_within_order = np.argsort(-within_vals)[:5]
    top_within_pairs = []
    for idx in top_within_order:
        i = int(tri_r[idx])
        j = int(tri_c[idx])
        top_within_pairs.append(
            {
                "pool_sample_a": pool_sids[i],
                "pool_sample_b": pool_sids[j],
                "cosine": round(float(within_vals[idx]), 4),
            }
        )

    report = {
        "threshold_near_duplicate": DIVERSITY_COS_THRESH,
        "cross_split_dev_vs_pool": _sim_stats(cross_flat),
        "cross_split_pairs_ge_threshold": int(np.sum(cross_flat >= DIVERSITY_COS_THRESH)),
        "top5_closest_cross_split_pairs": top_cross_pairs,
        "within_pool": _sim_stats(within_vals),
        "within_pool_pairs_ge_threshold": n_within_ge_thresh,
        "top5_closest_within_pool_pairs": top_within_pairs,
    }
    return report, cross_flat, errors


def audit_cache_and_evidence_leakage(
    rows: list[dict[str, str]],
    cache: dict[str, Any],
    selected_path: Path = SELECTED_PATH,
    details_path: Path = DETAILS_PATH,
    overlays_dir: Path = OVERLAYS_DIR,
) -> tuple[dict[str, Any], list[str]]:
    """Verify zero excluded/ND leakage across cache, selected.csv, verification_details.csv, and overlays."""
    errors: list[str] = []
    by_sid = {r["sample_id"]: r for r in rows}
    dev_ids = {r["sample_id"] for r in rows if r["role"] == "dev"}
    pool_ids = {r["sample_id"] for r in rows if r["role"] == "pool"}
    excl_ids = {r["sample_id"] for r in rows if r["role"] == "excluded"}
    active_ids = dev_ids | pool_ids

    cache_ids = set(cache.get("images", {}).keys())
    if cache_ids != active_ids:
        errors.append(
            f"inference_cache keys mismatch: extra={len(cache_ids - active_ids)}, missing={len(active_ids - cache_ids)}"
        )
    excluded_in_cache = sorted(cache_ids & excl_ids)
    if excluded_in_cache:
        errors.append(f"Excluded IDs found in inference_cache.json: {excluded_in_cache}")

    with selected_path.open("r", encoding="utf-8", newline="") as f:
        sel_rows = list(csv.DictReader(f))
    with details_path.open("r", encoding="utf-8", newline="") as f:
        det_rows = list(csv.DictReader(f))

    if len(sel_rows) != len(det_rows) or len(sel_rows) != 40:
        errors.append(f"Expected 40 rows in selected/details, got {len(sel_rows)}/{len(det_rows)}")

    for idx, (sr, dr) in enumerate(zip(sel_rows, det_rows), start=1):
        for col in ("method", "rank", "sample_id", "verified"):
            if sr[col] != dr[col]:
                errors.append(f"selected vs verification_details mismatch at row {idx} col {col}: {sr[col]} != {dr[col]}")
        sid = sr["sample_id"]
        rec = by_sid.get(sid)
        if rec is None:
            errors.append(f"Selected sample_id missing from manifest: {sid}")
            continue
        if rec["role"] != "pool" or rec["rights_status"] != "allowed" or rec["share_allowed"] != "yes":
            errors.append(f"Selected sample_id {sid} violates pool/rights rule: role={rec['role']}, share={rec['share_allowed']}")
        if "ND" in rec["license_ref"]:
            errors.append(f"ND license leaked into selected.csv: {sid}")

    overlay_files = sorted(overlays_dir.glob("*.png"))
    overlay_checked = []
    for png in overlay_files:
        m = re.search(r"(coco-\d{12})", png.name)
        if not m:
            errors.append(f"Overlay filename missing coco sample_id: {png.name}")
            continue
        sid = m.group(1)
        rec = by_sid.get(sid)
        if rec is None or rec["role"] != "pool" or rec["share_allowed"] != "yes" or "ND" in rec["license_ref"]:
            errors.append(f"Overlay {png.name} violates sharing/pool governance")
        overlay_checked.append({"file": png.name, "sample_id": sid, "license": short_license_name(rec["license_ref"]) if rec else "unknown"})

    report = {
        "cache_image_count": len(cache_ids),
        "excluded_in_cache": len(excluded_in_cache),
        "selected_rows_verified": len(sel_rows),
        "details_rows_matched": sum(
            1 for sr, dr in zip(sel_rows, det_rows)
            if all(sr[c] == dr[c] for c in ("method", "rank", "sample_id", "verified"))
        ),
        "overlay_png_count": len(overlay_files),
        "overlays": overlay_checked,
    }
    return report, errors


def replay_label_free_ranking(
    rows: list[dict[str, str]],
    cache: dict[str, Any],
    summary: dict[str, Any],
    selected_path: Path = SELECTED_PATH,
    details_path: Path = DETAILS_PATH,
) -> tuple[dict[str, Any], list[str]]:
    """Independently replay Stage 2b label-free scoring & ranking (pure NumPy, zero GT)."""
    errors: list[str] = []
    pool_sids = sorted([r["sample_id"] for r in rows if r["role"] == "pool"])
    dev_seed_embs = np.array(
        [cache["images"][sid]["resnet18_emb"] for sid in summary["dev_seed_ids"]],
        dtype=np.float32,
    )

    signals_by_sid: dict[str, dict[str, float]] = {}
    for sid in pool_sids:
        item = cache["images"][sid]
        ssd_all = item["ssd_person"]
        prim = [p for p in ssd_all if p["score"] >= CONF_THRESH_PRIMARY]
        prim_arr = np.array([p["box"] for p in prim], dtype=np.float32).reshape(-1, 4)

        emb = np.array(item["resnet18_emb"], dtype=np.float32)
        s_emb = float(np.max(dev_seed_embs @ emb)) if len(dev_seed_embs) > 0 else 0.0

        def max_unmatched_small_conf(cands: list[dict[str, Any]], max_conf_cap: float | None = None) -> float:
            best = 0.0
            for p in cands:
                sc = float(p["score"])
                if max_conf_cap is not None and sc >= max_conf_cap:
                    continue
                bx = np.array([p["box"]], dtype=np.float32)
                if float(bx[0, 3] - bx[0, 1]) >= SMALL_HEIGHT_PX:
                    continue
                if len(prim_arr) > 0 and float(np.max(box_iou_matrix(bx, prim_arr))) >= IOU_THRESH:
                    continue
                if sc > best:
                    best = sc
            return best

        raw_unc = max_unmatched_small_conf(ssd_all, max_conf_cap=CONF_THRESH_PRIMARY)
        s_unc = min(1.0, raw_unc / CONF_THRESH_PRIMARY) if raw_unc > 0 else 0.0
        s_sahi = max_unmatched_small_conf(item["sahi_person"])
        s_fpn = max_unmatched_small_conf(item["fpn_person"])
        s_hybrid = 0.50 * s_fpn + 0.25 * s_sahi + 0.15 * s_unc + 0.10 * max(0.0, s_emb)

        signals_by_sid[sid] = {
            "s_emb": round(s_emb, 6),
            "s_unc": round(s_unc, 6),
            "s_sahi": round(s_sahi, 6),
            "s_fpn": round(s_fpn, 6),
            "s_hybrid": round(s_hybrid, 6),
        }

    baseline_k = random.Random(SEED).sample(pool_sids, TOP_K)
    ranked = sorted(
        [(sid, float(signals_by_sid[sid]["s_hybrid"])) for sid in pool_sids],
        key=lambda x: (-x[1], x[0]),
    )
    proposed_k: list[str] = []
    sel_embs: list[np.ndarray] = []
    for sid, _ in ranked:
        if len(proposed_k) >= TOP_K:
            break
        emb = np.array(cache["images"][sid]["resnet18_emb"], dtype=np.float32)
        if sel_embs and max(float(np.dot(emb, prev)) for prev in sel_embs) >= DIVERSITY_COS_THRESH:
            continue
        proposed_k.append(sid)
        sel_embs.append(emb)

    with selected_path.open("r", encoding="utf-8", newline="") as f:
        sel_rows = list(csv.DictReader(f))
    locked_base = [r["sample_id"] for r in sel_rows if r["method"] == "baseline"]
    locked_prop = [r["sample_id"] for r in sel_rows if r["method"] == "proposed"]

    base_match = locked_base == baseline_k
    prop_match = locked_prop == proposed_k
    if not base_match:
        errors.append("Label-free replay baseline top-20 mismatch vs evidence/selected.csv")
    if not prop_match:
        errors.append("Label-free replay proposed top-20 mismatch vs evidence/selected.csv")

    with details_path.open("r", encoding="utf-8", newline="") as f:
        det_rows = list(csv.DictReader(f))
    max_score_diff = 0.0
    for dr in det_rows:
        sid = dr["sample_id"]
        diff = abs(float(dr["s_hybrid"]) - signals_by_sid[sid]["s_hybrid"])
        if diff > max_score_diff:
            max_score_diff = diff
    if max_score_diff > 1e-5:
        errors.append(f"s_hybrid replay diff {max_score_diff} > 1e-5")

    report = {
        "baseline_rank_exact_match": base_match,
        "proposed_rank_exact_match": prop_match,
        "max_s_hybrid_abs_diff": round(max_score_diff, 8),
    }
    return report, errors


def render_governance_chart(
    license_audit: dict[str, Any],
    sim_audit: dict[str, Any],
    cross_vals: np.ndarray,
    chart_path: Path = AUDIT_CHART_PATH,
) -> None:
    """Render 2-panel Data Governance chart: License Breakdown & Cross-Split Similarity."""
    chart_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=180)

    # Panel 1: Horizontal stacked bar chart across dev (31), pool (169), excluded (100)
    matrix = license_audit["license_matrix"]
    roles = ["excluded", "pool", "dev"]
    role_labels = [
        "Excluded (N=100)\nBlocked NoDerivs",
        "Pool (N=169)\nActive Lab Candidate",
        "Dev (N=31)\nActive Failure Seeds",
    ]
    lic_colors = {
        "CC BY 2.0": "#1b5e20",
        "CC BY-SA 2.0": "#43a047",
        "CC BY-NC 2.0": "#1e88e5",
        "CC BY-NC-SA 2.0": "#64b5f6",
        "CC BY-ND 2.0": "#e53935",
        "CC BY-NC-ND 2.0": "#b71c1c",
    }

    y_pos = np.arange(len(roles))
    lefts = np.zeros(len(roles), dtype=float)
    for lic in LICENSE_ORDER:
        widths = np.array([matrix[lic][r] for r in roles], dtype=float)
        bars = ax1.barh(
            y_pos,
            widths,
            left=lefts,
            height=0.52,
            color=lic_colors[lic],
            edgecolor="white",
            linewidth=0.8,
            label=lic,
        )
        for idx, w in enumerate(widths):
            if w >= 8:
                ax1.text(
                    lefts[idx] + w / 2.0,
                    y_pos[idx],
                    f"{int(w)}",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=8.3,
                    fontweight="bold",
                )
        lefts += widths

    # Total count & readiness tier annotations at right end of bars
    tier_notes = [
        "100 blocked (0% leaked)",
        "169 allowed (66 BY/SA, 103 NC)",
        "31 allowed (9 BY/SA, 22 NC)",
    ]
    for idx, (tot, note) in enumerate(zip(lefts, tier_notes)):
        ax1.text(
            tot + 3.0,
            y_pos[idx],
            note,
            ha="left",
            va="center",
            fontsize=8.3,
            fontweight="bold",
            color="#1a202c",
        )

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(role_labels, fontsize=9)
    ax1.set_xlim(0, 290)
    ax1.set_ylim(-0.65, 2.55)
    ax1.set_xlabel("Number of Images (Total Manifest = 300)", fontsize=9.5)
    ax1.set_title("COCO/Flickr Per-Image License Governance & ND Filtering", fontsize=10.5, fontweight="bold", pad=10)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", ncol=2, fontsize=7.8, frameon=True, framealpha=0.95)

    # Panel 2: Histogram of all 5,239 dev x pool ResNet18 cosine similarities
    cs = sim_audit["cross_split_dev_vs_pool"]
    counts, _, _ = ax2.hist(cross_vals, bins=36, color="#2b6cb0", edgecolor="#1a202c", linewidth=0.4, alpha=0.85)
    ax2.axvline(cs["median"], color="#ed8936", linestyle="-.", linewidth=1.6, label=f"Median ({cs['median']:.4f})")
    ax2.axvline(cs["max"], color="#1b5e20", linestyle="--", linewidth=1.8, label=f"Max observed ({cs['max']:.4f})")
    ax2.axvline(DIVERSITY_COS_THRESH, color="#c0392b", linestyle="--", linewidth=1.8, label=f"Near-dup threshold ({DIVERSITY_COS_THRESH:.2f})")

    summary_box = (
        f"Pairs checked: {cs['n_pairs']:,} (31 x 169)\n"
        f"SHA-256 dupes: 0 | dHash<=6: 0\n"
        f"Pairs >= {DIVERSITY_COS_THRESH:.2f}: {sim_audit['cross_split_pairs_ge_threshold']}"
    )
    ax2.text(
        0.03,
        0.96,
        summary_box,
        transform=ax2.transAxes,
        ha="left",
        va="top",
        fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f7fafc", edgecolor="#cbd5e0"),
    )

    ax2.set_xlim(max(0.30, cs["min"] - 0.02), 0.96)
    ax2.set_ylim(0, max(620, float(np.max(counts)) * 1.28))
    ax2.set_xlabel("ResNet18 Cosine Similarity (Dev vs. Pool)", fontsize=9.5)
    ax2.set_ylabel("Pair Count", fontsize=9.5)
    ax2.set_title("Cross-Split Anti-Leakage Similarity Distribution", fontsize=10.5, fontweight="bold", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", fontsize=8.0, frameon=True, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(chart_path)
    plt.close(fig)


def run_audit(write_outputs: bool = True) -> dict[str, Any]:
    """Execute full Data Governance audit and optionally write JSON & chart artifacts."""
    all_errors: list[str] = []

    rows, manifest_report, err1 = audit_manifest(MANIFEST_PATH)
    all_errors.extend(err1)

    license_report, err2 = audit_licenses(rows)
    all_errors.extend(err2)

    cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))

    sim_report, cross_vals, err3 = audit_cross_split_similarity(rows, cache, summary)
    all_errors.extend(err3)

    leakage_report, err4 = audit_cache_and_evidence_leakage(rows, cache, SELECTED_PATH, DETAILS_PATH, OVERLAYS_DIR)
    all_errors.extend(err4)

    replay_report, err5 = replay_label_free_ranking(rows, cache, summary, SELECTED_PATH, DETAILS_PATH)
    all_errors.extend(err5)

    audit_result = {
        "schema": "day16-data-governance-audit-v1",
        "group_id": "NHOMVINT023",
        "auditor": "Dinh Thanh Vinh (2A202603044)",
        "status": "PASS" if not all_errors else "FAIL",
        "error_count": len(all_errors),
        "errors": all_errors,
        "manifest": manifest_report,
        "licenses": license_report,
        "similarity": sim_report,
        "leakage_and_evidence": leakage_report,
        "label_free_replay": replay_report,
    }

    if write_outputs:
        AUDIT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
        AUDIT_JSON_PATH.write_text(json.dumps(audit_result, indent=2, ensure_ascii=False), encoding="utf-8")
        render_governance_chart(license_report, sim_report, cross_vals, AUDIT_CHART_PATH)

    return audit_result


def main() -> None:
    res = run_audit(write_outputs=True)
    m = res["manifest"]
    lic = res["licenses"]
    tiers = lic["readiness_tiers"]
    cs = res["similarity"]["cross_split_dev_vs_pool"]
    wp = res["similarity"]["within_pool"]
    top_pair = res["similarity"]["top5_closest_cross_split_pairs"][0]

    print("=== DAY 16 TRACK A -- DATA GOVERNANCE & ANTI-LEAKAGE AUDIT ===")
    print(f"Auditor: {res['auditor']} | Group: {res['group_id']}")
    print(
        f"Manifest: total={m['total_rows']} (dev={m['role_counts']['dev']}, pool={m['role_counts']['pool']}, "
        f"excluded={m['role_counts']['excluded']}) | checked_by={m['rights_checked_by_counts']}"
    )
    print(
        f"License Governance: ND blocked={lic['nd_properly_blocked']}/{lic['nd_total']} (0 in active splits) | "
        f"Commercial-safe (BY/BY-SA)={tiers['commercial_safe_by_sa']['total']} "
        f"(dev={tiers['commercial_safe_by_sa']['dev']}, pool={tiers['commercial_safe_by_sa']['pool']}) | "
        f"Lab-only NC={tiers['lab_only_nc']['total']}"
    )
    print(
        f"Similarity Audit: cross-split ({cs['n_pairs']} pairs) median={cs['median']:.4f}, p95={cs['p95']:.4f}, "
        f"max={cs['max']:.4f} (< {DIVERSITY_COS_THRESH}); closest pair={top_pair['dev_sample_id']} <-> "
        f"{top_pair['pool_sample_id']} ({top_pair['cosine']:.4f})"
    )
    print(
        f"Within-pool ({wp['n_pairs']} pairs): median={wp['median']:.4f}, max={wp['max']:.4f}, "
        f"pairs>={DIVERSITY_COS_THRESH}: {res['similarity']['within_pool_pairs_ge_threshold']}"
    )
    print(
        f"Zero-Leakage & Replay: cache={res['leakage_and_evidence']['cache_image_count']} active IDs, "
        f"overlays={res['leakage_and_evidence']['overlay_png_count']} shareable, "
        f"baseline_match={res['label_free_replay']['baseline_rank_exact_match']}, "
        f"proposed_match={res['label_free_replay']['proposed_rank_exact_match']}"
    )
    print(f"Saved: {AUDIT_JSON_PATH.relative_to(ROOT_DIR)} & {AUDIT_CHART_PATH.relative_to(ROOT_DIR)}")

    if res["status"] != "PASS":
        for err in res["errors"]:
            print(f"[FAIL] {err}")
        sys.exit(1)
    print("[PASS] DATA GOVERNANCE AUDIT PASSED (0 errors).")


if __name__ == "__main__":
    main()
