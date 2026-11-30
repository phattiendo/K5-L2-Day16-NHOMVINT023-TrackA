#!/usr/bin/env python3
"""Independent Ablation, 100-Seed & Statistical Validation for Day 16 Track A.

Pure Python standard library for all core statistical and label-free replay
audits (runs anywhere without third-party dependencies when ``--no-plot`` is
passed). Matplotlib is lazily imported only when rendering the 2-panel chart.

Checks & outputs:
1. Label-free replay of all 10 ranking methods (M1..M4, 5 ablations, proposed)
   plus baseline (seed=16) directly from outputs/inference_cache.json and
   dev_seed_ids (zero ground-truth access during scoring).
2. Within-pool ResNet18 cosine audit (14,196 pairs) verifying why
   diversity_skipped == 0 across all methods on this 169-image COCO pool.
3. Pairwise Spearman rank correlations and Top-20 Jaccard overlaps.
4. Cross-check of evidence/ablation_methods.csv vs outputs/summary.json and
   marginal contribution deltas (proposed - Ablation_no_X).
5. Verification of all 100 seeds in evidence/multi_seed_baseline.csv, exact
   hypergeometric p-values, 95% Wilson confidence intervals, and Fisher's exact
   test comparing proposed (18/20) vs baseline (5/20).
6. Exports evidence/ablation_stats_report.json and
   evidence/charts/ablation_stats_analysis.png.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT_DIR / "data_manifest.csv"
CACHE_PATH = ROOT_DIR / "outputs" / "inference_cache.json"
SUMMARY_PATH = ROOT_DIR / "outputs" / "summary.json"
SELECTED_PATH = ROOT_DIR / "evidence" / "selected.csv"
DETAILS_PATH = ROOT_DIR / "evidence" / "verification_details.csv"
ABLATION_PATH = ROOT_DIR / "evidence" / "ablation_methods.csv"
MULTI_SEED_PATH = ROOT_DIR / "evidence" / "multi_seed_baseline.csv"
REPORT_JSON_PATH = ROOT_DIR / "evidence" / "ablation_stats_report.json"
CHART_PATH = ROOT_DIR / "evidence" / "charts" / "ablation_stats_analysis.png"

SEED = 16
TOP_K = 20
CONF_THRESH_PRIMARY = 0.30
IOU_THRESH = 0.50
SMALL_HEIGHT_PX = 64.0
DIVERSITY_COS_THRESH = 0.92
WILSON_Z_95 = 1.959963984540054


def box_iou(a: list[float], b: list[float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def dot_product(v1: list[float], v2: list[float]) -> float:
    return math.fsum(x * y for x, y in zip(v1, v2))


def compute_unlabeled_signals(
    item: dict[str, Any], dev_seed_embs: list[list[float]]
) -> dict[str, float]:
    """Recompute all label-free signals identically to src/run_poc.py."""
    ssd_all = item["ssd_person"]
    prim_boxes = [p["box"] for p in ssd_all if float(p["score"]) >= CONF_THRESH_PRIMARY]

    emb = item["resnet18_emb"]
    s_emb = max((dot_product(se, emb) for se in dev_seed_embs), default=0.0)

    def max_unmatched_small_conf(
        cands: list[dict[str, Any]], max_conf_cap: float | None = None
    ) -> float:
        best = 0.0
        for p in cands:
            sc = float(p["score"])
            if max_conf_cap is not None and sc >= max_conf_cap:
                continue
            bx = p["box"]
            if (float(bx[3]) - float(bx[1])) >= SMALL_HEIGHT_PX:
                continue
            if prim_boxes and max(box_iou(bx, pb) for pb in prim_boxes) >= IOU_THRESH:
                continue
            if sc > best:
                best = sc
        return best

    raw_unc = max_unmatched_small_conf(ssd_all, max_conf_cap=CONF_THRESH_PRIMARY)
    s_unc = min(1.0, raw_unc / CONF_THRESH_PRIMARY) if raw_unc > 0.0 else 0.0
    s_sahi = max_unmatched_small_conf(item["sahi_person"])
    s_fpn = max_unmatched_small_conf(item["fpn_person"])
    s_hybrid = (
        0.50 * s_fpn
        + 0.25 * s_sahi
        + 0.15 * s_unc
        + 0.10 * max(0.0, s_emb)
    )
    return {
        "s_emb": round(s_emb, 6),
        "s_unc": round(s_unc, 6),
        "s_sahi": round(s_sahi, 6),
        "s_fpn": round(s_fpn, 6),
        "s_hybrid": round(s_hybrid, 6),
    }


def average_ranks(values: list[float]) -> list[float]:
    """Return 1-based average ranks (descending order) with proper tie handling."""
    n = len(values)
    indexed = sorted(enumerate(values), key=lambda x: -x[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and indexed[j][1] == indexed[i][1]:
            j += 1
        avg_r = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_r
        i = j
    return ranks


def spearman_corr(xs: list[float], ys: list[float]) -> float:
    """Compute Spearman rank correlation coefficient with tie handling."""
    rx = average_ranks(xs)
    ry = average_ranks(ys)
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    num = math.fsum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den_x = math.sqrt(math.fsum((a - mx) ** 2 for a in rx))
    den_y = math.sqrt(math.fsum((b - my) ** 2 for b in ry))
    if den_x == 0.0 or den_y == 0.0:
        return 0.0
    return num / (den_x * den_y)


def wilson_ci_95(hits: int, n: int, z: float = WILSON_Z_95) -> tuple[float, float]:
    """Compute 95% Wilson score confidence interval (returned in [0, 1])."""
    if n <= 0:
        return 0.0, 0.0
    p = hits / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def hypergeom_pmf(n_pop: int, n_pos: int, k_draw: int, x: int) -> float:
    if x < 0 or x > k_draw or x > n_pos or (k_draw - x) > (n_pop - n_pos):
        return 0.0
    return (math.comb(n_pos, x) * math.comb(n_pop - n_pos, k_draw - x)) / math.comb(
        n_pop, k_draw
    )


def hypergeom_sf_ge(n_pop: int, n_pos: int, k_draw: int, x_min: int) -> float:
    """Exact one-sided hypergeometric p-value P(X >= x_min)."""
    hi = min(k_draw, n_pos)
    return sum(hypergeom_pmf(n_pop, n_pos, k_draw, x) for x in range(x_min, hi + 1))


def fisher_exact_greater_2x2(a: int, b: int, c: int, d: int) -> float:
    """Exact one-sided Fisher test P(A >= a) for 2x2 table [[a, b], [c, d]]."""
    row1 = a + b
    col1 = a + c
    total = row1 + c + d
    return hypergeom_sf_ge(total, col1, row1, a)


def replay_all_methods(
    manifest_rows: list[dict[str, str]],
    cache: dict[str, Any],
    summary: dict[str, Any],
    selected_rows: list[dict[str, str]],
    detail_rows: list[dict[str, str]],
) -> tuple[dict[str, Any], dict[str, list[str]], list[str]]:
    """Replay all 10 label-free methods + baseline and verify diversity & locks."""
    errors: list[str] = []
    pool_sids = sorted(r["sample_id"] for r in manifest_rows if r["role"] == "pool")
    if len(pool_sids) != 169:
        errors.append(f"Expected 169 pool images, got {len(pool_sids)}")

    dev_seed_ids = summary["dev_seed_ids"]
    dev_seed_embs = [cache["images"][sid]["resnet18_emb"] for sid in dev_seed_ids]

    signals_by_sid = {
        sid: compute_unlabeled_signals(cache["images"][sid], dev_seed_embs)
        for sid in pool_sids
    }

    # Within-pool pairwise ResNet18 cosine audit (169 * 168 / 2 = 14,196 pairs)
    pool_embs = {sid: cache["images"][sid]["resnet18_emb"] for sid in pool_sids}
    max_within_pool_cos = -1.0
    within_pool_ge_thresh = 0
    for i in range(len(pool_sids)):
        ei = pool_embs[pool_sids[i]]
        for j in range(i + 1, len(pool_sids)):
            c = dot_product(ei, pool_embs[pool_sids[j]])
            if c > max_within_pool_cos:
                max_within_pool_cos = c
            if c >= DIVERSITY_COS_THRESH:
                within_pool_ge_thresh += 1

    method_specs = [
        ("M1_resnet18_emb_sim", lambda s: s["s_emb"], False),
        ("M2_low_conf_small", lambda s: s["s_unc"], False),
        ("M3_sahi_tiled", lambda s: s["s_sahi"], False),
        ("M4_fpn_disagreement", lambda s: s["s_fpn"], False),
        (
            "Ablation_no_FPN",
            lambda s: 0.25 * s["s_sahi"] + 0.15 * s["s_unc"] + 0.10 * max(0.0, s["s_emb"]),
            True,
        ),
        (
            "Ablation_no_SAHI",
            lambda s: 0.50 * s["s_fpn"] + 0.15 * s["s_unc"] + 0.10 * max(0.0, s["s_emb"]),
            True,
        ),
        (
            "Ablation_no_Unc",
            lambda s: 0.50 * s["s_fpn"] + 0.25 * s["s_sahi"] + 0.10 * max(0.0, s["s_emb"]),
            True,
        ),
        (
            "Ablation_no_Emb",
            lambda s: 0.50 * s["s_fpn"] + 0.25 * s["s_sahi"] + 0.15 * s["s_unc"],
            True,
        ),
        ("Ablation_no_Div", lambda s: s["s_hybrid"], False),
        ("proposed", lambda s: s["s_hybrid"], True),
    ]

    full_scores: dict[str, list[float]] = {}
    top20_by_method: dict[str, list[str]] = {}
    top30_by_method: dict[str, list[str]] = {}
    diversity_skipped_counts: dict[str, int] = {}

    for m_id, fn, use_div in method_specs:
        full_scores[m_id] = [float(fn(signals_by_sid[sid])) for sid in pool_sids]
        pairs = sorted(
            [(sid, float(fn(signals_by_sid[sid]))) for sid in pool_sids],
            key=lambda x: (-x[1], x[0]),
        )
        selected: list[str] = []
        skipped = 0
        for sid, _ in pairs:
            if len(selected) >= 30:
                break
            if use_div and selected:
                emb = pool_embs[sid]
                if any(dot_product(emb, pool_embs[prev]) >= DIVERSITY_COS_THRESH for prev in selected):
                    skipped += 1
                    continue
            selected.append(sid)
        if len(selected) < 30:
            for sid, _ in pairs:
                if sid not in selected:
                    selected.append(sid)
                    if len(selected) >= 30:
                        break
        top30_by_method[m_id] = selected
        top20_by_method[m_id] = selected[:TOP_K]
        diversity_skipped_counts[m_id] = skipped

    baseline_k = random.Random(SEED).sample(pool_sids, TOP_K)
    top20_by_method["baseline_seed16"] = baseline_k

    # Verify exact match with selected.csv and verification_details.csv
    locked_base = [r["sample_id"] for r in selected_rows if r["method"] == "baseline"]
    locked_prop = [r["sample_id"] for r in selected_rows if r["method"] == "proposed"]
    if locked_base != baseline_k:
        errors.append("Replayed baseline_seed16 top-20 does not match evidence/selected.csv")
    if locked_prop != top20_by_method["proposed"]:
        errors.append("Replayed proposed top-20 does not match evidence/selected.csv")

    max_sig_diff = 0.0
    for dr in detail_rows:
        sid = dr["sample_id"]
        sig = signals_by_sid[sid]
        for key in ("s_hybrid", "s_fpn", "s_sahi", "s_unc", "s_emb"):
            diff = abs(float(dr[key]) - sig[key])
            if diff > max_sig_diff:
                max_sig_diff = diff
    if max_sig_diff > 1e-5:
        errors.append(f"Signal replay diff {max_sig_diff} exceeds 1e-5 vs verification_details.csv")

    # Verify proposed top-20 max pairwise cosine
    prop20 = top20_by_method["proposed"]
    max_prop20_cos = max(
        dot_product(pool_embs[prop20[i]], pool_embs[prop20[j]])
        for i in range(len(prop20))
        for j in range(i + 1, len(prop20))
    )
    if any(v != 0 for v in diversity_skipped_counts.values()):
        errors.append(f"Expected 0 diversity skips on 169-image pool, got {diversity_skipped_counts}")

    # Pairwise Spearman rank correlation among core signals & proposed
    corr_methods = [
        "M1_resnet18_emb_sim",
        "M2_low_conf_small",
        "M3_sahi_tiled",
        "M4_fpn_disagreement",
        "proposed",
    ]
    spearman_matrix = {
        m1: {
            m2: round(spearman_corr(full_scores[m1], full_scores[m2]), 4)
            for m2 in corr_methods
        }
        for m1 in corr_methods
    }

    # Top-20 Jaccard overlap matrix
    jacc_methods = [
        "baseline_seed16",
        "M1_resnet18_emb_sim",
        "M2_low_conf_small",
        "M3_sahi_tiled",
        "M4_fpn_disagreement",
        "Ablation_no_FPN",
        "proposed",
    ]
    jaccard_top20 = {}
    for m1 in jacc_methods:
        s1 = set(top20_by_method[m1])
        jaccard_top20[m1] = {}
        for m2 in jacc_methods:
            s2 = set(top20_by_method[m2])
            jaccard_top20[m1][m2] = round(len(s1 & s2) / len(s1 | s2), 4)

    replay_rep = {
        "pool_count": len(pool_sids),
        "within_pool_pairs": len(pool_sids) * (len(pool_sids) - 1) // 2,
        "within_pool_max_cosine": round(max_within_pool_cos, 4),
        "within_pool_pairs_ge_092": within_pool_ge_thresh,
        "proposed_top20_max_cosine": round(max_prop20_cos, 4),
        "baseline_rank_exact_match": locked_base == baseline_k,
        "proposed_rank_exact_match": locked_prop == top20_by_method["proposed"],
        "max_signal_abs_diff": round(max_sig_diff, 8),
        "diversity_skipped_by_method": diversity_skipped_counts,
        "spearman_rank_correlation_pool169": spearman_matrix,
        "top20_jaccard_overlap": jaccard_top20,
    }
    return replay_rep, top20_by_method, errors


def audit_ablation_and_marginals(
    ablation_rows: list[dict[str, str]],
    summary: dict[str, Any],
    detail_rows: list[dict[str, str]],
) -> tuple[dict[str, Any], list[str]]:
    """Cross-verify ablation_methods.csv vs summary.json and compute component marginals."""
    errors: list[str] = []
    expected_ids = [
        "baseline_seed16",
        "M1_resnet18_emb_sim",
        "M2_low_conf_small",
        "M3_sahi_tiled",
        "M4_fpn_disagreement",
        "Ablation_no_FPN",
        "Ablation_no_SAHI",
        "Ablation_no_Unc",
        "Ablation_no_Emb",
        "Ablation_no_Div",
        "proposed",
    ]
    csv_ids = [r["method_id"] for r in ablation_rows]
    if csv_ids != expected_ids:
        errors.append(f"ablation_methods.csv method_ids mismatch: {csv_ids}")

    sum_rows = summary.get("ablation_rows", [])
    if len(sum_rows) != len(ablation_rows):
        errors.append(
            f"ablation_methods.csv rows ({len(ablation_rows)}) != summary.json ({len(sum_rows)})"
        )
    else:
        for cr, sr in zip(ablation_rows, sum_rows):
            if cr["method_id"] != sr["method_id"] or int(cr["hit_at_20"]) != int(sr["hit_at_20"]):
                errors.append(f"Mismatch between CSV and summary.json for {cr['method_id']}")
            if abs(float(cr["pool_ap"]) - float(sr["pool_ap"])) > 1e-6:
                errors.append(f"pool_ap mismatch for {cr['method_id']}")

    by_id = {r["method_id"]: r for r in ablation_rows}
    prop = by_id["proposed"]

    marginal_specs = [
        ("FPN", "Ablation_no_FPN", 0.50),
        ("SAHI", "Ablation_no_SAHI", 0.25),
        ("LowConf", "Ablation_no_Unc", 0.15),
        ("EmbSim", "Ablation_no_Emb", 0.10),
        ("DivGuard", "Ablation_no_Div", None),
    ]
    marginal_contributions = []
    for comp, ab_id, weight in marginal_specs:
        ab = by_id[ab_id]
        marginal_contributions.append(
            {
                "component": comp,
                "ablation_id": ab_id,
                "hybrid_weight": weight,
                "delta_hit_at_10": int(prop["hit_at_10"]) - int(ab["hit_at_10"]),
                "delta_hit_at_15": int(prop["hit_at_15"]) - int(ab["hit_at_15"]),
                "delta_hit_at_20": int(prop["hit_at_20"]) - int(ab["hit_at_20"]),
                "delta_prec_at_20_pp": round(
                    float(prop["prec_at_20_pct"]) - float(ab["prec_at_20_pct"]), 2
                ),
                "delta_hit_at_30": int(prop["hit_at_30"]) - int(ab["hit_at_30"]),
                "delta_prec_at_30_pp": round(
                    float(prop["prec_at_30_pct"]) - float(ab["prec_at_30_pct"]), 2
                ),
                "delta_pool_ap": round(float(prop["pool_ap"]) - float(ab["pool_ap"]), 4),
                "delta_pool_auroc": round(
                    float(prop["pool_auroc"]) - float(ab["pool_auroc"]), 4
                ),
            }
        )

    # Signal separation inside verification_details.csv
    sig_keys = ("s_fpn", "s_sahi", "s_unc", "s_emb", "s_hybrid")
    signal_separation: dict[str, Any] = {}
    for m in ("proposed", "baseline"):
        subset = [r for r in detail_rows if r["method"] == m]
        pos = [r for r in subset if r["verified"] == "true"]
        neg = [r for r in subset if r["verified"] == "false"]
        signal_separation[m] = {
            "n_verified_true": len(pos),
            "n_verified_false": len(neg),
            "signals": {
                k: {
                    "true_mean": round(statistics.fmean(float(r[k]) for r in pos), 4) if pos else None,
                    "true_median": round(statistics.median(float(r[k]) for r in pos), 4) if pos else None,
                    "false_mean": round(statistics.fmean(float(r[k]) for r in neg), 4) if neg else None,
                    "false_median": round(statistics.median(float(r[k]) for r in neg), 4) if neg else None,
                }
                for k in sig_keys
            },
        }

    return {
        "method_count": len(ablation_rows),
        "method_ids": csv_ids,
        "marginal_contributions_proposed_minus_ablation": marginal_contributions,
        "verification_details_signal_separation": signal_separation,
    }, errors


def audit_statistics_and_confidence(
    ablation_rows: list[dict[str, str]],
    seed_rows: list[dict[str, str]],
    summary: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    """Verify 100-seed baseline, exact hypergeometric p-values, Wilson CIs, Fisher test."""
    errors: list[str] = []
    if len(seed_rows) != 100:
        errors.append(f"Expected 100 multi-seed rows, got {len(seed_rows)}")

    seeds = [int(r["seed"]) for r in seed_rows]
    if seeds != list(range(100)):
        errors.append("Multi-seed rows are not contiguous 0..99")

    hits_list = [int(r["hits"]) for r in seed_rows]
    mean_h = statistics.fmean(hits_list)
    std_h = statistics.pstdev(hits_list)
    med_h = statistics.median(hits_list)
    min_h = min(hits_list)
    max_h = max(hits_list)
    seed16_row = next((r for r in seed_rows if int(r["seed"]) == SEED), None)
    if seed16_row is None or int(seed16_row["hits"]) != summary["primary_k20"]["baseline_hits"]:
        errors.append("Seed=16 hit count mismatch between multi_seed_baseline.csv and summary.json")

    ms_sum = summary["multi_seed_baseline_100"]
    if round(mean_h, 2) != ms_sum["mean_hits"] or round(std_h, 2) != ms_sum["std_hits"]:
        errors.append(
            f"Multi-seed mean/std mismatch: ({mean_h:.2f}, {std_h:.2f}) vs ({ms_sum['mean_hits']}, {ms_sum['std_hits']})"
        )

    n_pool = int(summary["pool_prevalence_lt64"]["total"])
    n_pos = int(summary["pool_prevalence_lt64"]["count"])
    prop_hits = int(summary["primary_k20"]["proposed_hits"])
    base_hits = int(summary["primary_k20"]["baseline_hits"])

    p_mc = sum(1 for h in hits_list if h >= prop_hits) / len(hits_list)
    if round(p_mc, 4) != ms_sum["mc_p_value"]:
        errors.append(f"MC p-value mismatch: {p_mc} vs {ms_sum['mc_p_value']}")

    # Theoretical hypergeometric moments for K=20 draws from N=169 with M=35 positives
    theo_mean = TOP_K * (n_pos / n_pool)
    theo_var = (
        TOP_K
        * (n_pos / n_pool)
        * ((n_pool - n_pos) / n_pool)
        * ((n_pool - TOP_K) / (n_pool - 1))
    )
    theo_std = math.sqrt(theo_var)

    method_stats = []
    for r in ablation_rows:
        h20 = int(r["hit_at_20"])
        ci_lo, ci_hi = wilson_ci_95(h20, TOP_K)
        p_hyp = hypergeom_sf_ge(n_pool, n_pos, TOP_K, h20)
        method_stats.append(
            {
                "method_id": r["method_id"],
                "method_name": r["method_name"],
                "hit_at_20": h20,
                "precision_at_20_pct": round(h20 / TOP_K * 100.0, 2),
                "wilson_95_ci_pct": [round(ci_lo * 100.0, 2), round(ci_hi * 100.0, 2)],
                "hypergeom_p_ge": float(f"{p_hyp:.4e}"),
                "pool_ap": float(r["pool_ap"]),
                "pool_auroc": float(r["pool_auroc"]),
            }
        )

    prop_hyp = hypergeom_sf_ge(n_pool, n_pos, TOP_K, prop_hits)
    if abs(prop_hyp - ms_sum["hypergeom_p_value"]) / ms_sum["hypergeom_p_value"] > 1e-2:
        errors.append(
            f"Hypergeometric p-value mismatch: {prop_hyp:.3e} vs {ms_sum['hypergeom_p_value']}"
        )

    # Fisher's exact test: proposed (18/20) vs baseline_seed16 (5/20)
    fisher_p = fisher_exact_greater_2x2(
        prop_hits, TOP_K - prop_hits, base_hits, TOP_K - base_hits
    )

    # Sensitivity check at h < 32 px
    n_pos_32 = int(summary["pool_prevalence_lt32"]["count"])
    prop_hits_32 = int(summary["sensitivity_lt32_k20"]["proposed_hits"])
    base_hits_32 = int(summary["sensitivity_lt32_k20"]["baseline_hits"])
    hyp_32 = hypergeom_sf_ge(n_pool, n_pos_32, TOP_K, prop_hits_32)
    fisher_32 = fisher_exact_greater_2x2(
        prop_hits_32, TOP_K - prop_hits_32, base_hits_32, TOP_K - base_hits_32
    )

    hist_counts = {str(k): v for k, v in sorted(Counter(hits_list).items())}
    stats_rep = {
        "pool_population": {"N": n_pool, "M_lt64": n_pos, "prevalence_lt64_pct": round(n_pos / n_pool * 100.0, 2)},
        "multi_seed_100": {
            "n_seeds": len(seed_rows),
            "mean_hits": round(mean_h, 2),
            "std_hits": round(std_h, 2),
            "median_hits": round(med_h, 2),
            "min_hits": min_h,
            "max_hits": max_h,
            "seed16_hits": int(seed16_row["hits"]) if seed16_row else None,
            "mc_p_value_ge_18": round(p_mc, 4),
            "histogram_hits": hist_counts,
        },
        "theoretical_hypergeometric": {
            "mean_hits": round(theo_mean, 4),
            "std_hits": round(theo_std, 4),
            "proposed_p_value_ge_18": float(f"{prop_hyp:.4e}"),
        },
        "proposed_vs_baseline_seed16": {
            "fisher_exact_one_sided_p": float(f"{fisher_p:.4e}"),
            "baseline_wilson_95_ci_pct": [round(v * 100.0, 2) for v in wilson_ci_95(base_hits, TOP_K)],
            "proposed_wilson_95_ci_pct": [round(v * 100.0, 2) for v in wilson_ci_95(prop_hits, TOP_K)],
        },
        "sensitivity_lt32_stats": {
            "M_lt32": n_pos_32,
            "baseline_hits": base_hits_32,
            "proposed_hits": prop_hits_32,
            "proposed_hypergeom_p": float(f"{hyp_32:.4e}"),
            "fisher_exact_one_sided_p": float(f"{fisher_32:.4e}"),
        },
        "method_stats_k20": method_stats,
    }
    return stats_rep, errors


def render_analysis_chart(
    seed_rows: list[dict[str, str]],
    stats_rep: dict[str, Any],
    out_path: Path = CHART_PATH,
) -> None:
    """Render 2-panel 180-dpi figure (100-seed/hypergeom + Wilson CI forest plot)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hits_list = [int(r["hits"]) for r in seed_rows]
    n_pool = stats_rep["pool_population"]["N"]
    n_pos = stats_rep["pool_population"]["M_lt64"]
    mean_h = stats_rep["multi_seed_100"]["mean_hits"]
    std_h = stats_rep["multi_seed_100"]["std_hits"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4), dpi=180)

    # Panel 1: 100-seed histogram + Hypergeometric PMF + reference lines
    ks = list(range(0, 21))
    counts = Counter(hits_list)
    emp_probs = [counts.get(k, 0) / len(hits_list) * 100.0 for k in ks]
    hyp_probs = [hypergeom_pmf(n_pool, n_pos, TOP_K, k) * 100.0 for k in ks]

    ax1.bar(
        ks,
        emp_probs,
        width=0.76,
        color="#90cdf4",
        edgecolor="#2b6cb0",
        linewidth=0.7,
        alpha=0.88,
        label="100-seed Random Baseline (empirical %)",
    )
    ax1.plot(
        ks,
        hyp_probs,
        "-o",
        color="#1a365d",
        linewidth=1.8,
        markersize=4.2,
        label=f"Exact Hypergeometric PMF (N={n_pool}, M={n_pos}, K={TOP_K})",
    )

    ref_lines = [
        (5, "#718096", "--", "Baseline seed=16\n(5/20)", 22.8, 0.35, "left"),
        (15, "#d97706", "-.", "Ablation -FPN\n(15/20)", 20.5, -0.35, "right"),
        (18, "#1b5e20", "-", "Proposed\n(18/20, p=8.9e-13)", 15.0, -0.35, "right"),
        (20, "#047857", ":", "M4 FPN\n(20/20)", 9.5, -0.35, "right"),
    ]
    for xv, col, ls, txt, y_pos, dx, ha in ref_lines:
        ax1.axvline(xv, color=col, linestyle=ls, linewidth=1.7)
        ax1.text(
            xv + dx,
            y_pos,
            txt,
            color=col,
            fontsize=7.8,
            fontweight="bold",
            ha=ha,
            va="top",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=col, alpha=0.88),
        )

    ax1.set_xlim(-0.7, 20.7)
    ax1.set_ylim(0, 29.0)
    ax1.set_xticks(range(0, 21, 2))
    ax1.set_xlabel("Verified Small-Person FN Hits out of K = 20", fontsize=9.8)
    ax1.set_ylabel("Probability / Frequency (%)", fontsize=9.8)
    ax1.set_title(
        f"100-Seed Random Distribution vs. Proposed\n(Random mean={mean_h:.2f}±{std_h:.2f}, range [0, 9], MC p=0.0000)",
        fontsize=10.2,
        fontweight="bold",
        pad=10,
    )
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.47, 0.99), fontsize=8.0, frameon=True)

    # Panel 2: Horizontal Precision@20 with 95% Wilson CI + Pool AP
    m_rows = list(reversed(stats_rep["method_stats_k20"]))
    y_pos = list(range(len(m_rows)))
    precs = [r["precision_at_20_pct"] for r in m_rows]
    ci_lows = [r["precision_at_20_pct"] - r["wilson_95_ci_pct"][0] for r in m_rows]
    ci_highs = [r["wilson_95_ci_pct"][1] - r["precision_at_20_pct"] for r in m_rows]
    labels = [r["method_id"] for r in m_rows]

    bar_colors = []
    for r in m_rows:
        mid = r["method_id"]
        if mid == "proposed":
            bar_colors.append("#1b5e20")
        elif mid == "M4_fpn_disagreement":
            bar_colors.append("#2f855a")
        elif mid.startswith("Ablation_"):
            bar_colors.append("#4a90d9")
        elif mid.startswith("M"):
            bar_colors.append("#2b6cb0")
        else:
            bar_colors.append("#718096")

    ax2.barh(
        y_pos,
        precs,
        height=0.62,
        color=bar_colors,
        edgecolor="#1a202c",
        linewidth=0.55,
        alpha=0.88,
        zorder=2,
    )
    ax2.errorbar(
        precs,
        y_pos,
        xerr=[ci_lows, ci_highs],
        fmt="none",
        ecolor="#1a202c",
        elinewidth=1.2,
        capsize=3.0,
        zorder=3,
    )

    for yi, r in zip(y_pos, m_rows):
        hi_x = r["wilson_95_ci_pct"][1]
        ax2.text(
            min(101.5, hi_x + 1.5),
            yi,
            f"{r['hit_at_20']}/20 ({r['precision_at_20_pct']:.0f}%) | AP={r['pool_ap']:.3f}",
            va="center",
            ha="left",
            fontsize=7.6,
            color="#1a202c",
            fontweight="bold" if r["method_id"] in ("proposed", "M4_fpn_disagreement", "baseline_seed16") else "normal",
        )

    ax2.axvline(
        stats_rep["pool_population"]["prevalence_lt64_pct"],
        color="#c0392b",
        linestyle="--",
        linewidth=1.2,
        label=f"Pool prevalence ({stats_rep['pool_population']['prevalence_lt64_pct']:.1f}%)",
    )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=8.4)
    ax2.set_xlim(0, 154)
    ax2.set_xticks([0, 20, 40, 60, 80, 100])
    ax2.set_xlabel("Precision@20 (%) with 95% Wilson CI", fontsize=9.8)
    ax2.set_title(
        "All 11 Methods & Ablations: Precision@20 + 95% Wilson CI",
        fontsize=10.2,
        fontweight="bold",
        pad=10,
    )
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", fontsize=8.0, frameon=True)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def run_audit(write_outputs: bool = True, render_plot: bool = True) -> dict[str, Any]:
    with MANIFEST_PATH.open("r", encoding="utf-8", newline="") as f:
        manifest_rows = list(csv.DictReader(f))
    with SELECTED_PATH.open("r", encoding="utf-8", newline="") as f:
        selected_rows = list(csv.DictReader(f))
    with DETAILS_PATH.open("r", encoding="utf-8", newline="") as f:
        detail_rows = list(csv.DictReader(f))
    with ABLATION_PATH.open("r", encoding="utf-8", newline="") as f:
        ablation_rows = list(csv.DictReader(f))
    with MULTI_SEED_PATH.open("r", encoding="utf-8", newline="") as f:
        seed_rows = list(csv.DictReader(f))

    cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))

    replay_rep, _, replay_errs = replay_all_methods(
        manifest_rows, cache, summary, selected_rows, detail_rows
    )
    ablation_rep, ablation_errs = audit_ablation_and_marginals(
        ablation_rows, summary, detail_rows
    )
    stats_rep, stats_errs = audit_statistics_and_confidence(
        ablation_rows, seed_rows, summary
    )

    all_errors = replay_errs + ablation_errs + stats_errs
    report = {
        "schema": "day16-trackA-ablation-stats-v1",
        "owner": "Nguyen Khanh Tung (2A202603144)",
        "status": "PASS" if not all_errors else "FAIL",
        "errors": all_errors,
        "label_free_replay": replay_rep,
        "ablation_audit": ablation_rep,
        "statistical_validation": stats_rep,
    }

    if write_outputs:
        REPORT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_JSON_PATH.write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        if render_plot:
            render_analysis_chart(seed_rows, stats_rep, CHART_PATH)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Day 16 Track A Ablation & Statistical Validation"
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Run pure-stdlib verification without importing matplotlib.",
    )
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="Validate in-memory without writing JSON/PNG files.",
    )
    args = parser.parse_args()

    report = run_audit(write_outputs=not args.no_write, render_plot=not args.no_plot)
    errs = report["errors"]
    replay = report["label_free_replay"]
    stats = report["statistical_validation"]
    p_vs_b = stats["proposed_vs_baseline_seed16"]

    print("=== DAY 16 TRACK A — ABLATION & STATISTICAL VALIDATION ===")
    print(
        f"Label-free replay (10 methods, zero GT): baseline_match={replay['baseline_rank_exact_match']}, "
        f"proposed_match={replay['proposed_rank_exact_match']}, max_signal_diff={replay['max_signal_abs_diff']}"
    )
    print(
        f"Within-pool cosine ({replay['within_pool_pairs']} pairs): max={replay['within_pool_max_cosine']}, "
        f"pairs>=0.92={replay['within_pool_pairs_ge_092']}, proposed_top20_max={replay['proposed_top20_max_cosine']} "
        f"(diversity_skipped=0 across all methods)"
    )
    ms = stats["multi_seed_100"]
    print(
        f"100-seed baseline (seed=0..99): mean={ms['mean_hits']:.2f}+/-{ms['std_hits']:.2f}, "
        f"median={ms['median_hits']:.1f}, range=[{ms['min_hits']}, {ms['max_hits']}], MC p={ms['mc_p_value_ge_18']:.4f}"
    )
    print(
        f"Wilson 95% CI @ K=20: Baseline={p_vs_b['baseline_wilson_95_ci_pct']}%, "
        f"Proposed={p_vs_b['proposed_wilson_95_ci_pct']}% | "
        f"Fisher exact p={p_vs_b['fisher_exact_one_sided_p']:.3e} | "
        f"Hypergeom p={stats['theoretical_hypergeometric']['proposed_p_value_ge_18']:.3e}"
    )
    if errs:
        for e in errs:
            print(f"[FAIL] {e}")
        sys.exit(1)

    print("[PASS] ABLATION & STATISTICAL ANALYSIS PASSED (0 errors).")


if __name__ == "__main__":
    main()
