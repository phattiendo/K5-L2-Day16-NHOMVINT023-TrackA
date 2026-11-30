#!/usr/bin/env python3
"""Automated submission validator for Day 16 Track A.

Checks:
1. submission.json schema, group_id, track, status, and required protocol keys.
2. data_manifest.csv exact 16-column header, 300 unique sample_ids, SHA-256 format,
   no ND/blocked licenses in dev/pool, zero dev/pool overlap, zero exact duplicates.
3. evidence/selected.csv exact 5-column header, K baseline + K proposed rows,
   contiguous ranks 1..K, lowercase true/false, sample_id in role=pool & rights_status=allowed,
   consistent verified status across overlapping sample_ids, and existing reference paths.
4. outputs/summary.json consistency against evidence/selected.csv.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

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

EXPECTED_SELECTED_COLS = ["method", "rank", "sample_id", "verified", "reference"]


def fail(msg: str) -> None:
    print(f"[FAIL] {msg}")
    sys.exit(1)


def main() -> None:
    errors: list[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            errors.append(msg)

    # 1. Validate submission.json
    sub_path = ROOT_DIR / "submission.json"
    check(sub_path.exists(), "Missing submission.json")
    sub = json.loads(sub_path.read_text(encoding="utf-8"))
    check(sub.get("schema") == "day16-codex-v1", f"Invalid schema: {sub.get('schema')}")
    check(bool(sub.get("group_id")), "Empty group_id in submission.json")
    check(sub.get("track") == "A", f"Track must be 'A', got {sub.get('track')}")
    check(sub.get("status") in ("completed", "partial"), f"Invalid status: {sub.get('status')}")

    proto = sub.get("protocol", {})
    for key in ["pool", "evaluation_unit", "baseline", "proposed", "split_rule", "verification_rule", "k", "target_failure"]:
        check(key in proto and proto[key] not in (None, ""), f"Missing/empty protocol.{key}")
    k_val = proto.get("k")
    check(isinstance(k_val, int) and k_val > 0, f"protocol.k must be positive int, got {k_val}")

    # 2. Validate data_manifest.csv
    man_path = ROOT_DIR / "data_manifest.csv"
    check(man_path.exists(), "Missing data_manifest.csv")
    with man_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        check(reader.fieldnames == EXPECTED_MANIFEST_COLS, f"Manifest header mismatch: {reader.fieldnames}")
        manifest_rows = list(reader)

    check(len(manifest_rows) == 300, f"Expected 300 manifest rows, got {len(manifest_rows)}")
    by_sid: dict[str, dict[str, str]] = {}
    active_shas: dict[str, str] = {}
    role_counts = {"dev": 0, "pool": 0, "excluded": 0}
    for row in manifest_rows:
        sid = row["sample_id"]
        check(sid not in by_sid, f"Duplicate sample_id in manifest: {sid}")
        by_sid[sid] = row
        role = row["role"]
        check(role in ("train", "dev", "pool", "test", "excluded"), f"Invalid role {role} for {sid}")
        if role in role_counts:
            role_counts[role] += 1
        check(len(row["checksum"]) == 64, f"Invalid SHA-256 length for {sid}")
        if role in ("dev", "pool"):
            check(row["rights_status"] == "allowed", f"Active row {sid} must have rights_status=allowed")
            check(row["share_allowed"] == "yes", f"Active row {sid} must have share_allowed=yes")
            check("ND" not in row["license_ref"] and "NoDerivs" not in row["license_ref"], f"ND license leaked into active role for {sid}: {row['license_ref']}")
            sha = row["checksum"]
            check(sha not in active_shas, f"Duplicate SHA-256 across active images: {sid} vs {active_shas.get(sha)}")
            active_shas[sha] = sid
        elif role == "excluded":
            check(row["rights_status"] == "blocked", f"Excluded ND row {sid} must be blocked")
            check(row["share_allowed"] == "no", f"Excluded ND row {sid} must have share_allowed=no")

    # 3. Validate evidence/selected.csv
    sel_path = ROOT_DIR / "evidence" / "selected.csv"
    check(sel_path.exists(), "Missing evidence/selected.csv")
    with sel_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        check(reader.fieldnames == EXPECTED_SELECTED_COLS, f"selected.csv header mismatch: {reader.fieldnames}")
        sel_rows = list(reader)

    by_method: dict[str, list[dict[str, str]]] = {"baseline": [], "proposed": []}
    seen_verified: dict[str, str] = {}
    for row in sel_rows:
        m = row["method"]
        check(m in ("baseline", "proposed"), f"Unexpected method in selected.csv: {m}")
        if m in by_method:
            by_method[m].append(row)
        sid = row["sample_id"]
        check(sid in by_sid, f"selected sample_id {sid} missing from data_manifest.csv")
        if sid in by_sid:
            check(by_sid[sid]["role"] == "pool", f"selected sample_id {sid} role={by_sid[sid]['role']}, must be pool")
            check(by_sid[sid]["rights_status"] == "allowed", f"selected sample_id {sid} rights_status!=allowed")
        ver = row["verified"]
        check(ver in ("true", "false"), f"verified must be lowercase true/false, got {ver}")
        if sid in seen_verified:
            check(seen_verified[sid] == ver, f"Inconsistent verified flag for overlapping sample {sid}")
        seen_verified[sid] = ver
        ref_path = ROOT_DIR / row["reference"]
        check(ref_path.exists(), f"Missing reference file: {row['reference']}")

    for m in ("baseline", "proposed"):
        rows = by_method[m]
        check(len(rows) == k_val, f"Method {m} has {len(rows)} rows, expected {k_val}")
        ranks = [int(r["rank"]) for r in rows]
        check(ranks == list(range(1, k_val + 1)), f"Method {m} ranks must be 1..{k_val}, got {ranks}")
        sids = [r["sample_id"] for r in rows]
        check(len(set(sids)) == len(sids), f"Duplicate sample_id within method {m}")

    # 4. Validate bonus evidence files & overlays exist
    for rel in [
        "evidence/verification_details.csv",
        "evidence/ablation_methods.csv",
        "evidence/multi_seed_baseline.csv",
        "evidence/dev_slice_metrics.csv",
        "evidence/charts/dev_error_analysis.png",
        "evidence/charts/method_comparison.png",
        "outputs/summary.json",
    ]:
        check((ROOT_DIR / rel).exists(), f"Missing expected artifact: {rel}")

    overlays = list((ROOT_DIR / "evidence" / "overlays").glob("*.png"))
    check(len(overlays) >= 6, f"Expected >= 6 overlay PNGs, found {len(overlays)}")

    # Cross-check summary.json counts against selected.csv
    sum_path = ROOT_DIR / "outputs" / "summary.json"
    if sum_path.exists():
        summary = json.loads(sum_path.read_text(encoding="utf-8"))
        base_hits = sum(1 for r in by_method["baseline"] if r["verified"] == "true")
        prop_hits = sum(1 for r in by_method["proposed"] if r["verified"] == "true")
        check(summary["primary_k20"]["baseline_hits"] == base_hits, "summary baseline_hits mismatch")
        check(summary["primary_k20"]["proposed_hits"] == prop_hits, "summary proposed_hits mismatch")

    if errors:
        for e in errors:
            print(f"[FAIL] {e}")
        sys.exit(1)

    print(
        f"[PASS] ALL CHECKS PASSED: manifest={len(manifest_rows)} "
        f"(dev={role_counts['dev']}, pool={role_counts['pool']}, excluded={role_counts['excluded']}), "
        f"selected=({len(by_method['baseline'])} baseline + {len(by_method['proposed'])} proposed), "
        f"overlays={len(overlays)}"
    )


if __name__ == "__main__":
    main()
