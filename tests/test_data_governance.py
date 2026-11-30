#!/usr/bin/env python3
"""Automated unit tests for Day 16 Track A Data Governance & Anti-Leakage checks."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src import audit_data_governance as adg  # noqa: E402


class TestDataGovernanceAudit(unittest.TestCase):
    """Verify manifest integrity, license governance, anti-leakage, and offline replay."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.rows, cls.manifest_rep, cls.manifest_errs = adg.audit_manifest(adg.MANIFEST_PATH)
        cls.lic_rep, cls.lic_errs = adg.audit_licenses(cls.rows)
        cls.cache = json.loads(adg.CACHE_PATH.read_text(encoding="utf-8"))
        cls.summary = json.loads(adg.SUMMARY_PATH.read_text(encoding="utf-8"))
        cls.sim_rep, _, cls.sim_errs = adg.audit_cross_split_similarity(
            cls.rows, cls.cache, cls.summary
        )
        cls.leak_rep, cls.leak_errs = adg.audit_cache_and_evidence_leakage(
            cls.rows, cls.cache, adg.SELECTED_PATH, adg.DETAILS_PATH, adg.OVERLAYS_DIR
        )
        cls.replay_rep, cls.replay_errs = adg.replay_label_free_ranking(
            cls.rows, cls.cache, cls.summary, adg.SELECTED_PATH, adg.DETAILS_PATH
        )

    def test_manifest_counts_schema_and_attribution(self) -> None:
        self.assertEqual(self.manifest_errs, [])
        self.assertEqual(self.manifest_rep["total_rows"], 300)
        self.assertEqual(
            self.manifest_rep["role_counts"],
            {"dev": 31, "pool": 169, "excluded": 100, "active_total": 200},
        )
        self.assertEqual(self.manifest_rep["exact_sha256_duplicates_active"], 0)
        self.assertEqual(self.manifest_rep["exact_sha256_duplicates_all"], 0)
        self.assertEqual(self.manifest_rep["dev_pool_overlap"], 0)
        self.assertEqual(
            self.manifest_rep["rights_checked_by_counts"], {"DinhThanhVinh": 300}
        )

    def test_nd_licenses_blocked_and_zero_in_active_splits(self) -> None:
        self.assertEqual(self.lic_errs, [])
        self.assertEqual(self.lic_rep["nd_total"], 100)
        self.assertEqual(self.lic_rep["nd_properly_blocked"], 100)
        self.assertEqual(self.lic_rep["nd_in_active"], 0)
        matrix = self.lic_rep["license_matrix"]
        self.assertEqual(matrix["CC BY-NC-ND 2.0"]["excluded"], 81)
        self.assertEqual(matrix["CC BY-ND 2.0"]["excluded"], 19)
        self.assertEqual(matrix["CC BY-NC-ND 2.0"]["dev"] + matrix["CC BY-NC-ND 2.0"]["pool"], 0)
        self.assertEqual(matrix["CC BY-ND 2.0"]["dev"] + matrix["CC BY-ND 2.0"]["pool"], 0)

    def test_commercial_safe_vs_lab_only_nc_counts(self) -> None:
        tiers = self.lic_rep["readiness_tiers"]
        self.assertEqual(tiers["commercial_safe_by_sa"], {"dev": 9, "pool": 66, "total": 75})
        self.assertEqual(tiers["lab_only_nc"], {"dev": 22, "pool": 103, "total": 125})
        self.assertEqual(tiers["blocked_nd"], {"excluded": 100, "total": 100})

    def test_zero_excluded_leakage_across_cache_and_evidence(self) -> None:
        self.assertEqual(self.leak_errs, [])
        self.assertEqual(self.leak_rep["cache_image_count"], 200)
        self.assertEqual(self.leak_rep["excluded_in_cache"], 0)
        self.assertEqual(self.leak_rep["selected_rows_verified"], 40)
        self.assertEqual(self.leak_rep["details_rows_matched"], 40)
        self.assertGreaterEqual(self.leak_rep["overlay_png_count"], 6)

    def test_cross_split_and_within_pool_cosine_similarity(self) -> None:
        self.assertEqual(self.sim_errs, [])
        cs = self.sim_rep["cross_split_dev_vs_pool"]
        self.assertEqual(cs["n_pairs"], 31 * 169)
        self.assertAlmostEqual(cs["max"], 0.8680, places=4)
        self.assertLess(cs["max"], adg.DIVERSITY_COS_THRESH)
        self.assertEqual(self.sim_rep["cross_split_pairs_ge_threshold"], 0)
        wp = self.sim_rep["within_pool"]
        self.assertEqual(wp["n_pairs"], 169 * 168 // 2)
        self.assertEqual(self.sim_rep["within_pool_pairs_ge_threshold"], 0)

    def test_offline_label_free_ranking_replay_matches_selected(self) -> None:
        self.assertEqual(self.replay_errs, [])
        self.assertTrue(self.replay_rep["baseline_rank_exact_match"])
        self.assertTrue(self.replay_rep["proposed_rank_exact_match"])
        self.assertLessEqual(self.replay_rep["max_s_hybrid_abs_diff"], 1e-5)

    def test_validate_submission_subprocess_passes(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(ROOT_DIR / "src" / "validate_submission.py")],
            cwd=str(ROOT_DIR),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
        self.assertIn("[PASS] ALL CHECKS PASSED", proc.stdout)


if __name__ == "__main__":
    unittest.main()
