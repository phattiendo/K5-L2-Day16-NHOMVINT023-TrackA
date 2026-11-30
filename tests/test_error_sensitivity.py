#!/usr/bin/env python3
"""Unit tests for error analysis, 7-overlay verification, and h<32px sensitivity audit.

Authored by: Pham Duc Tho (2A202603182) — Group NHOMVINT023 (Day 16 Track A).
Runs with Python standard library only (no torch/matplotlib required).
"""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src import analyze_error_sensitivity as aes  # noqa: E402


class TestErrorAndSensitivityAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.report = aes.run_error_sensitivity_audit()

    def test_audit_passes_with_zero_errors(self) -> None:
        self.assertEqual(self.report["status"], "passed")
        self.assertEqual(self.report["errors"], [])

    def test_sensitivity_lt32_and_lt64_match_summary(self) -> None:
        sweep = {r["threshold_px"]: r for r in self.report["sensitivity_sweep_k20"]}
        self.assertEqual(sweep[64]["baseline_hits"], 5)
        self.assertEqual(sweep[64]["proposed_hits"], 18)
        self.assertAlmostEqual(sweep[64]["delta_pp"], 65.0, places=2)

        self.assertEqual(sweep[32]["baseline_hits"], 1)
        self.assertEqual(sweep[32]["proposed_hits"], 16)
        self.assertAlmostEqual(sweep[32]["delta_pp"], 75.0, places=2)
        self.assertEqual(sweep[32]["lift"], 16.0)

        lt32 = self.report["sensitivity_lt32_stats"]
        self.assertLess(lt32["exact_hypergeom_p_value"], 1e-11)

    def test_top20_missed_instance_counts_and_heights(self) -> None:
        hdist = self.report["height_distribution_top20"]
        self.assertEqual(hdist["proposed_top20"]["total_missed_small_instances"], 101)
        self.assertEqual(hdist["baseline_top20"]["total_missed_small_instances"], 9)
        self.assertEqual(hdist["proposed_top20"]["images_with_error"], 18)
        self.assertEqual(hdist["baseline_top20"]["images_with_error"], 5)
        self.assertLess(
            hdist["proposed_top20"]["median_height_px"],
            hdist["baseline_top20"]["median_height_px"],
        )

    def test_all_7_overlays_exist_and_have_non_nd_licenses(self) -> None:
        overlays = self.report["overlay_audit"]
        self.assertEqual(len(overlays), 7)
        for ov in overlays:
            self.assertGreater(ov["png_width"], 0)
            self.assertGreater(ov["png_height"], 0)
            self.assertNotIn("ND", ov["license_ref"])
            self.assertNotIn("NoDerivs", ov["license_ref"])

    def test_fp_and_fn_root_cause_diagnostics(self) -> None:
        diag = self.report["error_case_diagnostics"]
        fp1 = diag["fp_1_subbox_coco_13291"]
        self.assertEqual(fp1["s_sahi_filtered"], 0.0)
        self.assertLess(fp1["s_hybrid_ioa_filtered"], diag["rank20_hybrid_cutoff"])

        fp2 = diag["fp_2_missing_gt_coco_5001"]
        self.assertEqual(fp2["n_gt_person"], 13)
        self.assertAlmostEqual(fp2["s_fpn_filtered"], fp2["s_fpn_raw"], places=6)

        fn1 = diag["pool_missed_fn_coco_1000"]
        self.assertEqual(fn1["s_sahi"], 0.0)
        self.assertGreater(fn1["s_fpn"], 0.85)
        self.assertLess(fn1["s_hybrid"], diag["rank20_hybrid_cutoff"])

    def test_cli_no_plot_runs_cleanly_and_writes_report(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(ROOT_DIR / "src" / "analyze_error_sensitivity.py"), "--no-plot"],
            cwd=str(ROOT_DIR),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + "\n" + proc.stderr)
        self.assertIn("ERROR & SENSITIVITY AUDIT PASSED", proc.stdout)
        saved = json.loads((ROOT_DIR / "evidence" / "error_sensitivity_audit.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["status"], "passed")


if __name__ == "__main__":
    unittest.main()
