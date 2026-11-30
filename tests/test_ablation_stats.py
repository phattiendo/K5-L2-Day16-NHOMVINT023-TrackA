#!/usr/bin/env python3
"""Automated unit tests for Day 16 Track A Ablation & Statistical Validation."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src import analyze_ablation_stats as aas  # noqa: E402


class TestAblationAndStats(unittest.TestCase):
    """Verify ablation consistency, label-free replay, 100-seed stats, and notebook portability."""

    @classmethod
    def setUpClass(cls) -> None:
        with aas.MANIFEST_PATH.open("r", encoding="utf-8", newline="") as f:
            cls.manifest_rows = list(csv.DictReader(f))
        with aas.SELECTED_PATH.open("r", encoding="utf-8", newline="") as f:
            cls.selected_rows = list(csv.DictReader(f))
        with aas.DETAILS_PATH.open("r", encoding="utf-8", newline="") as f:
            cls.detail_rows = list(csv.DictReader(f))
        with aas.ABLATION_PATH.open("r", encoding="utf-8", newline="") as f:
            cls.ablation_rows = list(csv.DictReader(f))
        with aas.MULTI_SEED_PATH.open("r", encoding="utf-8", newline="") as f:
            cls.seed_rows = list(csv.DictReader(f))

        cls.cache = json.loads(aas.CACHE_PATH.read_text(encoding="utf-8"))
        cls.summary = json.loads(aas.SUMMARY_PATH.read_text(encoding="utf-8"))

        cls.replay_rep, cls.top20_by_method, cls.replay_errs = aas.replay_all_methods(
            cls.manifest_rows, cls.cache, cls.summary, cls.selected_rows, cls.detail_rows
        )
        cls.ablation_rep, cls.ablation_errs = aas.audit_ablation_and_marginals(
            cls.ablation_rows, cls.summary, cls.detail_rows
        )
        cls.stats_rep, cls.stats_errs = aas.audit_statistics_and_confidence(
            cls.ablation_rows, cls.seed_rows, cls.summary
        )

    def test_ablation_csv_matches_summary_and_has_all_11_rows(self) -> None:
        self.assertEqual(self.ablation_errs, [])
        self.assertEqual(self.ablation_rep["method_count"], 11)
        self.assertIn("Ablation_no_Div", self.ablation_rep["method_ids"])
        self.assertEqual(len(self.summary["ablation_rows"]), 11)

    def test_label_free_replay_all_10_methods_and_diversity_guard(self) -> None:
        self.assertEqual(self.replay_errs, [])
        self.assertTrue(self.replay_rep["baseline_rank_exact_match"])
        self.assertTrue(self.replay_rep["proposed_rank_exact_match"])
        self.assertLessEqual(self.replay_rep["max_signal_abs_diff"], 1e-5)
        self.assertEqual(self.replay_rep["within_pool_pairs"], 169 * 168 // 2)
        self.assertEqual(self.replay_rep["within_pool_pairs_ge_092"], 0)
        self.assertLess(self.replay_rep["proposed_top20_max_cosine"], aas.DIVERSITY_COS_THRESH)
        for m_id, skipped in self.replay_rep["diversity_skipped_by_method"].items():
            self.assertEqual(skipped, 0, msg=f"Expected 0 skipped for {m_id}")
        self.assertEqual(
            self.top20_by_method["Ablation_no_Div"],
            self.top20_by_method["proposed"],
        )

    def test_multi_seed_baseline_100_distribution(self) -> None:
        self.assertEqual(self.stats_errs, [])
        ms = self.stats_rep["multi_seed_100"]
        self.assertEqual(ms["n_seeds"], 100)
        self.assertEqual(ms["mean_hits"], 4.16)
        self.assertEqual(ms["std_hits"], 1.79)
        self.assertEqual(ms["min_hits"], 0)
        self.assertEqual(ms["max_hits"], 9)
        self.assertEqual(ms["seed16_hits"], 5)
        self.assertEqual(ms["mc_p_value_ge_18"], 0.0)

    def test_exact_hypergeom_pvalues_wilson_ci_and_fisher(self) -> None:
        self.assertEqual(self.stats_errs, [])
        hyp_p = self.stats_rep["theoretical_hypergeometric"]["proposed_p_value_ge_18"]
        self.assertAlmostEqual(hyp_p, 8.896e-13, delta=1e-14)
        p_vs_b = self.stats_rep["proposed_vs_baseline_seed16"]
        base_hi = p_vs_b["baseline_wilson_95_ci_pct"][1]
        prop_lo = p_vs_b["proposed_wilson_95_ci_pct"][0]
        self.assertLess(base_hi, prop_lo)
        self.assertLess(p_vs_b["fisher_exact_one_sided_p"], 1e-4)
        sens = self.stats_rep["sensitivity_lt32_stats"]
        self.assertEqual(sens["M_lt32"], 26)
        self.assertEqual(sens["baseline_hits"], 1)
        self.assertEqual(sens["proposed_hits"], 16)
        self.assertLess(sens["proposed_hypergeom_p"], 1e-11)

    def test_notebook_resolves_repo_root_portably(self) -> None:
        nb_path = ROOT_DIR / "notebooks" / "day16_trackA_poc.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
        self.assertGreaterEqual(len(code_cells), 7)
        first_src = "".join(code_cells[0]["source"])
        self.assertIn("submission.json", first_src)
        self.assertIn("os.chdir", first_src)
        all_code = "\n".join("".join(c["source"]) for c in code_cells)
        self.assertIn("sys.executable", all_code)
        self.assertNotIn("'python3'", all_code)
        self.assertIn("analyze_ablation_stats.py", all_code)

    def test_analyze_ablation_stats_cli_passes(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(ROOT_DIR / "src" / "analyze_ablation_stats.py"), "--no-plot", "--no-write"],
            cwd=str(ROOT_DIR),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
        self.assertIn("[PASS] ABLATION & STATISTICAL ANALYSIS PASSED", proc.stdout)


if __name__ == "__main__":
    unittest.main()
