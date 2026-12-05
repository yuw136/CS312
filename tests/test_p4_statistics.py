"""Check descriptive P4 summaries and reject corrupted experiment records.

Artifact checks run when downloaded P4 metrics are available. Every mutation is
made to an in-memory copy; these tests never change metrics or submit training.
"""

from copy import deepcopy
import math
from pathlib import Path
import unittest

from experiments.a1_basics import p4_amplification as p4
from experiments.a1_basics.p4_statistics import compute_statistics, summarize_deltas


class DescriptiveSummaryTests(unittest.TestCase):
    def test_absolute_effect_does_not_cancel_signed_fluctuations(self):
        summary = summarize_deltas(iter([2.0, -2.0, 4.0, -4.0]))
        self.assertEqual(summary["n"], 4)
        self.assertEqual(summary["mean_delta"], 0.0)
        self.assertEqual(summary["mean_abs_delta"], 3.0)
        self.assertEqual(summary["median_abs_delta"], 3.0)
        self.assertAlmostEqual(summary["rms_delta"], math.sqrt(10.0))
        self.assertEqual(summary["max_abs_delta"], 4.0)

    def test_true_zeros_remain_zero(self):
        summary = summarize_deltas([0.0, 0.0])
        self.assertEqual(summary["n"], 2)
        self.assertTrue(all(value == 0 for key, value in summary.items() if key != "n"))

    def test_empty_and_nonfinite_observations_are_rejected(self):
        for values in ([], [float("nan")], [1.0, float("inf")], [-float("inf")]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                summarize_deltas(values)


class DownloadedExperimentAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = Path(__file__).resolve().parents[1] / "outputs" / "p4_metrics"
        if not directory.is_dir():
            raise unittest.SkipTest("Downloaded P4 metrics are not present")
        cls.runs = p4.load_local_runs(directory)

    def copied_run(self, role):
        runs = list(self.runs)
        index = next(index for index, run in enumerate(runs) if p4.run_label(run) == role)
        runs[index] = deepcopy(runs[index])
        return runs, runs[index]

    def test_complete_design_has_correct_post_counts_and_window_endpoints(self):
        rows, windows, audit = compute_statistics(self.runs)
        self.assertEqual(len(rows), 15)
        self.assertEqual(len(windows), 72)
        self.assertTrue(audit["all_controls_and_preperturbation_losses_exact"])
        end = audit["updates_per_run"]
        for row in rows:
            self.assertEqual(row["tail500_n"], 500)
            if row["N"]:
                # The changed-input batch T is excluded, including at T=0.
                self.assertEqual(row["postperturb_comparable_batches"], end - row["T"] - 1)
                self.assertEqual(row["first1000_n"], 1000)
        for window in windows:
            self.assertEqual(window["n"], window["end_elapsed"] - window["start_elapsed"] + 1)
            self.assertGreaterEqual(window["start_elapsed"], 1)
        baseline = next(row for row in rows if row["role"] == "baseline")
        repeat = next(row for row in rows if row["role"] == "repeat")
        self.assertEqual(baseline["final_train"], repeat["final_train"])
        self.assertEqual(baseline["final_val"], repeat["final_val"])

    def test_missing_training_step_cannot_be_silently_averaged_away(self):
        runs, baseline = self.copied_run("baseline")
        baseline["history"] = [row for row in baseline["history"] if row["optimizer_step"] != 17]
        with self.assertRaisesRegex(ValueError, "Missing/nonfinite metrics"):
            compute_statistics(runs)

    def test_nonfinite_loss_is_rejected(self):
        runs, baseline = self.copied_run("baseline")
        next(row for row in baseline["history"] if row["optimizer_step"] == 17)["train_loss"] = float("nan")
        with self.assertRaisesRegex(ValueError, "Missing/nonfinite metrics"):
            compute_statistics(runs)

    def test_incomplete_summary_and_missing_final_validation_are_rejected(self):
        runs, baseline = self.copied_run("baseline")
        baseline["summary"]["completed_training"] = False
        with self.assertRaisesRegex(ValueError, "Incomplete run"):
            compute_statistics(runs)
        runs, baseline = self.copied_run("baseline")
        for row in baseline["history"]:
            if row["optimizer_step"] == baseline["config"]["end_step"] - 1:
                row.pop("val_loss", None)
        with self.assertRaisesRegex(ValueError, "Missing/nonfinite metrics"):
            compute_statistics(runs)

    def test_duplicate_role_is_not_treated_as_an_independent_run(self):
        runs = list(self.runs)
        duplicate = next(run for run in runs if p4.run_label(run) == "n1-t0")
        index = next(index for index, run in enumerate(runs) if p4.run_label(run) == "n4-t0")
        runs[index] = duplicate
        with self.assertRaisesRegex(ValueError, "15 unique formal P4 roles"):
            compute_statistics(runs)

    def test_event_flag_must_match_the_requested_single_update(self):
        runs, variant = self.copied_run("n1-t0")
        for row in variant["history"]:
            if row["optimizer_step"] in (0, 1):
                row["perturbation_applied"] = row["optimizer_step"] == 1
        with self.assertRaisesRegex(ValueError, "Unexpected perturbation events"):
            compute_statistics(runs)

    def test_changed_token_position_is_not_mistaken_for_the_same_intervention(self):
        runs, variant = self.copied_run("n1-t0")
        variant["config"]["perturb_token_start"] = 101
        with self.assertRaises(ValueError):
            compute_statistics(runs)

    def test_group_tags_cannot_reclassify_or_duplicate_a_part_a_run(self):
        for replacement in (["p4:group:b"], ["p4:group:a", "p4:group:b"]):
            with self.subTest(replacement=replacement):
                runs, variant = self.copied_run("n1-t0")
                tags = [tag for tag in variant["config"]["wandb_tags"] if not tag.startswith("p4:group:")]
                variant["config"]["wandb_tags"] = tags + replacement
                with self.assertRaises(ValueError):
                    compute_statistics(runs)


if __name__ == "__main__":
    unittest.main()
