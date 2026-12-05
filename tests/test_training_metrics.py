"""Loss histories must stay usable offline and after checkpoint replay."""

import json
import tempfile
import unittest
from pathlib import Path

from training_metrics import TrainingMetrics


class TrainingMetricsTests(unittest.TestCase):
    def test_resume_discards_uncheckpointed_tail_and_partial_line(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            metrics = TrainingMetrics(root, {"end_step": 4}, start_step=0, enabled=True)
            for step in range(4):
                metrics.log({"optimizer_step": step, "train_loss": 10 - step})
            metrics.finish(completed_training=True, last_completed_step=4)
            with (root / "history.jsonl").open("a", encoding="utf-8") as stream:
                stream.write('{"optimizer_step":')

            replay = TrainingMetrics(root, {"end_step": 4}, start_step=2, enabled=True)
            self.assertFalse(json.loads((root / "training_metrics_summary.json").read_text())["completed_training"])
            replay.log({"optimizer_step": 2, "train_loss": 1.25})
            replay.log({"optimizer_step": 2, "val_loss": 1.5})
            replay.finish(completed_training=False, last_completed_step=3)
            rows = [json.loads(line) for line in (root / "history.jsonl").read_text().splitlines()]
            self.assertEqual([row["optimizer_step"] for row in rows], [0, 1, 2, 2])
            self.assertEqual(rows[2]["train_loss"], 1.25)
            summary = json.loads((root / "training_metrics_summary.json").read_text())
            self.assertEqual(summary, {"completed_training": False, "last_completed_step": 3, "end_step": 4})

    def test_new_run_replaces_old_history_and_completion(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for value in (8.0, 3.0):
                metrics = TrainingMetrics(root, {"end_step": 1, "model_dir": root}, start_step=0, enabled=True)
                metrics.log({"optimizer_step": 0, "train_loss": value})
                metrics.finish(completed_training=True, last_completed_step=1)
            rows = (root / "history.jsonl").read_text().splitlines()
            self.assertEqual(len(rows), 1)
            self.assertEqual(json.loads(rows[0])["train_loss"], 3.0)
            self.assertTrue(json.loads((root / "training_metrics_summary.json").read_text())["completed_training"])
            self.assertEqual(json.loads((root / "training_metrics_config.json").read_text())["model_dir"], str(root))

    def test_disabled_logger_creates_no_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "unused"
            metrics = TrainingMetrics(target, {}, start_step=0, enabled=False)
            metrics.log({"optimizer_step": 0, "train_loss": 1.0})
            metrics.finish(completed_training=True, last_completed_step=1)
            self.assertFalse(target.exists())


if __name__ == "__main__":
    unittest.main()
