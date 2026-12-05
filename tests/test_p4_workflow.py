"""Check P4 pairing and CLI boundaries without submitting any cloud work."""

import builtins
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from experiments.a1_basics import p4_amplification as p4


def example_runs():
    config = {
        "batch_size": 64, "train_dataset": {"context_length": 1024},
        "end_step": 5, "model_seed": 42, "data_seed": 42,
        "perturb_num_tokens": 0, "perturb_step": 0,
        "wandb_tags": ["experiment:a1-p4-v1", "p4:role:baseline"],
    }
    baseline = {"name": "baseline", "config": config,
                "summary": {"completed_training": True},
                "history": [{"optimizer_step": step, "train_loss": 5.0 - step * 0.1}
                            for step in range(5)]}
    baseline["history"].append({"optimizer_step": 4, "val_loss": 4.7})
    variant = deepcopy(baseline)
    variant["name"] = "n1-t2"
    variant["config"].update(perturb_num_tokens=1, perturb_step=2,
                              wandb_tags=["experiment:a1-p4-v1", "p4:role:n1-t2"])
    variant["history"][2]["train_loss"] += 10.0  # Changed input, exclude this point.
    variant["history"][3]["train_loss"] += 0.125
    variant["history"][4]["train_loss"] += 0.25
    variant["history"][-1]["val_loss"] += 0.5
    return [baseline, variant]


class P4WorkflowTests(unittest.TestCase):
    def test_preview_does_not_import_cloud_backends(self):
        original = builtins.__import__

        def without_cloud(name, *args, **kwargs):
            if name.startswith(("modal", "wandb")):
                raise AssertionError(f"Preview imported {name}")
            return original(name, *args, **kwargs)

        output = io.StringIO()
        with patch("builtins.__import__", side_effect=without_cloud), redirect_stdout(output):
            p4.main([])
        self.assertIn("Preview only", output.getvalue())
        self.assertIn("15", output.getvalue())

    def test_subsets_and_pilot_do_not_change_the_formal_plan(self):
        self.assertEqual(len(p4.select_runs(group="a")), 5)
        self.assertEqual(len(p4.select_runs(group="b")), 10)
        subset = p4.select_runs(group="all", indices="0,2", offline=True)
        self.assertEqual([index for index, _ in subset], [0, 2])
        self.assertTrue(all(not config.wandb_online for _, config in subset))
        pilot = p4.select_runs(pilot=True, offline=True)
        self.assertEqual(len(pilot), 2)
        self.assertTrue(all(config.stop_at_step == 100 for _, config in pilot))
        self.assertTrue(all("pilot" in config.run_name_suffix for _, config in pilot))
        self.assertTrue(all(config.stop_at_step is None for config in p4.RUNS))
        for args in (dict(indices="15"), dict(indices="0,0"), dict(group="b", indices="0")):
            with self.subTest(args=args), self.assertRaises(ValueError):
                p4.select_runs(**args)

    def test_pairing_excludes_changed_batch_and_reports_only_true_terminal_values(self):
        baseline, variant = example_runs()
        self.assertEqual(p4.paired_points(baseline, variant),
                         [(0, 0.0), (1, 0.0), (3, 0.125), (4, 0.25)])
        self.assertEqual(p4.paired_points(baseline, variant, post_only=True),
                         [(3, 0.125), (4, 0.25)])
        row = p4.comparison_table([baseline, variant])[0]
        self.assertEqual(row["terminal_train_delta"], 0.25)
        self.assertEqual(row["terminal_val_delta"], 0.5)
        self.assertEqual(row["preperturb_max_abs_train_delta"], 0.0)
        variant["summary"]["completed_training"] = False
        row = p4.comparison_table([baseline, variant])[0]
        self.assertEqual(row["terminal_train_delta"], "")
        self.assertEqual(row["last_common_train_delta"], 0.25)
        variant["config"]["model_seed"] = 99
        with self.assertRaises(ValueError):
            p4.comparison_table([baseline, variant])

    def test_local_reader_merges_rows_filters_experiment_and_tolerates_partial_tail(self):
        with tempfile.TemporaryDirectory() as folder:
            for run in example_runs():
                path = Path(folder) / run["name"]
                path.mkdir()
                (path / "training_metrics_config.json").write_text(json.dumps(run["config"]))
                (path / "training_metrics_summary.json").write_text(json.dumps(run["summary"]))
                (path / "history.jsonl").write_text(
                    "".join(json.dumps(row) + "\n" for row in run["history"]) + '{"optimizer_step":')
            with redirect_stdout(io.StringIO()):
                runs = p4.load_local_runs(folder)
            self.assertEqual(len(runs), 2)
            self.assertEqual(len(runs[0]["history"]), 5)
            self.assertIn("val_loss", runs[0]["history"][-1])
            with self.assertRaises(ValueError):
                p4.load_local_runs(folder, experiment_key="another-experiment")
            with self.assertRaises(ValueError):
                p4.comparison_table(runs[1:])

    def test_download_reads_only_metrics_and_skips_missing_runs(self):
        modal = ModuleType("modal")
        modal.Volume = Mock()
        modal.exception = SimpleNamespace(NotFoundError=type("NotFoundError", (Exception,), {}))
        settings = ModuleType("modal_utils")
        settings.MODAL_ENVIRONMENT = "test-environment"
        settings.VOLUME_NAME = "test-volume"
        paths = []

        def read_file(path):
            paths.append(path)
            if "-baseline/" not in path:
                raise FileNotFoundError(path)
            return iter([b'{"test": ', b'true}'])

        modal.Volume.from_name.return_value.read_file.side_effect = read_file
        with tempfile.TemporaryDirectory() as folder:
            with patch.dict(sys.modules, {"modal": modal, "modal_utils": settings}), \
                 redirect_stdout(io.StringIO()):
                p4.download_metrics(folder, pilot=True)
            files = [path for path in Path(folder).rglob("*") if path.is_file()]
            self.assertEqual(len(files), 3)
            self.assertTrue(all(json.loads(path.read_text()) == {"test": True} for path in files))
        self.assertEqual(len(paths), 6)
        self.assertEqual({Path(path).name for path in paths}, {
            "training_metrics_config.json", "training_metrics_summary.json", "history.jsonl",
        })
        modal.Volume.from_name.assert_called_once_with("test-volume", environment_name="test-environment")


if __name__ == "__main__":
    unittest.main()
