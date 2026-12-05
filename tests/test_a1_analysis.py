"""Analysis data contracts without Torch, Matplotlib, W&B, or GPU access."""

import builtins
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from experiments.a1_basics._analysis import (
    final_value,
    metric_points,
    training_tokens,
    trajectory_samples,
)


class AnalysisDataTests(unittest.TestCase):
    def test_token_axis_uses_effective_batch_and_dataset_context(self):
        small = {"config": {"batch_size": 16, "num_micro_batches": 4,
                            "train_dataset": {"context_length": 512}}}
        large = {"config": {"batch_size": 128, "num_micro_batches": 32,
                            "train_dataset": {"context_length": 1024}}}
        self.assertEqual(training_tokens(small, 9), 81_920)
        self.assertEqual(training_tokens(large, 9), 1_310_720)

    def test_terminal_validation_uses_latest_evaluation_not_last_train_row(self):
        run = {"summary": {"val_loss": 99.0}, "history": [
            {"optimizer_step": 9, "train_loss": 2.0},
            {"optimizer_step": 7, "val_loss": 2.5},
            {"optimizer_step": 0, "val_loss": 4.0},
            {"optimizer_step": 8, "val_loss": None},
        ]}
        self.assertEqual(metric_points(run, "val_loss"), [(0, 4.0), (7, 2.5)])
        self.assertEqual(final_value(run), 2.5)

    def test_rms_midpoint_tracks_training_step_not_row_index(self):
        points = [(0, 8.0), (1, 7.0), (2, 6.0), (50, 3.0), (100, 2.0)]
        self.assertEqual(trajectory_samples(points), [(0, 8.0), (50, 3.0), (100, 2.0)])

    def test_experiment_imports_do_not_require_modal_or_wandb(self):
        train_stub = ModuleType("train")
        train_stub.TrainConfig = lambda **kwargs: SimpleNamespace(**kwargs)
        model_stub = ModuleType("model_config")
        model_stub.depth_model_config = lambda depth: SimpleNamespace(num_hidden_layers=depth)
        original_import = builtins.__import__

        def import_without_backends(name, *args, **kwargs):
            if name.startswith(("modal", "wandb")):
                raise AssertionError(f"Experiment import loaded execution backend: {name}")
            return original_import(name, *args, **kwargs)

        expected = {
            "p1_hyperparameters": 1,
            "p2_scaling_law_reliability": 24,
            "p3_measuring_variation": 2,
            "p4_amplification": 15,
            "p5_loss_curve_augury": 1,
            "p6_activation_gradient_norms": 1,
            "pilot": 1,
        }
        directory = Path(__file__).resolve().parents[1] / "experiments" / "a1_basics"
        with patch.dict(sys.modules, {"train": train_stub, "model_config": model_stub}):
            with patch("builtins.__import__", side_effect=import_without_backends):
                for name, count in expected.items():
                    spec = importlib.util.spec_from_file_location("_test_" + name, directory / (name + ".py"))
                    module = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(module)
                    self.assertEqual(len(module.RUNS), count)
                    self.assertTrue(callable(module.analyze))


if __name__ == "__main__":
    unittest.main()
