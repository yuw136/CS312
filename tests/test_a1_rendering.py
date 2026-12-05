"""Optional real plotting/SDK smoke test with synthetic histories, never a cloud run."""

import importlib.util
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
HAS_PLOTTING = all(importlib.util.find_spec(name) for name in ("matplotlib", "wandb"))


@unittest.skipUnless(HAS_PLOTTING, "Requires matplotlib and wandb; no Torch or GPU needed")
class RenderingTests(unittest.TestCase):
    def test_all_problem_figures_render_and_serialize_to_wandb_offline(self):
        train = ModuleType("train")
        train.TrainConfig = lambda **kwargs: SimpleNamespace(**kwargs)
        model = ModuleType("model_config")
        model.depth_model_config = lambda depth: SimpleNamespace(num_hidden_layers=depth)
        runs = []
        for index, batch in enumerate((16, 64)):
            history = []
            for step in (0, 50, 100):
                row = {"optimizer_step": step, "train_loss": 5 - step / 50,
                       "val_loss": 5.1 - step / 50 + index / 100}
                for layer in (0, 1):
                    for metric in ("parameter", "activation", "gradient"):
                        row[f"logging/rms/model.layers.{layer}.mlp/{metric}"] = 0.5 + step / 100
                history.append(row)
            runs.append({"name": f"synthetic-{index}", "id": str(index), "url": "synthetic",
                         "config": {"batch_size": batch, "train_dataset": {"context_length": 512},
                                    "model_config": {"num_hidden_layers": 4 + index},
                                    "learning_rate": 0.003, "lr_schedule": "linear", "dropout": 0.0,
                                    "model_seed": index, "data_seed": index},
                         "summary": {}, "history": history})

        with tempfile.TemporaryDirectory(dir=ROOT, prefix="test-a1-rendering-") as temporary:
            environment = {"MPLBACKEND": "Agg", "WANDB_MODE": "offline",
                           "WANDB_DIR": temporary, "WANDB_ENTITY": "local-test",
                           "WANDB_PROJECT": "a1-offline-test", "WANDB_SILENT": "true",
                           "WANDB_INIT_TIMEOUT": "20", "WANDB_X_SERVICE_WAIT": "10",
                           "MPLCONFIGDIR": str(Path(temporary) / "matplotlib"),
                           "WANDB_CONFIG_DIR": str(Path(temporary) / "config"),
                           "WANDB_CACHE_DIR": str(Path(temporary) / "cache"),
                           "WANDB_DATA_DIR": str(Path(temporary) / "staging")}
            with patch.dict(os.environ, environment), patch.dict(sys.modules, {"train": train, "model_config": model}):
                from matplotlib.figure import Figure
                import wandb
                from colab.a1_runner import upload_analysis

                outputs = {}
                directory = ROOT / "experiments" / "a1_basics"
                experiment_files = (
                    "pilot.py", "p1_hyperparameters.py", "p2_scaling_law_reliability.py",
                    "p3_measuring_variation.py", "p4_amplification.py",
                    "p5_loss_curve_augury.py", "p6_activation_gradient_norms.py",
                )
                for filename in experiment_files:
                    path = directory / filename
                    spec = importlib.util.spec_from_file_location("render_" + path.stem, path)
                    experiment = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(experiment)
                    outputs.update(experiment.analyze(runs))
                figures = [value for value in outputs.values() if isinstance(value, Figure)]
                self.assertGreaterEqual(len(figures), 7)
                for figure in figures:
                    figure.canvas.draw()
                try:
                    upload_analysis(SimpleNamespace(analyze=lambda rows: outputs), "synthetic", "check", runs)
                    images = list(Path(temporary).rglob("*.png"))
                    self.assertEqual(len(images), len(figures))
                finally:
                    # Close the SDK service before Windows removes its open log files.
                    wandb.teardown()


if __name__ == "__main__":
    unittest.main()
