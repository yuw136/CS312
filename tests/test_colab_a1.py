"""Colab entrypoint checks without a GPU, credentials, or network calls."""
from contextlib import redirect_stdout
from dataclasses import dataclass, field
from io import StringIO
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

from colab.a1_runner import fetch_runs, main, merge_history, prepare_config, selected_indices, upload_analysis


@dataclass(frozen=True)
class Config:
    model_name: str = "d8"
    model_config: object = None
    learning_rate: float = 0.009
    weight_decay: float = 0.1
    warmup_percent: float = 0.01
    warmup_steps: int | None = None
    lr_schedule: str = "linear"
    batch_size: int = 64
    num_train_sequences: int = 600_000
    model_seed: int = 7
    data_seed: int = 8
    metric_loggers: tuple = field(default_factory=tuple)
    wandb_tags: tuple = ("my-study",)
    run_name: str = "old-run"
    model_dir: str = "old-directory"
    precision: str = "mp"
    num_micro_batches: int = 1
    resume_from_checkpoint: bool = True
    latest_checkpoint_frequency: int = 1000
    keep_checkpoint_steps: tuple = (100,)
    force_run: bool = False
    wandb_online: bool = False
    wandb_entity: str = "local"
    wandb_project: str = "old-project"
    save_model: bool = True


class RunnerTests(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ, {
            "WANDB_ENTITY": "student", "WANDB_PROJECT": "cs312-a1",
            "CS312_SOURCE_SNAPSHOT": "drive/source-v1.zip",
        })
        environment.start()
        self.addCleanup(environment.stop)

    def config(self, source):
        return prepare_config(
            source, module_name="experiments.a1_basics.p1_hyperparameters",
            experiment_id="lr-v1", index=0, model_dir=Path("drive/models"),
            precision="fp32", micro_batch_size=4,
        )

    def test_training_adaptation_keeps_experiment_and_callable_hooks(self):
        hook = Mock()
        source = Config(metric_loggers=(hook,))
        first, second = self.config(source), self.config(source)
        self.assertNotEqual(first.run_name, second.run_name)
        self.assertEqual(first.learning_rate, source.learning_rate)
        self.assertEqual(first.num_train_sequences, source.num_train_sequences)
        self.assertEqual((first.model_seed, first.data_seed), (7, 8))
        self.assertIs(first.metric_loggers, source.metric_loggers)
        self.assertEqual(first.num_micro_batches, 16)
        self.assertFalse(first.resume_from_checkpoint)
        self.assertIsNone(first.latest_checkpoint_frequency)
        self.assertEqual(first.keep_checkpoint_steps, ())
        self.assertTrue(first.force_run)
        self.assertEqual(first.wandb_entity, "student")
        self.assertEqual(first.wandb_project, "cs312-a1")
        self.assertIn("my-study", first.wandb_tags)
        self.assertIn("experiment:lr-v1", first.wandb_tags)
        self.assertIn("train", first.wandb_tags)
        self.assertTrue(source.resume_from_checkpoint)  # Original script remains reusable.

    def test_small_or_odd_batch_sweeps_keep_effective_batch(self):
        for batch in (1, 2, 3, 8, 16, 64, 128):
            with self.subTest(batch=batch):
                config = self.config(Config(batch_size=batch))
                self.assertEqual(config.batch_size, batch)
                self.assertEqual(batch % config.num_micro_batches, 0)
                self.assertLessEqual(batch // config.num_micro_batches, 4)

    def test_history_combines_train_eval_and_keeps_full_order(self):
        rows = [
            {"optimizer_step": 2, "train_loss": 3.0},
            {"optimizer_step": 0, "train_loss": 8.0},
            {"optimizer_step": 2, "train_loss": None, "val_loss": 3.2},
            {"_step": 3, "system/gpu": 1},
        ]
        self.assertEqual(merge_history(rows), [
            {"optimizer_step": 0, "train_loss": 8.0},
            {"optimizer_step": 2, "train_loss": 3.0, "val_loss": 3.2},
        ])

    def test_api_fetch_excludes_analysis_and_uses_unsampled_history(self):
        run = SimpleNamespace(name="baseline", id="123", url="https://wandb.ai/run/123",
                              config={"batch_size": 16}, summary={"val_loss": 3.2},
                              scan_history=Mock(return_value=[
                                  {"optimizer_step": 0, "train_loss": 8.0},
                                  {"optimizer_step": 0, "val_loss": 8.1},
                              ]))
        api = Mock()
        api.runs.return_value = [run]
        with patch.dict(sys.modules, {"wandb": SimpleNamespace(Api=Mock(return_value=api))}):
            result = fetch_runs("experiments.a1_basics.p1_hyperparameters", "lr-v1")
        self.assertEqual(api.runs.call_args.args, ("student/cs312-a1",))
        filters = api.runs.call_args.kwargs["filters"]
        self.assertEqual(filters["state"], "finished")
        self.assertIn("train", filters["tags"]["$all"])
        self.assertIn("experiment:lr-v1", filters["tags"]["$all"])
        self.assertEqual(result[0]["config"]["batch_size"], 16)
        self.assertEqual(result[0]["history"][0]["val_loss"], 8.1)
        run.scan_history.assert_called_once_with()

    def test_analysis_uploads_figures_and_tables_in_separate_run(self):
        class Figure:
            pass

        figure, table = Figure(), object()
        experiment = SimpleNamespace(analyze=Mock(return_value={"curve": figure, "data": table}))
        analysis = SimpleNamespace(url="https://wandb.ai/analysis", log=Mock())
        context = MagicMock()
        context.__enter__.return_value = analysis
        wandb = SimpleNamespace(init=Mock(return_value=context), Image=Mock(return_value="image"))
        pyplot = SimpleNamespace(close=Mock())
        modules = {"wandb": wandb, "matplotlib": SimpleNamespace(pyplot=pyplot),
                   "matplotlib.pyplot": pyplot, "matplotlib.figure": SimpleNamespace(Figure=Figure)}
        runs = [{"url": "https://wandb.ai/train"}]
        with patch.dict(sys.modules, modules), redirect_stdout(StringIO()):
            upload_analysis(experiment, "p1", "lr-v1", runs)
        experiment.analyze.assert_called_once_with(runs)
        analysis.log.assert_called_once_with({"curve": "image", "data": table})
        pyplot.close.assert_called_once_with(figure)
        settings = wandb.init.call_args.kwargs
        self.assertIn("analysis", settings["tags"])
        self.assertNotIn("train", settings["tags"])
        self.assertEqual(settings["config"]["source_runs"], ["https://wandb.ai/train"])
        self.assertEqual(settings["config"]["source_snapshot"], "drive/source-v1.zip")

    def test_list_does_not_start_training_or_contact_wandb(self):
        experiment = SimpleNamespace(RUNS=[Config()])
        with patch("colab.a1_runner.importlib.import_module", return_value=experiment), \
             patch.dict(sys.modules, {"wandb": None}), redirect_stdout(StringIO()) as output:
            main(["list", "--module", "p1", "--experiment-id", "lr-v1"])
        self.assertIn("[0] d8", output.getvalue())
        self.assertIn("sequences=600000", output.getvalue())
        self.assertIn("Selected queue (1 runs): [0]", output.getvalue())
        self.assertIn("batch=64  microbatch=64  accumulation=1", output.getvalue())

    def test_queue_selection_supports_ranges_all_and_single_fallback(self):
        self.assertEqual(selected_indices("1-11", 12), list(range(1, 12)))
        self.assertEqual(selected_indices(" all ", 12), list(range(12)))
        self.assertEqual(selected_indices("5, 1-2", 12), [5, 1, 2])
        self.assertEqual(selected_indices("", 12, fallback=3), [3])

    def test_invalid_queue_is_rejected_before_any_worker_starts(self):
        experiment = SimpleNamespace(RUNS=[Config()] * 3)
        for selection in ("0,3", "1-0", "-1", "1,", "1,1", "0-2,2", "bad"):
            with self.subTest(selection=selection), \
                 patch("colab.workspace.run_module") as worker, \
                 patch("colab.a1_runner.importlib.import_module", return_value=experiment):
                with self.assertRaises(ValueError):
                    main(["train", "--module", "p1", "--experiment-id", "lr-v1",
                          "--indices", selection])
                worker.assert_not_called()

    def test_queue_launches_separate_workers_in_order_from_same_snapshot(self):
        experiment = SimpleNamespace(RUNS=[Config()] * 3)
        with patch("colab.workspace.run_module") as worker, \
             patch("colab.a1_runner.importlib.import_module", return_value=experiment), \
             redirect_stdout(StringIO()) as output:
            main(["train", "--module", "p1", "--experiment-id", "lr-v1",
                  "--indices", "2,0-1", "--micro-batch-size", "0",
                  "--model-dir", "drive/models", "--precision", "fp32"])
        self.assertEqual(worker.call_count, 3)
        for call, index in zip(worker.call_args_list, (2, 0, 1)):
            args = call.args
            self.assertEqual(args[:3], (Path.cwd(), "colab.a1_runner", "train"))
            self.assertNotIn("--indices", args)  # Workers cannot recursively queue jobs.
            for key, value in (("--index", index), ("--experiment-id", "lr-v1"),
                               ("--micro-batch-size", 0), ("--precision", "fp32"),
                               ("--model-dir", Path("drive/models"))):
                self.assertEqual(args[args.index(key) + 1], value)
        self.assertIn("Queue complete: 3 runs.", output.getvalue())

    def test_failed_or_stopped_worker_prevents_later_runs(self):
        experiment = SimpleNamespace(RUNS=[Config()] * 3)
        for error in (subprocess.CalledProcessError(1, "worker"), KeyboardInterrupt()):
            with self.subTest(error=type(error).__name__), \
                 patch("colab.workspace.run_module", side_effect=error) as worker, \
                 patch("colab.a1_runner.importlib.import_module", return_value=experiment), \
                 redirect_stdout(StringIO()):
                with self.assertRaises(type(error)):
                    main(["train", "--module", "p1", "--experiment-id", "lr-v1",
                          "--indices", "all"])
                self.assertEqual(worker.call_count, 1)

    def test_existing_single_index_path_still_trains_one_config(self):
        experiment = SimpleNamespace(RUNS=[Config(batch_size=64), Config(batch_size=128)])
        trainer = Mock()
        with patch("colab.a1_runner.importlib.import_module", return_value=experiment), \
             patch.dict(sys.modules, {"train": SimpleNamespace(train=trainer)}), \
             redirect_stdout(StringIO()):
            main(["train", "--module", "p1", "--experiment-id", "lr-v1", "--index", "1"])
        trainer.assert_called_once()
        config = trainer.call_args.args[0]
        self.assertEqual(config.batch_size, 128)
        self.assertEqual(config.num_micro_batches, 1)


if __name__ == "__main__":
    unittest.main()
