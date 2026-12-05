"""CPU checks for one-time A1 P4 token perturbations and the paired experiment."""

from contextlib import redirect_stdout
from dataclasses import replace
import io
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from data import TokenDatasetConfig
from model_config import LMConfig, depth_model_config
from train import (
    TrainConfig,
    checked_train_config,
    perturb_training_batch,
    train,
    training_run_name,
    validate_token_perturbation,
)


class TokenPerturbationTests(unittest.TestCase):
    def setUp(self):
        self.config = TrainConfig(
            perturb_num_tokens=4, perturb_step=3, perturb_token_start=2,
        )
        self.input_ids = torch.tensor([
            [1, 2, 17, 18, 4, 17, 6, 7],
            [8, 9, 17, 18, 4, 17, 14, 15],
        ])

    def test_changes_exactly_n_tokens_in_first_row_and_preserves_source(self):
        original = self.input_ids.clone()
        result = perturb_training_batch(
            self.input_ids, self.config, step=3, micro_batch=0,
        )

        self.assertIsNot(result, self.input_ids)
        torch.testing.assert_close(self.input_ids, original, rtol=0, atol=0)
        changed = (result != original).nonzero().tolist()
        self.assertEqual(changed, [[0, 2], [0, 3], [0, 4], [0, 5]])
        self.assertEqual(result[0, 2:6].tolist(), [18, 17, 17, 18])
        self.assertEqual(result.dtype, original.dtype)
        self.assertEqual(result.device, original.device)

    def test_only_requested_update_and_first_microbatch_are_perturbed(self):
        for step in (0, 2, 3, 4, 13):
            for micro_batch in (0, 1, 2):
                with self.subTest(step=step, micro_batch=micro_batch):
                    result = perturb_training_batch(
                        self.input_ids, self.config, step=step,
                        micro_batch=micro_batch,
                    )
                    if (step, micro_batch) == (3, 0):
                        self.assertEqual((result != self.input_ids).sum().item(), 4)
                    else:
                        self.assertIs(result, self.input_ids)

    def test_zero_step_means_first_update_and_disabled_event_is_a_noop(self):
        config = replace(self.config, perturb_step=0)
        first = perturb_training_batch(self.input_ids, config, step=0, micro_batch=0)
        self.assertEqual((first != self.input_ids).sum().item(), 4)
        for step in (0, 1, 3):
            result = perturb_training_batch(
                self.input_ids, replace(config, perturb_num_tokens=0),
                step=step, micro_batch=0,
            )
            self.assertIs(result, self.input_ids)

    def test_perturbation_does_not_consume_random_state(self):
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        torch_state = torch.random.get_rng_state().clone()

        perturb_training_batch(self.input_ids, self.config, step=3, micro_batch=0)

        self.assertEqual(random.getstate(), python_state)
        actual_numpy = np.random.get_state()
        self.assertEqual(actual_numpy[0], numpy_state[0])
        np.testing.assert_array_equal(actual_numpy[1], numpy_state[1])
        self.assertEqual(actual_numpy[2:], numpy_state[2:])
        torch.testing.assert_close(torch.random.get_rng_state(), torch_state, rtol=0, atol=0)

    def test_reused_input_batch_is_unchanged_at_later_updates(self):
        original = self.input_ids.clone()
        perturbed = perturb_training_batch(self.input_ids, self.config, step=3, micro_batch=0)
        later = perturb_training_batch(self.input_ids, self.config, step=13, micro_batch=0)
        self.assertTrue(torch.equal(later, original))
        self.assertFalse(torch.equal(later, perturbed))

    def test_runtime_batch_bounds_prevent_silently_truncated_events(self):
        for tokens in (torch.zeros(0, 8, dtype=torch.long),
                       torch.zeros(2, 5, dtype=torch.long),
                       torch.zeros(8, dtype=torch.long)):
            with self.subTest(shape=tuple(tokens.shape)):
                with self.assertRaises(ValueError):
                    perturb_training_batch(tokens, self.config, step=3, micro_batch=0)


class PerturbationConfigTests(unittest.TestCase):
    def test_defaults_preserve_unperturbed_training_and_legacy_is_distinct(self):
        config = checked_train_config(TrainConfig())
        self.assertEqual(config.perturb_num_tokens, 0)
        self.assertEqual(config.perturb_step, 0)
        self.assertEqual(config.perturb_token_start, 100)
        legacy = checked_train_config(replace(config, perturb_one_token=True))
        self.assertTrue(legacy.perturb_one_token)
        self.assertEqual(legacy.perturb_num_tokens, 0)
        with self.assertRaises(ValueError):
            checked_train_config(replace(legacy, perturb_num_tokens=1))

    def test_counts_steps_and_positions_require_nonnegative_integers(self):
        for field in ("perturb_num_tokens", "perturb_step", "perturb_token_start"):
            for value in (True, -1, 1.5, "2", None):
                with self.subTest(field=field, value=value):
                    with self.assertRaises((TypeError, ValueError)):
                        checked_train_config(replace(TrainConfig(), **{field: value}))

    def test_sequence_and_vocabulary_bounds(self):
        config = TrainConfig(perturb_num_tokens=924)
        checked_train_config(config)
        checked_train_config(replace(config, perturb_num_tokens=1, perturb_token_start=1023))
        for change in (dict(perturb_num_tokens=925),
                       dict(perturb_num_tokens=1, perturb_token_start=1024),
                       dict(model_config=replace(depth_model_config(4), vocab_size=18))):
            with self.subTest(change=change):
                with self.assertRaises(ValueError):
                    checked_train_config(replace(config, **change))
        # Actual data/model dimensions must also be checked after loading.
        for dimensions in (dict(seq_len=1000), dict(vocab_size=18), dict(end_step=0)):
            with self.subTest(dimensions=dimensions):
                with self.assertRaises(ValueError):
                    validate_token_perturbation(config, **dimensions)

    def test_step_bounds_use_effective_training_end_stop_and_fork(self):
        # Five microbatches per epoch, two per update: two updates per epoch.
        config = TrainConfig(
            num_train_sequences=20, batch_size=8, num_micro_batches=2,
            num_epochs=2.0, perturb_num_tokens=1, perturb_step=3,
        )
        checked_train_config(config)
        checked_train_config(replace(config, perturb_step=2, stop_at_step=3))
        checked_train_config(replace(config, perturb_step=2,
                                     fork_from_run="source", fork_from_step=2))
        for change in (dict(perturb_step=4), dict(stop_at_step=3),
                       dict(perturb_step=1, fork_from_run="source", fork_from_step=2)):
            with self.subTest(change=change):
                with self.assertRaises(ValueError):
                    checked_train_config(replace(config, **change))

    def test_distinct_events_and_legacy_have_distinct_run_names(self):
        base = TrainConfig(perturb_num_tokens=1)
        configs = [TrainConfig(), TrainConfig(perturb_one_token=True), base,
                   replace(base, perturb_num_tokens=4),
                   replace(base, perturb_step=1000),
                   replace(base, perturb_token_start=101)]
        self.assertEqual(len({training_run_name(config) for config in configs}), len(configs))


class PerturbationTrainingTests(unittest.TestCase):
    def test_training_loop_injects_once_across_microbatches_and_repeated_epochs(self):
        source = np.arange(32, dtype=np.uint16).reshape(4, 8)
        observations = []

        def record_event(input_ids, config, *, step, micro_batch):
            result = perturb_training_batch(input_ids, config, step=step, micro_batch=micro_batch)
            observations.append((step, micro_batch, (result != input_ids).sum().item()))
            return result

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for split in ("train", "val"):
                path = root / split
                path.mkdir()
                source.tofile(path / "tokens.bin")
                (path / "metadata.json").write_text(json.dumps({
                    "dtype": "uint16", "num_sequences": 4, "seq_len": 8,
                }))
            config = TrainConfig(
                model_config=LMConfig("tiny-p4", 32, 8, 16, 32, 1, 2, 2, head_dim=8),
                train_dataset=TokenDatasetConfig("train", "test", 8, path=str(root / "train")),
                val_dataset=TokenDatasetConfig("val", "test", 8, path=str(root / "val")),
                num_train_sequences=4, batch_size=4, num_micro_batches=2, num_epochs=3.0,
                data_seed=None, precision="fp32", torch_compile_mode=None,
                wandb_online=False, metric_loggers=(), save_model=False,
                latest_checkpoint_frequency=None, num_evals=1, warmup_percent=0.0,
                model_dir=str(root / "models"),
                perturb_num_tokens=2, perturb_step=1, perturb_token_start=2,
            )
            previous_threads = torch.get_num_threads()
            torch.set_num_threads(1)
            try:
                with patch("torch.cuda.device_count", return_value=0), \
                     patch("train.perturb_training_batch", side_effect=record_event), \
                     redirect_stdout(io.StringIO()):
                    train(config)
            finally:
                torch.set_num_threads(previous_threads)
            self.assertEqual(observations, [
                (0, 0, 0), (0, 1, 0), (1, 0, 2), (1, 1, 0), (2, 0, 0), (2, 1, 0),
            ])
            for split in ("train", "val"):
                actual = np.fromfile(root / split / "tokens.bin", dtype=np.uint16).reshape(4, 8)
                np.testing.assert_array_equal(actual, source)


class AmplificationExperimentTests(unittest.TestCase):
    def test_grid_has_paired_controls_and_thirteen_distinct_events(self):
        from experiments.a1_basics.p4_amplification import RUNS

        self.assertEqual(len(RUNS), 15)
        controls = [config for config in RUNS if config.perturb_num_tokens == 0]
        events = [config for config in RUNS if config.perturb_num_tokens > 0]
        self.assertEqual(len(controls), 2)
        expected = {(count, step) for count in (1, 4, 16)
                    for step in (0, 1000, 4000, 8000)} | {(64, 4000)}
        self.assertEqual({(config.perturb_num_tokens, config.perturb_step)
                          for config in events}, expected)
        self.assertEqual(len({training_run_name(config) for config in RUNS}), 15)
        for config in RUNS:
            checked_train_config(config)
            self.assertTrue(config.deterministic)
            self.assertFalse(config.perturb_one_token)
            self.assertTrue(config.save_training_metrics)
            for field in ("model_seed", "data_seed", "batch_size", "num_train_sequences",
                          "learning_rate", "lr_schedule", "model_name", "num_micro_batches"):
                self.assertEqual(getattr(config, field), getattr(controls[0], field), field)


if __name__ == "__main__":
    unittest.main()
