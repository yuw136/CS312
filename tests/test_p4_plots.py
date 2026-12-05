"""Synthetic checks for P4 plot statistics, timing, and plotted values."""

from copy import deepcopy
import math
import unittest

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.a1_basics import p4_amplification as p4
from experiments.a1_basics import p4_plots


def synthetic_run(*, count=0, event=0, end=1005, deltas=None, role=None):
    role = role or ("baseline" if count == 0 else f"n{count}-t{event}")
    return {
        "name": role,
        "config": {
            "batch_size": 64, "train_dataset": {"context_length": 1024},
            "end_step": end, "model_seed": 42, "data_seed": 42,
            "perturb_num_tokens": count, "perturb_step": event,
            "wandb_tags": ["experiment:synthetic-p4", f"p4:role:{role}"],
        },
        "summary": {"completed_training": True},
        "history": [
            {"optimizer_step": step, "train_loss": 10.0 + (deltas or {}).get(step, 0.0)}
            for step in range(end)
        ] + [{"optimizer_step": end - 1, "val_loss": 3.0}],
    }


class BlockMeanTests(unittest.TestCase):
    def test_bins_follow_step_coordinates_not_number_of_observations(self):
        points = [(1, 2.0), (2, 4.0), (3, 6.0), (4, 8.0)]
        self.assertEqual(p4_plots.block_mean(points, 2, origin=1), [(1.5, 3.0), (3.5, 7.0)])
        self.assertEqual(p4_plots.block_mean(points, 2, origin=0),
                         [(1.0, 2.0), (2.5, 5.0), (4.0, 8.0)])

    def test_missing_steps_split_even_a_single_block(self):
        result = p4_plots.block_mean([(1, 2.0), (2, 4.0), (4, 8.0)], 10)
        self.assertEqual(result[0], (1.5, 3.0))
        self.assertTrue(all(math.isnan(value) for value in result[1]))
        self.assertEqual(result[2], (4.0, 8.0))

    def test_nonfinite_observations_are_gaps_not_interpolated_values(self):
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value):
                result = p4_plots.block_mean([(1, 2.0), (2, value), (3, 6.0)], 10)
                self.assertEqual(result[0], (1.0, 2.0))
                self.assertTrue(all(math.isnan(item) for item in result[1]))
                self.assertEqual(result[2], (3.0, 6.0))

    def test_empty_input_stays_empty(self):
        self.assertEqual(p4_plots.block_mean([], 50), [])


class FocusedPlotTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def figures(self, runs):
        return p4_plots.focused_figures(
            runs, runs[0], paired_points=p4.paired_points, metric_by_step=p4.metric_by_step,
        )

    def test_absolute_deltas_are_averaged_after_injection_point_is_removed(self):
        baseline = synthetic_run()
        variant = synthetic_run(count=1, event=1000, deltas={
            1000: 999.0, 1001: 2.0, 1002: -2.0, 1003: 4.0, 1004: -4.0,
        })
        figures = self.figures([baseline, variant])
        figure = next(figure for key, figure in figures.items() if key.endswith("magnitude_t1000"))

        for axis, width in zip(figure.axes, (50, 10)):
            line = next(line for line in axis.lines if line.get_label() == f"N=1 ({width}-step mean)")
            np.testing.assert_allclose(line.get_xdata(), [2.5])
            np.testing.assert_allclose(line.get_ydata(), [3.0])
            self.assertEqual(axis.get_yscale(), "symlog")
        raw = next(line for line in figure.axes[1].lines if line.get_label() == "_raw N=1")
        np.testing.assert_allclose(raw.get_xdata(), [1, 2, 3, 4])
        np.testing.assert_allclose(raw.get_ydata(), [2, 2, 4, 4])

    def test_true_zero_differences_remain_zero_on_symlog_axes(self):
        figures = self.figures([synthetic_run(), synthetic_run(count=1, event=1000)])
        figure = next(figure for key, figure in figures.items() if key.endswith("magnitude_t1000"))
        for axis in figure.axes:
            self.assertEqual(axis.get_yscale(), "symlog")
            for line in axis.lines:
                if line.get_label().startswith("N=1"):
                    np.testing.assert_array_equal(line.get_ydata(), np.zeros_like(line.get_ydata()))

    def test_timing_compares_only_shared_elapsed_steps(self):
        baseline = synthetic_run(end=1251)
        early = synthetic_run(count=1, event=0, end=1251,
                              deltas={step: 2.0 for step in range(1, 1251)})
        late = synthetic_run(count=1, event=1000, end=1251,
                             deltas={step: 4.0 for step in range(1001, 1251)})
        figure = self.figures([baseline, early, late])["p4/02_timing_n1"]
        curves = [line for line in figure.axes[0].lines if not line.get_label().startswith("_")]
        self.assertEqual(len(curves), 2)
        for line in curves:
            np.testing.assert_allclose(line.get_xdata(), [25.5, 75.5, 125.5, 175.5, 225.5])
        self.assertEqual(sorted({float(value) for line in curves for value in line.get_ydata()}), [2.0, 4.0])
        heights = sorted(patch.get_height() for patch in figure.axes[1].patches)
        self.assertEqual(heights, [2.0, 4.0])

    def test_terminal_heatmaps_use_signed_raw_final_values_and_mark_missing(self):
        baseline = synthetic_run()
        complete = synthetic_run(count=1, event=1000, deltas={1001: 2.0, 1004: -4.0})
        complete["history"][-1]["val_loss"] = 3.25
        incomplete = synthetic_run(count=4, event=0)
        incomplete["summary"]["completed_training"] = False
        figure = self.figures([baseline, complete, incomplete])["p4/01_terminal_deltas"]
        panels = [axis for axis in figure.axes if axis.images]
        self.assertEqual(len(panels), 2)
        values = [np.ma.masked_invalid(axis.images[0].get_array()).compressed().tolist()
                  for axis in panels]
        self.assertEqual(values, [[-4.0], [0.25]])
        labels = " ".join(text.get_text().lower() for axis in panels for text in axis.texts)
        self.assertIn("no final", labels)
        self.assertIn("not run", labels)

    def test_final_injection_batch_is_not_a_paired_training_comparison(self):
        baseline = synthetic_run(end=1001)
        variant = synthetic_run(count=1, event=1000, end=1001, deltas={1000: 999.0})
        variant["history"][-1]["val_loss"] = 3.25
        figures = self.figures([baseline, variant])
        panels = [axis for axis in figures["p4/01_terminal_deltas"].axes if axis.images]
        train_values = np.ma.masked_invalid(panels[0].images[0].get_array()).compressed()
        val_values = np.ma.masked_invalid(panels[1].images[0].get_array()).compressed()
        self.assertEqual(train_values.size, 0)
        np.testing.assert_allclose(val_values, [0.25])

    def test_timing_uses_identical_observed_steps_and_breaks_missing_data_lines(self):
        baseline = synthetic_run(end=1006)
        early = synthetic_run(count=1, event=0, end=1006,
                              deltas={1: 1.0, 2: 1000.0, 3: 3.0, 4: 4.0, 5: 5.0})
        late = synthetic_run(count=1, event=1000, end=1006,
                             deltas={1001: 2.0, 1003: 6.0, 1004: 8.0, 1005: 10.0})
        late["history"] = [row for row in late["history"] if row["optimizer_step"] != 1002]
        figure = self.figures([baseline, early, late])["p4/02_timing_n1"]
        curves = [line for line in figure.axes[0].lines if not line.get_label().startswith("_")]
        self.assertEqual(len(curves), 2)
        for line in curves:
            np.testing.assert_allclose(line.get_xdata(), [1.0, np.nan, 4.0], equal_nan=True)
        # Elapsed step 2 (the early run's large value) is absent from both summaries.
        heights = sorted(patch.get_height() for patch in figure.axes[1].patches)
        self.assertEqual(heights, [3.25, 6.5])

    def test_plotting_does_not_modify_source_histories(self):
        runs = [synthetic_run(), synthetic_run(count=1, event=1000)]
        before = deepcopy(runs)
        figures = self.figures(runs)
        for figure in figures.values():
            figure.canvas.draw()
        self.assertEqual(runs, before)


if __name__ == "__main__":
    unittest.main()
