"""Small, resumable loss histories saved alongside training checkpoints."""

import json
from pathlib import Path


def _write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf-8")
    temporary.replace(path)


class TrainingMetrics:
    """Keep only history before the checkpoint from which training resumes.

    A run may log steps after its latest saved checkpoint. Dropping that tail
    prevents failed attempts from appearing as completed measurements on resume.
    This logger does not import W&B or consume random numbers.
    """

    def __init__(self, run_dir, config, *, start_step, enabled):
        self.enabled = enabled
        self.stream = None
        if not enabled:
            return
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.end_step = config["end_step"]
        history = self.run_dir / "history.jsonl"
        retained = []
        if start_step and history.exists():
            for line in history.read_text(encoding="utf-8").splitlines():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    # An abrupt process stop can leave an unfinished last line.
                    continue
                if isinstance(row.get("optimizer_step"), int) and row["optimizer_step"] < start_step:
                    retained.append(json.dumps(row) + "\n")
        temporary = history.with_suffix(".jsonl.tmp")
        temporary.write_text("".join(retained), encoding="utf-8")
        temporary.replace(history)
        _write_json(self.run_dir / "training_metrics_config.json", config)
        self._summary(False, start_step)
        self.stream = history.open("a", encoding="utf-8", buffering=1)

    def log(self, row):
        if self.stream is not None:
            self.stream.write(json.dumps(row) + "\n")

    def _summary(self, completed_training, last_completed_step):
        _write_json(self.run_dir / "training_metrics_summary.json", {
            "completed_training": completed_training,
            "last_completed_step": last_completed_step,
            "end_step": self.end_step,
        })

    def finish(self, *, completed_training, last_completed_step):
        if not self.enabled:
            return
        if self.stream is not None:
            self.stream.close()
            self.stream = None
        self._summary(completed_training, last_completed_step)
