"""Exercise code snapshots and notebook generation without Colab or credentials."""

import ast
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

from colab.workspace import make_snapshot, run_module, write_code_zip


ROOT = Path(__file__).resolve().parents[1]


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT, prefix="test-colab-workspace-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source"
        self.source.mkdir()

    def test_snapshot_runs_saved_edits_without_mutating_previous_run(self):
        script = self.source / "experiment.py"
        script.write_text('print("first version")\n', encoding="utf-8")
        first = make_snapshot(self.source, self.root / "local", self.root / "archives")
        script.write_text('print("second version")\n', encoding="utf-8")
        second = make_snapshot(self.source, self.root / "local", self.root / "archives")
        output = io.StringIO()
        with redirect_stdout(output):
            run_module(first, "experiment")
            run_module(second, "experiment")
        self.assertEqual(output.getvalue().splitlines(), ["first version", "second version"])
        with ZipFile(self.root / "archives" / f"{first.name}.zip") as archive:
            self.assertIn(b"first version", archive.read("experiment.py"))

    def test_upload_archive_contains_code_not_data_credentials_or_outputs(self):
        for filename in ("train.py", "pyproject.toml", ".python-version", ".env", "notes.md",
                         "data/tokens.bin", ".git/config", ".venv/lib/old.py", "plots/plot.py"):
            path = self.source / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("example", encoding="utf-8")
        archive_path = write_code_zip(self.source, self.root / "upload.zip", prefix="CS312")
        with ZipFile(archive_path) as archive:
            self.assertEqual(set(archive.namelist()),
                             {"CS312/train.py", "CS312/pyproject.toml", "CS312/.python-version"})

    def test_notebook_copies_match_and_python_cells_compile(self):
        source = (ROOT / "colab" / "A1_Colab.ipynb").read_bytes()
        self.assertEqual(source, (ROOT / "colab_notebooks" / "A1_Colab.ipynb").read_bytes())
        notebook = json.loads(source)
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                ast.parse("".join(cell["source"]))
                self.assertEqual(cell["outputs"], [])


if __name__ == "__main__":
    unittest.main()
