"""Copy editable Drive code into a fresh Colab execution directory."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile


EXCLUDED_DIRS = {"data", "cache", "ckpts", "plots", "results", "wandb", "__pycache__"}
PROJECT_FILES = {"pyproject.toml", "uv.lock", ".python-version"}


def source_files(root):
    """Only Python and dependency files travel with an experiment, never keys/data."""
    root = Path(root)
    for directory, names, files in os.walk(root):
        names[:] = sorted(name for name in names
                          if not name.startswith(".") and name not in EXCLUDED_DIRS)
        for name in sorted(files):
            path = Path(directory) / name
            if path.suffix == ".py" or name in PROJECT_FILES:
                yield path.relative_to(root)


def write_code_zip(source, destination, *, prefix=""):
    source, destination = Path(source), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(destination, "w", ZIP_DEFLATED) as archive:
        for relative in source_files(source):
            archive.write(source / relative, (Path(prefix) / relative).as_posix())
    return destination


def make_snapshot(source, local_root, archive_dir=None):
    """A running experiment never reads later edits from the Drive work directory."""
    source = Path(source)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:8]
    snapshot = Path(local_root) / stamp
    snapshot.mkdir(parents=True)
    for relative in source_files(source):
        destination = snapshot / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / relative, destination)
    if archive_dir is not None:
        write_code_zip(snapshot, Path(archive_dir) / f"{stamp}.zip")
    return snapshot


def run_module(repo, module, *arguments, env=None):
    """Stream output from a fresh interpreter; stopping the cell also stops it."""
    command = [sys.executable, "-u", "-m", module, *map(str, arguments)]
    with subprocess.Popen(command, cwd=repo, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
            status = process.wait()
        except KeyboardInterrupt:
            process.terminate()
            raise
    if status:
        raise subprocess.CalledProcessError(status, command)
