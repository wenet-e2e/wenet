import subprocess
from pathlib import Path

import pytest


def _option(calls, script, name):
    """Value of an option in the only recorded call of a script"""
    (call, ) = [c.split() for c in calls if c.startswith(f"wenet/bin/{script}")]
    return call[call.index(name) + 1]


@pytest.mark.parametrize("recipe, decode_stage", [
    ("aishell/paraformer", 2),
    ("aishell/sensevoice", 2),
    ("wenetspeech/paraformer", 2),
    ("wenetspeech/s0", 5),
    ("wenetspeech/whisper", 2),
])
def test_export_uses_the_averaged_checkpoint(tmp_path, recipe, decode_stage):
    root = Path(__file__).resolve().parents[2]
    run = root / "examples" / recipe / "run.sh"
    (tmp_path / "path.sh").symlink_to(run.parent / "path.sh")
    (tmp_path / "tools").symlink_to(root / "tools", target_is_directory=True)
    # path.sh puts the working directory first in PATH, so the recipe calls
    # this instead of Python
    log = tmp_path / "calls"
    python = tmp_path / "python"
    python.write_text(f'#!/bin/bash\necho "$*" >> "{log}"\n')
    python.chmod(0o755)

    for stage in (decode_stage, decode_stage + 1):
        # Scoring fails as nothing is decoded, only the calls matter here
        subprocess.run([
            "bash", str(run), "--stage", str(stage), "--stop_stage", str(stage)
        ], cwd=tmp_path)

    calls = log.read_text().splitlines()
    averaged = _option(calls, "average_model.py", "--dst_model")
    exported = _option(calls, "export_jit.py", "--checkpoint")
    assert exported == averaged
