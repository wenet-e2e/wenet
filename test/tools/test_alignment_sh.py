import json
import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize("output", [None, "custom list.data"])
def test_alignment_prepares_input_list(tmp_path, output):
    root = Path(__file__).resolve().parents[2]
    (tmp_path / "tools").symlink_to(root / "tools")
    (tmp_path / "path.sh").symlink_to(root / "examples/aishell/s0/path.sh")
    data = tmp_path / "data/test"
    data.mkdir(parents=True)
    (data / "wav.scp").write_text("utt sample.wav\n")
    (data / "text").write_text("utt hello\n")

    cmd = ["bash", "tools/alignment.sh", "--stage", "-1", "--stop_stage", "-1"]
    if output is not None:
        cmd.extend(["--ali_format", output])
    subprocess.run(cmd, cwd=tmp_path, check=True)

    manifest = tmp_path / (output or "ali_format.data")
    assert json.loads(manifest.read_text()) == {
        "key": "utt",
        "wav": "sample.wav",
        "txt": "hello",
    }
