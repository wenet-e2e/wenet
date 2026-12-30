import json
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.fixture
def recipe(tmp_path):
    root = Path(__file__).resolve().parents[2]
    (tmp_path / "tools").symlink_to(root / "tools")
    (tmp_path / "path.sh").symlink_to(root / "examples/aishell/s0/path.sh")
    data = tmp_path / "data/test"
    data.mkdir(parents=True)
    (data / "wav.scp").write_text("utt sample.wav\n")
    (data / "text").write_text("utt hello\n")

    (tmp_path / "python").symlink_to(sys.executable)
    consumer = tmp_path / "wenet/bin/alignment.py"
    consumer.parent.mkdir(parents=True)
    consumer.write_text(
        "import argparse, pathlib\n"
        "p = argparse.ArgumentParser()\n"
        "p.add_argument('--input_file', required=True)\n"
        "args, _ = p.parse_known_args()\n"
        "pathlib.Path('called').write_text(args.input_file)\n"
        "pathlib.Path(args.input_file).read_bytes()\n")
    return tmp_path


@pytest.mark.parametrize("output", [None, "custom list.data", "two  spaces"])
def test_alignment_prepares_input_list(recipe, output):
    cmd = ["bash", "tools/alignment.sh", "--stage", "-1", "--stop_stage", "0"]
    if output is not None:
        cmd.extend(["--ali_format", output])
    subprocess.run(cmd, cwd=recipe, check=True)

    expected = output or "ali_format.data"
    assert (recipe / "called").read_text() == expected
    manifest = recipe / expected
    assert json.loads(manifest.read_text()) == {
        "key": "utt",
        "wav": "sample.wav",
        "txt": "hello",
    }


@pytest.mark.parametrize("stop", ["-1", "0"])
def test_alignment_stops_on_write_failure(recipe, stop):
    cmd = [
        "bash", "tools/alignment.sh", "--stage", "-1", "--stop_stage", stop,
        "--ali_format", "missing/list.data"
    ]
    result = subprocess.run(cmd, cwd=recipe)
    assert result.returncode != 0
    assert not (recipe / "called").exists()
