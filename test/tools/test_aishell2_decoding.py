import subprocess
from pathlib import Path


def test_decoding_reads_raw_data(tmp_path):
    root = Path(__file__).resolve().parents[2]
    recipe = root / "examples/aishell2/s0"
    (tmp_path / "path.sh").symlink_to(recipe / "path.sh")
    (tmp_path / "tools").symlink_to(root / "tools", target_is_directory=True)
    # path.sh puts the working directory first in PATH, so the recipe calls
    # this instead of Python
    log = tmp_path / "calls"
    python = tmp_path / "python"
    python.write_text(f'#!/bin/bash\necho "$*" >> "{log}"\n')
    python.chmod(0o755)

    # Scoring fails as nothing is decoded, only the call matters here
    subprocess.run([
        "bash", str(recipe / "run.sh"), "--stage", "5", "--stop_stage", "5",
        "--average_checkpoint", "false"
    ], cwd=tmp_path)

    calls = [line.split() for line in log.read_text().splitlines()]
    (recognize, ) = [c for c in calls if c[0] == "wenet/bin/recognize.py"]
    assert recognize[recognize.index("--data_type") + 1] == "raw"
