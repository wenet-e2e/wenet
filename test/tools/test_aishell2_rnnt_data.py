import subprocess
from pathlib import Path


def test_stage_zero_reads_the_training_corpus(tmp_path):
    root = Path(__file__).resolve().parents[2]
    recipe = root / "examples/aishell2/rnnt"
    (tmp_path / "path.sh").symlink_to(recipe / "path.sh")
    (tmp_path / "tools").symlink_to(root / "tools", target_is_directory=True)
    # Record the arguments instead of preparing the data
    log = tmp_path / "calls"
    prepare = tmp_path / "local/prepare_data.sh"
    prepare.parent.mkdir()
    prepare.write_text(f'#!/bin/bash\necho "$*" >> "{log}"\n')
    prepare.chmod(0o755)

    subprocess.run([
        "bash", str(recipe / "run.sh"), "--stage", "0", "--stop_stage", "0"
    ], cwd=tmp_path, check=True)

    # <corpus-data-dir> <tmp-dir> <output-dir>
    calls = [line.split() for line in log.read_text().splitlines()]
    assert [call[1:] for call in calls] == [
        ["data/local/train", "data/train"],
        ["data/local/dev", "data/dev"],
        ["data/local/test", "data/test"],
    ]
    for corpus, _, _ in calls:
        assert corpus.startswith("/")
