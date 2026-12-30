import json
import subprocess
from pathlib import Path


def test_stage_three_writes_raw_data_lists(tmp_path):
    root = Path(__file__).resolve().parents[2]
    recipe = root / "examples/aishell4/s0"
    (tmp_path / "path.sh").symlink_to(recipe / "path.sh")
    (tmp_path / "tools").symlink_to(root / "tools", target_is_directory=True)
    splits = ("aishell4_train", "aishell4_test")
    for split in splits:
        data = tmp_path / "data" / split
        data.mkdir(parents=True)
        (data / "wav.scp").write_text("rec meeting.wav\n")
        (data / "segments").write_text(f"{split} rec 0.5 1.5\n")
        (data / "text").write_text(f"{split} hello\n")

    subprocess.run([
        "bash", str(recipe / "run.sh"), "--stage", "3", "--stop-stage", "3",
        "--data-type", "raw"
    ], cwd=tmp_path, check=True)

    for split in splits:
        manifest = tmp_path / "data" / split / "data.list"
        assert json.loads(manifest.read_text()) == {
            "key": split,
            "wav": "meeting.wav",
            "txt": "hello",
            "start": 0.5,
            "end": 1.5,
        }
