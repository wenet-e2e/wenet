import subprocess
from pathlib import Path


def test_stage_two_stops_on_recognition_failure(tmp_path):
    root = Path(__file__).resolve().parents[2]
    recipe = root / "examples/wenetspeech/paraformer"
    (tmp_path / "path.sh").symlink_to(recipe / "path.sh")
    (tmp_path / "tools").symlink_to(root / "tools", target_is_directory=True)
    # Leave wenet/bin/recognize.py absent so Python fails before loading a model.
    result = subprocess.run([
        "bash", "-x", str(recipe / "run.sh"), "--stage", "2", "--stop-stage",
        "2", "--average-checkpoint", "false"
    ], cwd=tmp_path, capture_output=True, text=True)

    assert result.returncode != 0
    assert "python wenet/bin/recognize.py" in result.stderr
    assert "--test_data data/test_net/data.list" in result.stderr
    assert "--result_dir exp/finetune_paraformer_dynamic/test_net_" in result.stderr
    assert "compute-wer.py" not in result.stderr
    assert "data/test_meeting/data.list" not in result.stderr
