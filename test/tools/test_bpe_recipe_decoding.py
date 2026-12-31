import subprocess
from pathlib import Path

import pytest

# Writes the plain text that recognize.py writes, for the keys of the test data
RECOGNIZE_STUB = """
import argparse
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--test_data", required=True)
parser.add_argument("--result_dir", required=True)
parser.add_argument("--modes", nargs="+")
args, _ = parser.parse_known_args()
key = Path(args.test_data).read_text().strip()
for mode in args.modes:
    result = Path(args.result_dir) / mode
    result.mkdir(parents=True, exist_ok=True)
    (result / "text").write_text(f"{key} HELLO WORLD\\n")
"""


@pytest.mark.parametrize("recipe, model_dir, test_sets", [
    ("gigaspeech/s0", "exp/sp_spec_aug", ["test"]),
    ("librispeech/rnnt", "exp/conformer_transducer",
     ["test_clean", "test_other", "dev_clean", "dev_other"]),
])
def test_decoding_stage(tmp_path, recipe, model_dir, test_sets):
    root = Path(__file__).resolve().parents[2]
    run = root / "examples" / recipe / "run.sh"
    (tmp_path / "path.sh").symlink_to(run.parent / "path.sh")
    (tmp_path / "tools").symlink_to(root / "tools", target_is_directory=True)
    (tmp_path / "wenet/bin").mkdir(parents=True)
    (tmp_path / "wenet/bin/recognize.py").write_text(RECOGNIZE_STUB)
    # The scoring of GigaSpeech needs sclite
    scoring = tmp_path / "local/gigaspeech_scoring.py"
    scoring.parent.mkdir()
    scoring.write_text("#!/bin/sh\n")
    scoring.chmod(0o755)
    for name in test_sets:
        data = tmp_path / "data" / name
        data.mkdir(parents=True)
        (data / "data.list").write_text("utt\n")
        (data / "text").write_text("utt HELLO WORLD\n")

    subprocess.run([
        "bash", str(run), "--stage", "5", "--stop_stage", "5",
        "--average_checkpoint", "false", "--decode_modes", "ctc_greedy_search"
    ], cwd=tmp_path, check=True)

    for name in test_sets:
        result = tmp_path / model_dir / name / "ctc_greedy_search"
        assert (result / "text").read_text() == "utt HELLO WORLD\n"
        assert "Overall -> 0.00 % N=2 C=2" in (result / "wer").read_text()
        if recipe == "gigaspeech/s0":
            assert (result / "hyp").read_text() == "HELLO WORLD (utt)\n"
