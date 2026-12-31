import subprocess
from pathlib import Path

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
    (result / "text").write_text(f"{key} sil ah\\n")
"""


def test_decoding_stage(tmp_path):
    root = Path(__file__).resolve().parents[2]
    run = root / "examples/timit/s0/run.sh"
    (tmp_path / "path.sh").symlink_to(run.parent / "path.sh")
    (tmp_path / "tools").symlink_to(root / "tools", target_is_directory=True)
    (tmp_path / "wenet/bin").mkdir(parents=True)
    (tmp_path / "wenet/bin/recognize.py").write_text(RECOGNIZE_STUB)
    data = tmp_path / "data/test"
    data.mkdir(parents=True)
    (data / "data.list").write_text("utt\n")
    (data / "text").write_text("utt sil ah\n")

    subprocess.run([
        "bash", str(run), "--stage", "5", "--stop_stage", "5",
        "--average_checkpoint", "false"
    ], cwd=tmp_path, check=True)

    for mode in ("ctc_greedy_search", "ctc_prefix_beam_search", "attention",
                 "attention_rescoring"):
        result = tmp_path / "exp/transformer_phn_5k_acc4_bs16/test" / mode
        assert (result / "text").read_text() == "utt sil ah\n"
        assert "Overall -> 0.00 % N=2 C=2" in (result / "wer").read_text()
