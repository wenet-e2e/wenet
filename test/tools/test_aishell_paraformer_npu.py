import subprocess
from pathlib import Path

# Writes the plain text that recognize.py writes
RECOGNIZE_STUB = """
import argparse
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--result_dir", required=True)
parser.add_argument("--modes", nargs="+")
args, _ = parser.parse_known_args()
for mode in args.modes:
    result = Path(args.result_dir) / mode
    result.mkdir(parents=True, exist_ok=True)
    (result / "text").write_text("utt HELLO WORLD\\n")
"""


def test_decoding_is_scored_against_the_transcripts(tmp_path):
    root = Path(__file__).resolve().parents[2]
    run = root / "examples/aishell/paraformer/run_npu.sh"
    (tmp_path / "path.sh").symlink_to(run.parent / "path.sh")
    (tmp_path / "tools").symlink_to(root / "tools", target_is_directory=True)
    (tmp_path / "wenet/bin").mkdir(parents=True)
    (tmp_path / "wenet/bin/recognize.py").write_text(RECOGNIZE_STUB)
    data = tmp_path / "data/test"
    data.mkdir(parents=True)
    (data / "data.list").write_text(
        '{"key": "utt", "wav": "utt.wav", "txt": "HELLO WORLD"}\n')
    (data / "text").write_text("utt HELLO WORLD\n")

    subprocess.run([
        "bash", str(run), "--stage", "2", "--stop_stage", "2",
        "--average_checkpoint", "false", "--decode_modes", "ctc_greedy_search"
    ], cwd=tmp_path, check=True)

    (wer, ) = tmp_path.glob("exp/*/*/ctc_greedy_search/wer")
    assert "Overall -> 0.00 % N=2 C=2" in wer.read_text()
