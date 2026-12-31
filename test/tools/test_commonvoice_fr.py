import os
import subprocess
import sys
from pathlib import Path

import yaml


def test_stage_four_reports_training_failure(tmp_path):
    root = Path(__file__).resolve().parents[2]
    recipe = root / "examples/commonvoice/fr"
    for name in ("path.sh", "tools", "wenet", "conf"):
        (tmp_path / name).symlink_to(recipe / name)
    train = tmp_path / "data/train"
    train.mkdir(parents=True)
    (train / "global_cmvn").symlink_to(root / "test/resources/global_cmvn")

    # Run one real trainer without rendezvous. Leave the stage 2 dictionary
    # absent so tokenizer initialization fails before distributed setup.
    command = """
    torchrun() {
        while [[ $1 == --* ]]; do shift; done
        "$PYTHON" "$@"
    }
    source "$1" --stage 4 --stop_stage 4
    """
    result = subprocess.run(
        ["bash", "-c", command, "bash", str(recipe / "run.sh")],
        cwd=tmp_path,
        env=dict(os.environ, PYTHON=sys.executable, PYTHONPATH=str(root)),
        capture_output=True,
        text=True,
    )
    assert "unrecognized arguments" not in result.stderr, result.stderr
    assert "FileNotFoundError" in result.stderr, result.stderr
    assert "data/lang_char_/train_unigram5000_units.txt" in result.stderr
    assert result.returncode != 0

    config = yaml.safe_load((tmp_path / "conf/train_conformer.yaml").read_text())
    assert config["tokenizer"] == "bpe"
    assert config["tokenizer_conf"]["bpe_path"] == "data/lang_char_/train_unigram5000.model"
    assert config["cmvn"] == "global_cmvn"
    assert (tmp_path / config["cmvn_conf"]["cmvn_file"]).read_bytes() == (
        train / "global_cmvn").read_bytes()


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
    (result / "text").write_text(f"{key} BONJOUR MONDE\\n")
"""


def test_decoding_stage(tmp_path):
    root = Path(__file__).resolve().parents[2]
    recipe = root / "examples/commonvoice/fr"
    for name in ("path.sh", "tools"):
        (tmp_path / name).symlink_to(recipe / name)
    bin_dir = tmp_path / "wenet/bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "recognize.py").write_text(RECOGNIZE_STUB)
    # run.sh always averages, only the decoding matters here
    (bin_dir / "average_model.py").write_text("")
    data = tmp_path / "data/test"
    data.mkdir(parents=True)
    (data / "data.list").write_text("utt\n")
    (data / "text").write_text("utt BONJOUR MONDE\n")

    subprocess.run([
        "bash", str(recipe / "run.sh"), "--stage", "5", "--stop_stage", "5"
    ], cwd=tmp_path, check=True)

    for mode in ("attention", "attention_rescoring"):
        result = tmp_path / "exp/conformer/test" / mode
        assert (result / "text").read_text() == "utt BONJOUR MONDE\n"
        assert "Overall -> 0.00 % N=2 C=2" in (result / "wer").read_text()
