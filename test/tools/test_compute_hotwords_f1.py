import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("reference, prediction", [
    ("alice", "bob"),
    ("alice", "unknown"),
    ("alice", ""),
    ("unknown", "bob"),
    ("unknown", "unknown"),
])
def test_hotwords_no_matches(tmp_path, reference, prediction):
    script = (Path(__file__).resolve().parents[2] /
              "runtime/gpu/scripts/compute_hotwords_f1.py")
    words = tmp_path / "words.yaml"
    words.write_text("alice: 100\nbob: 100\n", encoding="utf-8")
    label = tmp_path / "label"
    label.write_text(f"a\t{reference}\nb\t{reference}\n", encoding="utf-8")
    first = tmp_path / "first"
    first.write_text(f"a\t{prediction}\nb\t{prediction}\n", encoding="utf-8")
    second = tmp_path / "second"
    second.write_text("a\talice\nb\tunknown\n", encoding="utf-8")

    output = subprocess.check_output([
        sys.executable, str(script), "--label", str(label),
        "--preds", f"{first};{second}", "--hotword", str(words)
    ], text=True)
    # A failed recognition should not prevent scoring subsequent files.
    zero = "acc=0.0, recall=0.0, f1=0.0"
    partial = "acc=1.0, recall=0.5, f1=0.6666666666666666"
    expected = partial if reference == "alice" else zero
    assert output.splitlines() == [f"[{first}] {zero}", f"[{second}] {expected}"]
