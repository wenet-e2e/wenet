import runpy
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("script", ["compute-wer.py", "compute-cer.py"])
def test_reuse_alignment_space_across_utterances(script):
    path = Path(__file__).resolve().parents[2] / "tools" / script
    calculator = runpy.run_path(str(path))["Calculator"]
    scorer = calculator()

    for ref, hyp in [("abcde", "a"), ("a", "abcde"), ("", "ab"),
                     ("abc", ""), ("", ""), ("abc", "axc")]:
        result = scorer.calculate(list(ref), list(hyp))
        assert result == calculator().calculate(list(ref), list(hyp))

    # Only the first two rows were needed for the long hypothesis.
    assert len(scorer.space[-1]) == 2


@pytest.mark.parametrize("script", ["compute-wer.py", "compute-cer.py"])
def test_utf8_cluster(script, tmp_path):
    path = Path(__file__).resolve().parents[2] / "tools" / script
    text = tmp_path / "text"
    text.write_text("utt 봄 눈\n", encoding="utf-8")
    cluster = tmp_path / "cluster"
    cluster.write_text("<Keyword> 봄 </Keyword>\n", encoding="utf-8")

    output = subprocess.check_output([
        sys.executable, str(path), "--char=0", "--v=1", f"--cluster={cluster}",
        str(text), str(text)
    ], text=True)

    assert "Keyword -> 0.00 % N=1 C=1 S=0 D=0 I=0" in output.splitlines()
