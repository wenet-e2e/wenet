import runpy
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
