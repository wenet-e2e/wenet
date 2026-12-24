import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("fmt", ["id", "piece"])
def test_spm_round_trip(fmt):
    root = Path(__file__).resolve().parents[2]
    model = root / "test/resources/librispeech.train_960_unigram5000.bpemodel"
    text = "LIFE IS SHORT\n"
    encoded = subprocess.check_output(
        [sys.executable, root / "tools/spm_encode", "--model", model,
         "--output_format", fmt],
        input=text,
        text=True,
    )
    decoded = subprocess.check_output(
        [sys.executable, root / "tools/spm_decode", "--model", model,
         "--input_format", fmt],
        input=encoded,
        text=True,
    )
    assert decoded == text
