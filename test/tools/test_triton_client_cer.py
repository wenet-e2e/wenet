import os
import subprocess
import sys
from pathlib import Path

import pytest

# Just enough of the Triton client to answer every request with $HYP
GRPC_STUB = """
import os


class InferInput:
    def __init__(self, *args):
        pass

    def set_data_from_numpy(self, data):
        pass


class InferRequestedOutput:
    def __init__(self, name):
        pass


class Response:
    def as_numpy(self, name):
        return [os.environ["HYP"].encode("utf-8")]


class InferenceServerClient:
    def __init__(self, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def infer(self, *args, **kwargs):
        return Response()
"""


@pytest.mark.parametrize("hyp, cer", [
    ("", 1.0),
    ("AB", 0.5),
    ("ABCE", 0.25),
    ("ABCDEF", 0.5),
])
def test_client_divides_by_reference_length(tmp_path, hyp, cer):
    root = Path(__file__).resolve().parents[2]
    package = tmp_path / "tritonclient"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "grpc.py").write_text(GRPC_STUB)
    (package / "utils.py").write_text(
        "def np_to_triton_dtype(dtype):\n    return dtype\n")
    (tmp_path / "soundfile.py").write_text(
        "def read(path):\n    return [0.0], 16000\n")
    wavscp = tmp_path / "wav.scp"
    wavscp.write_text("utt\tutt.wav\n")
    trans = tmp_path / "text"
    trans.write_text("utt\tABCD\n")

    output = subprocess.check_output([
        sys.executable, str(root / "runtime/gpu/client/client.py"),
        f"--wavscp={wavscp}", f"--trans={trans}"
    ], env={**os.environ, "PYTHONPATH": str(tmp_path), "HYP": hyp}, text=True)

    assert output.splitlines()[-1] == f"CER is: {cer}"
