import importlib.util
import json
import multiprocessing
import os
import subprocess
import sys
from pathlib import Path

import pytest

# client.py defines its Pool worker inside __main__, which needs fork.
requires_fork = pytest.mark.skipif(
    "fork" not in multiprocessing.get_all_start_methods(),
    reason="client.py's pool worker requires the fork start method")

# Just enough of the Triton client to answer every request with $HYP, or
# with the transcript selected by the sample value for batch runs.
GRPC_STUB = """
import json
import os


class InferInput:
    def __init__(self, *args):
        self.data = None

    def set_data_from_numpy(self, data):
        self.data = data


class InferRequestedOutput:
    def __init__(self, name):
        pass


class Response:
    def __init__(self, text):
        self.text = text

    def as_numpy(self, name):
        return [self.text.encode("utf-8")]


class InferenceServerClient:
    def __init__(self, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def infer(self, model_name, inputs, **kwargs):
        if "HYP" in os.environ:
            transcript = os.environ["HYP"]
        else:
            sample = int(round(float(inputs[0].data[0][0])))
            transcripts = json.loads(os.environ["HYP_BY_SAMPLE"])
            transcript = transcripts[str(sample)]
        return Response(transcript)
"""

SAMPLE_FILE_STUB = """
def read(path):
    with open(path) as fh:
        return [float(fh.read())], 16000
"""


def _write_stubs(tmp_path):
    package = tmp_path / "tritonclient"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "grpc.py").write_text(GRPC_STUB)
    (package / "utils.py").write_text(
        "def np_to_triton_dtype(dtype):\n    return dtype\n")
    (tmp_path / "soundfile.py").write_text(SAMPLE_FILE_STUB)
    # Force fork on platforms such as macOS where spawn is the default.
    (tmp_path / "sitecustomize.py").write_text(
        "import multiprocessing\n"
        "if 'fork' in multiprocessing.get_all_start_methods():\n"
        "    multiprocessing.set_start_method('fork', force=True)\n")


def _run_client(tmp_path, env):
    root = Path(__file__).resolve().parents[2]
    return subprocess.check_output([
        sys.executable, str(root / "runtime/gpu/client/client.py"),
        f"--wavscp={tmp_path / 'wav.scp'}", f"--trans={tmp_path / 'text'}"
    ], env={**os.environ, "PYTHONPATH": str(tmp_path), **env}, text=True)


def _load_client_utils():
    path = Path(__file__).resolve().parents[2] / "runtime/gpu/client/utils.py"
    spec = importlib.util.spec_from_file_location("triton_client_utils", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@requires_fork
@pytest.mark.parametrize("hyp, cer", [
    ("", 1.0),
    ("AB", 0.5),
    ("ABCE", 0.25),
    ("ABCDEF", 0.5),
])
def test_client_divides_by_reference_length(tmp_path, hyp, cer):
    _write_stubs(tmp_path)
    (tmp_path / "utt.wav").write_text("0")
    (tmp_path / "wav.scp").write_text(f"utt\t{tmp_path / 'utt.wav'}\n")
    (tmp_path / "text").write_text("utt\tABCD\n")

    output = _run_client(tmp_path, {"HYP": hyp})

    assert output.splitlines()[-1] == f"CER is: {cer}"


@requires_fork
def test_client_cer_aggregates_reference_lengths(tmp_path):
    _write_stubs(tmp_path)
    for sample in (1, 2):
        (tmp_path / f"{sample}.wav").write_text(str(sample))
    (tmp_path / "wav.scp").write_text(
        f"utt1\t{tmp_path / '1.wav'}\n"
        f"utt2\t{tmp_path / '2.wav'}\n")
    (tmp_path / "text").write_text("utt1\tABCD\nutt2\tAB\n")
    hyps = {"1": "AB", "2": "ABCDEF"}

    output = _run_client(tmp_path, {"HYP_BY_SAMPLE": json.dumps(hyps)})

    # ABCD->AB deletes 2 characters, AB->ABCDEF inserts 4, denominator 4+2.
    assert output.splitlines()[-1] == "CER is: 1.0"


def test_cal_cer_aggregates_reference_lengths():
    utils = _load_client_utils()
    refs = ["ABCD", "AB", "你好"]
    hyps = ["AB", "ABCDEF", "你"]

    # 2 deletions + 4 insertions + 1 deletion over 4 + 2 + 2 references.
    assert utils.cal_cer(refs, hyps) == 7 / 8


def test_cal_cer_matches_compute_cer(tmp_path):
    root = Path(__file__).resolve().parents[2]
    (tmp_path / "ref").write_text("utt1 ABCD\nutt2 AB\n", encoding="utf-8")
    (tmp_path / "hyp").write_text("utt1 AB\nutt2 ABCDEF\n", encoding="utf-8")
    output = subprocess.check_output([
        sys.executable, str(root / "tools/compute-cer.py"), "--v=0",
        str(tmp_path / "ref"), str(tmp_path / "hyp")
    ], text=True)
    rate = float(output.split("Overall -> ")[1].split(" %")[0])

    assert _load_client_utils().cal_cer(
        ["ABCD", "AB"], ["AB", "ABCDEF"]) == rate / 100


@pytest.mark.parametrize("refs, hyps", [
    ([], []),
    ([""], [""]),
    ([""], ["ABC"]),
    (["", ""], ["A", ""]),
])
def test_cal_cer_empty_references(refs, hyps):
    utils = _load_client_utils()

    assert utils.cal_cer(refs, hyps) == 0.0
