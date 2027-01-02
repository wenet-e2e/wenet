import shlex
import sys
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from typing import Tuple

import pytest
import torch

with pytest.MonkeyPatch.context() as mp:
    if find_spec("jieba") is None:
        # jieba is not part of requirements.txt, and it segments Chinese only
        mp.setitem(sys.modules, "jieba",
                   SimpleNamespace(load_userdict=lambda path: None))
    from wenet.cli import transcribe
from wenet.cli.hub import Hub  # noqa: E402


def test_python_package_cli_example(monkeypatch):
    guide = Path(__file__).resolve().parents[3] / "docs/python_package.md"
    lines = guide.read_text(encoding="utf-8").splitlines()
    command = next(line for line in lines if line.startswith("wenet "))
    monkeypatch.setattr(sys, "argv", shlex.split(command))

    args = transcribe.get_args()
    assert args.model == "wenetspeech"
    assert args.audio_file == "audio.wav"


class PeriodAfterEveryWord(torch.nn.Module):
    """Stand-in for the punctuation model: predicts id 3 for every word"""

    def forward(self, x: torch.Tensor,
                lens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        log_probs = torch.zeros(x.size(0), x.size(1), 6)
        log_probs[:, :, 3] = 1.0
        return log_probs, lens


@pytest.fixture
def punc_model_dir(tmp_path):
    torch.jit.script(PeriodAfterEveryWord()).save(str(tmp_path / "final.zip"))
    (tmp_path / "units.txt").write_text("<blank> 0\n<unk> 1\n")
    (tmp_path / "jieba_usr_dict").write_text("")
    return tmp_path


@pytest.fixture
def punc_model(punc_model_dir, monkeypatch):
    punc = transcribe.load_punc_model(str(punc_model_dir))
    # one word per character, as jieba may not be installed
    monkeypatch.setattr("wenet.cli.punc_model.jieba.cut",
                        lambda text, HMM: list(text), raising=False)
    return punc


@pytest.mark.parametrize("punc_dir_option",
                         [None, "-pm", "--punc_model_dir"])
def test_punc_option(punc_model_dir, monkeypatch, capsys,
                     punc_dir_option):
    model = SimpleNamespace(transcribe=lambda wav: SimpleNamespace(
        text="hello world"))
    monkeypatch.setattr(transcribe, "load_model", lambda *a, **kw: model)
    monkeypatch.setattr(Hub, "download_model",
                        lambda name: str(punc_model_dir))
    argv = ["wenet", "--punc", "audio.wav"]
    if punc_dir_option is not None:
        argv += [punc_dir_option, str(punc_model_dir)]
    monkeypatch.setattr(sys, "argv", argv)

    transcribe.main()

    assert capsys.readouterr().out == " hello。 world。\n"


@pytest.mark.parametrize("text, expected", [
    ("in 365 days", " in 365 days"),
    ("how are you?", " how are you?"),
    ("play b2b 5", " play b2b 5"),
    ("in 5天", " in 5天"),
    ("t 3航站楼", " t 3航站楼"),
    ("一年365天", "一年365天"),
    ("有 3 个", "有3个"),
    ("你好 365 days", "你好365 days"),
    ("in 365 days, too", " in 365 days, too"),
])
def test_punc_keeps_space_between_ascii_words(punc_model, text, expected):
    assert punc_model(text).replace("。", "") == expected


@pytest.mark.parametrize("text, expected", [
    ("in 365 days", " in。 365。 days。"),
    ("how are you?", " how。 are。 you?。"),
    ("in 5天", " in。 5。天。"),
    ("有 3 个", "有。3。个。"),
])
def test_punc_keeps_punctuation_after_its_word(punc_model, text, expected):
    assert punc_model(text) == expected


def test_punc_batch(punc_model):
    assert punc_model.add_punc_batch(["in 365 days", "how are you?"]) == [
        " in。 365。 days。", " how。 are。 you?。"
    ]


@pytest.mark.parametrize("text", ["", " ", "   ", "\t\n"])
def test_punc_empty_text(punc_model, monkeypatch, text):
    def fail_on_empty(texts):
        raise AssertionError("the model should not run on empty text")

    monkeypatch.setattr(punc_model, "add_punc_batch", fail_on_empty)
    assert punc_model(text) == ""


def test_split_words(punc_model):
    assert punc_model.split_words("in 365 days") == ["in", "365", "days"]
