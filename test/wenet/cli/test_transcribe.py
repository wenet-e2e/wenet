import sys
from importlib.util import find_spec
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


class PeriodAfterEveryWord(torch.nn.Module):
    """Stand-in for the punctuation model: predicts id 3 for every word"""

    def forward(self, x: torch.Tensor,
                lens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        log_probs = torch.zeros(x.size(0), x.size(1), 6)
        log_probs[:, :, 3] = 1.0
        return log_probs, lens


@pytest.mark.parametrize("own_punc_dir", [True, False])
def test_punc_option(tmp_path, monkeypatch, capsys, own_punc_dir):
    torch.jit.script(PeriodAfterEveryWord()).save(str(tmp_path / "final.zip"))
    (tmp_path / "units.txt").write_text("<blank> 0\n<unk> 1\n")
    (tmp_path / "jieba_usr_dict").write_text("")
    model = SimpleNamespace(transcribe=lambda wav: SimpleNamespace(
        text="hello world"))
    monkeypatch.setattr(transcribe, "load_model", lambda *a, **kw: model)
    monkeypatch.setattr(Hub, "download_model", lambda name: str(tmp_path))
    argv = ["wenet", "--punc", "audio.wav"]
    if own_punc_dir:
        argv += ["-pm", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv)

    transcribe.main()

    assert capsys.readouterr().out == " hello。 world。\n"


@pytest.mark.parametrize("text, expected", [
    ("in 365 days", " in 365 days"),
    ("how are you?", " how are you?"),
    ("play b2b 5", " play b2b 5"),
    ("in 5天", " in 5天"),
    ("一年365天", "一年365天"),
    ("有 3 个", "有3个"),
])
def test_punc_keeps_space_between_ascii_words(tmp_path, monkeypatch, text,
                                              expected):
    torch.jit.script(PeriodAfterEveryWord()).save(str(tmp_path / "final.zip"))
    (tmp_path / "units.txt").write_text("<blank> 0\n<unk> 1\n")
    (tmp_path / "jieba_usr_dict").write_text("")
    punc = transcribe.load_punc_model(str(tmp_path))
    # one word per character, as jieba may not be installed
    monkeypatch.setattr("wenet.cli.punc_model.jieba.cut",
                        lambda text, HMM: list(text), raising=False)

    assert punc(text).replace("。", "") == expected
