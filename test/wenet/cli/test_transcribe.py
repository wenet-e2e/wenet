import math
import shlex
import sys
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from typing import Tuple

import pytest
import sentencepiece as spm
import torch

with pytest.MonkeyPatch.context() as mp:
    if find_spec("jieba") is None:
        # jieba is not part of requirements.txt, and it segments Chinese only
        mp.setitem(sys.modules, "jieba",
                   SimpleNamespace(load_userdict=lambda path: None))
    from wenet.cli import transcribe

from wenet.cli.hub import Hub  # noqa: E402
from wenet.models.transformer.asr_model import ASRModel  # noqa: E402
from wenet.models.transformer.ctc import CTC  # noqa: E402
from wenet.models.transformer.decoder import BiTransformerDecoder  # noqa: E402
from wenet.text.bpe_tokenizer import BpeTokenizer  # noqa: E402
from wenet.text.char_tokenizer import CharTokenizer  # noqa: E402
from wenet.text.sentencepiece_tokenizer import \
    SentencepieceTokenizer  # noqa: E402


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
    model = SimpleNamespace(transcribe=lambda *args: SimpleNamespace(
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


@pytest.fixture
def asr_model(monkeypatch):
    """One frame of speech. CTC likes a > b > c, the left to right decoder
    b > c > a, and the right to left decoder does not care."""
    model = ASRModel(5, torch.nn.Identity(),
                     BiTransformerDecoder(5, 4, 1, 4, 1, 1), CTC(5, 4))
    ctc_probs = torch.tensor([[[0.05, 0.5, 0.4, 0.05, 1e-6]]]).log()
    decoder_out = torch.tensor([-9.0, -2.0, -0.5, -1.0, 0.0])

    def forward_attention_decoder(hyps, hyps_lens, encoder_out,
                                  reverse_weight):
        out = decoder_out.expand(*hyps.shape, -1)
        return out, torch.zeros_like(out)

    monkeypatch.setattr(model, "_forward_encoder", lambda *args:
                        (torch.zeros(1, 1, 4), torch.ones(1, 1, 1).bool()))
    monkeypatch.setattr(model, "ctc_logprobs", lambda *args: ctc_probs)
    monkeypatch.setattr(model, "forward_attention_decoder",
                        forward_attention_decoder)
    model.compute_feature = lambda wav: torch.zeros(1, 4)
    model.tokenizer = CharTokenizer({
        "<blank>": 0,
        "a": 1,
        "b": 2,
        "c": 3,
        "<sos/eos>": 4
    })
    return model


@pytest.mark.parametrize("options, expected", [
    ([], "b"),
    (["--beam", "1"], "a"),
    (["--context_path"], "c"),
    (["--context_score", "0", "--context_path"], "b"),
])
def test_beam_and_context_options(asr_model, monkeypatch, tmp_path, capsys,
                                  options, expected):
    if "--context_path" in options:
        context_path = tmp_path / "context.txt"
        context_path.write_text("c\n")
        options = options + [str(context_path)]
    monkeypatch.setattr(transcribe, "load_model", lambda *a, **kw: asr_model)
    monkeypatch.setattr(sys, "argv", ["wenet", "audio.wav"] + options)

    transcribe.main()

    assert capsys.readouterr().out == expected + "\n"


def test_rescoring_weights(asr_model):
    result = asr_model.transcribe("audio.wav")
    assert result.score == pytest.approx(0.5 * -0.5 + 0.3 * math.log(0.4))


def test_transcribe_without_grad(asr_model, monkeypatch):
    grad_enabled = []
    decode = asr_model.decode

    def spy(*args, **kwargs):
        grad_enabled.append(torch.is_grad_enabled())
        return decode(*args, **kwargs)

    monkeypatch.setattr(asr_model, "decode", spy)
    asr_model.transcribe("audio.wav")
    assert grad_enabled == [False]


@pytest.fixture(scope="module")
def lowercase_sentencepiece(tmp_path_factory):
    prefix = str(tmp_path_factory.mktemp("sp") / "lower")
    sentences = ["hello world", "hello there", "the whole world"] * 10
    spm.SentencePieceTrainer.train(sentence_iterator=iter(sentences),
                                   model_prefix=prefix,
                                   vocab_size=20,
                                   hard_vocab_limit=False,
                                   minloglevel=2)
    return SentencepieceTokenizer(prefix + ".model")


@pytest.mark.parametrize("name", ["bpe", "sentencepiece"])
def test_context_uses_the_tokenizer_of_the_model(monkeypatch, tmp_path, capsys,
                                                 lowercase_sentencepiece,
                                                 name):
    tokenizer = lowercase_sentencepiece
    if name == "bpe":
        tokenizer = BpeTokenizer(
            "test/resources/librispeech.train_960_unigram5000.bpemodel",
            "test/resources/librispeech.words.txt")
    model = SimpleNamespace(
        tokenizer=tokenizer,
        transcribe=lambda wav, beam_size, context_graph: SimpleNamespace(
            text=str(context_graph.context_list)))
    context_path = tmp_path / "context.txt"
    context_path.write_text("hello world\n")
    monkeypatch.setattr(transcribe, "load_model", lambda *a, **kw: model)
    monkeypatch.setattr(
        sys, "argv",
        ["wenet", "audio.wav", "--context_path",
         str(context_path)])

    transcribe.main()

    tokens, ids = tokenizer.tokenize("hello world")
    assert "<unk>" not in tokens
    assert capsys.readouterr().out == "{}\n".format([ids])
