import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from wenet.models.transformer.decoder import TransformerDecoder
from wenet.models.transformer.search import (DecodeResult,
                                             attention_beam_search,
                                             attention_rescoring,
                                             ctc_prefix_beam_search)
from wenet.utils.context_graph import ContextGraph

SYMBOL_TABLE = {'北': 1, '京': 2, '大': 3, '学': 4, '天': 5, '背': 6, '景': 7}
VOCAB_SIZE = len(SYMBOL_TABLE) + 3  # blank, sos, eos
CONTEXT_SCORE = 3.0
# 背景 is a little likelier than 北京 on the acoustic side
AMBIGUOUS_FRAMES = [{'背': 0.55, '北': 0.45}, {'景': 0.55, '京': 0.45}]


class UniformDecoderModel:
    """ The decoder has no opinion, only the ctc score decides """
    ignore_id = -1

    def sos_symbol(self):
        return VOCAB_SIZE - 2

    def eos_symbol(self):
        return VOCAB_SIZE - 1

    def forward_attention_decoder(self, hyps, hyps_lens, encoder_out,
                                  reverse_weight):
        return torch.zeros(hyps.size(0), hyps.size(1),
                           VOCAB_SIZE), torch.empty(0)


def build_graph(tmp_path, phrases):
    context_list = tmp_path / 'context.txt'
    context_list.write_text('\n'.join(phrases) + '\n', encoding='utf8')
    return ContextGraph(str(context_list),
                        SYMBOL_TABLE,
                        context_score=CONTEXT_SCORE)


def beam_search(frames, graph=None):
    probs = torch.full((1, len(frames), VOCAB_SIZE), 1e-6)
    for t, frame in enumerate(frames):
        for ch, prob in frame.items():
            probs[0, t, SYMBOL_TABLE[ch]] = prob
    return ctc_prefix_beam_search(probs.log(),
                                  torch.tensor([len(frames)]),
                                  beam_size=5,
                                  context_graph=graph)


def tokens(text):
    return [SYMBOL_TABLE[ch] for ch in text]


@pytest.mark.parametrize('frames', [
    [{'北': 1.0}, {'京': 1.0}],
    [{'北': 1.0}, {'京': 1.0}, {'天': 1.0}],
])
def test_matched_phrase_keeps_its_bonus(tmp_path, frames):
    graph = build_graph(tmp_path, ['北京'])

    plain = beam_search(frames)[0]
    biased = beam_search(frames, graph)[0]

    assert biased.tokens == plain.tokens
    assert biased.score == pytest.approx(plain.score + 2 * CONTEXT_SCORE)


def test_unfinished_phrase_does_not_beat_a_likelier_hypothesis(tmp_path):
    graph = build_graph(tmp_path, ['北京大学'])

    plain = beam_search(AMBIGUOUS_FRAMES)[0]
    biased = beam_search(AMBIGUOUS_FRAMES, graph)[0]

    assert list(biased.tokens) == tokens('背景')
    assert biased.score == pytest.approx(plain.score)
    assert biased.nbest_scores == sorted(biased.nbest_scores, reverse=True)


def test_unfinished_phrase_keeps_the_bonus_of_a_phrase_inside_it(tmp_path):
    graph = build_graph(tmp_path, ['北京', '北京大学'])
    frames = [{'北': 1.0}, {'京': 1.0}, {'大': 1.0}]

    plain = beam_search(frames)[0]
    biased = beam_search(frames, graph)[0]

    assert biased.score == pytest.approx(plain.score + 2 * CONTEXT_SCORE)


def test_attention_rescoring_sees_the_bonus(tmp_path):
    graph = build_graph(tmp_path, ['北京'])
    results = beam_search(AMBIGUOUS_FRAMES, graph)

    best = attention_rescoring(UniformDecoderModel(),
                               results,
                               torch.zeros(1, 2, 4),
                               torch.tensor([2]),
                               ctc_weight=0.5)[0]

    assert list(best.tokens) == tokens('北京')


@pytest.mark.parametrize('infos, expected', [
    (None, [[1, 2, 5, 7], [1, 2, 5, 7]]),
    ({'tasks': ['transcribe', 'translate'], 'langs': ['en', 'zh']},
     [[1, 2, 5, 7], [1, 3, 6, 7]]),
])
def test_whisper_rescoring_prefixes(infos, expected):
    prefixes = []

    class WhisperDecoder(UniformDecoderModel):
        special_tokens = dict(sot=1, transcribe=5, translate=6,
                              no_timestamps=7, eot=9)

        def forward_attention_decoder(self, hyps, *args):
            prefixes.append(hyps[:, :4].tolist())
            return super().forward_attention_decoder(hyps, *args)

    results = beam_search(AMBIGUOUS_FRAMES) * 2
    attention_rescoring(WhisperDecoder(), results, torch.zeros(2, 2, 4),
                        torch.tensor([2, 2]), infos=infos)
    assert prefixes == [[prefix] * len(result.nbest)
                        for prefix, result in zip(expected, results)]


@pytest.mark.parametrize('whisper', [False, True])
@pytest.mark.parametrize('reverse_weight', [0., 0.3])
def test_rescoring_uses_only_tokens_and_eos(whisper, reverse_weight):
    class Decoder(UniformDecoderModel):
        def forward_attention_decoder(self, hyps, *args):
            start = 3 if whisper else 0
            # Leave prefix and padding positions at -inf.
            out = torch.full((*hyps.shape, VOCAB_SIZE), -float('inf'))
            rev = out.clone()
            for scores in (out, rev):
                scores[0, start, self.eos_symbol()] = -0.5
                scores[1, start + 2, self.eos_symbol()] = -0.3
                scores[2, start:start + 4] = -2.
            out[1, start, 1] = -0.1
            out[1, start + 1, 2] = -0.2
            rev[1, start, 2] = -0.6
            rev[1, start + 1, 1] = -0.4
            return out, rev

    model = Decoder()
    if whisper:
        model.special_tokens = dict(sot=1, transcribe=5, translate=6,
                                    no_timestamps=7, eot=model.eos_symbol())
    beam = DecodeResult([], nbest=[[], [1, 2], [2, 1, 3]],
                        nbest_scores=[-2., -0.2, -1.],
                        nbest_times=[[], [4, 7], [2, 3, 4]])

    def rescore(weight):
        return attention_rescoring(model, [beam], torch.zeros(1, 2, 4),
                                   torch.tensor([2]), ctc_weight=weight,
                                   reverse_weight=reverse_weight)[0]

    empty = rescore(0.)
    assert empty.tokens == empty.tokens_confidence == []
    assert empty.confidence == pytest.approx(math.exp(-0.5))

    best = rescore(0.5)
    assert best.tokens == [1, 2]
    assert best.times == [4, 7]
    attention = -0.6 * (1 - reverse_weight) - 1.3 * reverse_weight
    assert best.score == pytest.approx(attention - 0.1)
    assert best.confidence == pytest.approx(math.exp(attention / 3))
    expected = [math.exp(-0.1), math.exp(-0.2)]
    if reverse_weight:
        expected = [(x + math.exp(y)) / 2
                    for x, y in zip(expected, [-0.4, -0.6])]
    assert best.tokens_confidence == pytest.approx(expected)


@pytest.mark.parametrize('logps, expected', [
    ([0., 0.], ([1], [3], 0.)),
    ([float('nan'), 0.], ([2], [4], 0.)),
])
def test_rescoring_skips_nan_and_keeps_first_tie(logps, expected):
    class Decoder(UniformDecoderModel):
        def forward_attention_decoder(self, hyps, *args):
            out = torch.full((*hyps.shape, VOCAB_SIZE), -float('inf'))
            for i, (token, logp) in enumerate(zip([1, 2], logps)):
                out[i, 0, token] = logp
                out[i, 1, self.eos_symbol()] = 0.
            return out, torch.empty(0)

    beam = DecodeResult([], nbest=[[1], [2]], nbest_scores=[0., 0.],
                        nbest_times=[[3], [4]])
    result = attention_rescoring(Decoder(), [beam], torch.zeros(1, 2, 4),
                                 torch.tensor([2]))[0]
    tokens, times, score = expected
    assert result.tokens == tokens
    assert result.times == times
    assert result.score == pytest.approx(score)
    assert result.confidence == pytest.approx(1.)
    assert result.tokens_confidence == pytest.approx([1.])


@pytest.mark.parametrize("num_frames", [0, 1, 63, 64, 65, 129])
def test_ctc_prefix_search_respects_frame_count(num_frames):
    # The first item has a repeated token separated by blank at a block
    # boundary. The second item has that same padding but decodes one frame.
    probs = torch.full((2, 130, 4), -20.0)
    probs[:, :, 0] = 0.0
    probs[:, 0, 0] = probs[:, 64, 0] = -20.0
    probs[:, 0, 2] = probs[:, 64, 2] = 0.0

    first, second = ctc_prefix_beam_search(
        probs, torch.tensor([num_frames, 1]), beam_size=3)
    expected = [2] * (int(num_frames > 0) + int(num_frames > 64))
    assert list(first.tokens) == expected
    assert first.times == [0, 64][:len(expected)]
    assert list(second.tokens) == [2]
    assert second.times == [0]


@pytest.mark.parametrize('frames, expected', [
    ([{'北': 0.9}, {'北': 0.6}, {}, {'京': 0.9}], [0, 3]),
    ([{}, {'北': 0.6}, {'北': 0.9}, {'北': 0.55}, {}, {'京': 0.9}], [2, 5]),
    ([{'北': 0.6}, {'北': 0.7}, {'北': 0.9}, {'京': 0.9}], [2, 3]),
])
def test_ctc_prefix_search_times_a_repeated_token_at_its_peak(
        frames, expected):
    probs = torch.full((1, len(frames), VOCAB_SIZE), 1e-6)
    for t, frame in enumerate(frames):
        for ch, prob in frame.items():
            probs[0, t, SYMBOL_TABLE[ch]] = prob
        probs[0, t, 0] = 1 - sum(frame.values())

    result = ctc_prefix_beam_search(probs.log(),
                                    torch.tensor([len(frames)]),
                                    beam_size=5)[0]

    assert list(result.tokens) == tokens('北京')
    assert result.times == expected


@torch.no_grad()
def test_attention_beam_search_keeps_allocator_cache(monkeypatch):
    empty_cache = Mock()
    monkeypatch.setattr(torch.cuda, 'empty_cache', empty_cache)
    decoder = TransformerDecoder(VOCAB_SIZE, 8, num_blocks=1,
                                 linear_units=16).eval()
    # Keep both beams alive for several steps with a predictable best token.
    decoder.output_layer.weight.zero_()
    decoder.output_layer.bias.zero_()
    decoder.output_layer.bias[1] = 4
    decoder.output_layer.bias[2] = 2
    model = SimpleNamespace(decoder=decoder, sos=VOCAB_SIZE - 2,
                            eos=VOCAB_SIZE - 1)
    result = attention_beam_search(model, torch.zeros(1, 3, 8),
                                   torch.ones(1, 1, 3, dtype=torch.bool),
                                   beam_size=2)
    assert result[0].tokens == [1, 1, 1]
    empty_cache.assert_not_called()
