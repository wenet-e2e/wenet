import pytest
import torch

from wenet.models.transducer.joint import TransducerJoint
from wenet.models.transducer.predictor import ConvPredictor
from wenet.models.transducer.transducer import Transducer
from wenet.models.transformer.ctc import CTC
from wenet.models.transformer.decoder import BiTransformerDecoder
from wenet.models.transformer.encoder import ConformerEncoder

VOCAB = 4


@pytest.fixture
def model():
    torch.manual_seed(5)
    return Transducer(VOCAB,
                      0,
                      ConformerEncoder(20, 16, 2, 16, 1),
                      ConvPredictor(VOCAB, 16, 16, 0.1),
                      TransducerJoint(VOCAB, 16, 16, 16),
                      BiTransformerDecoder(VOCAB, 16, 2, 16, 1, 1),
                      CTC(VOCAB, 16),
                      ctc_weight=0.2,
                      transducer_weight=0.4,
                      attention_weight=0.4,
                      reverse_weight=0.3).eval()


@torch.no_grad()
def test_decode_with_rnnt_methods(model):
    methods = [
        'ctc_prefix_beam_search', 'rnnt_greedy_search', 'rnnt_beam_search',
        'rnnt_beam_attn_rescoring', 'ctc_beam_td_attn_rescoring'
    ]
    conf = dict(beam_size=3,
                ctc_weight=0.5,
                attn_weight=0.5,
                transducer_weight=0.5,
                reverse_weight=0.3)
    speech, lengths = torch.randn(3, 60, 20), torch.tensor([60, 31, 45])
    results = model.decode(methods, speech, lengths, **conf)
    assert sorted(results) == sorted(methods)
    for i, n in enumerate(lengths):
        # padding does not change the result of an utterance
        alone = model.decode(methods, speech[i:i + 1, :n], n[None], **conf)
        for method in methods:
            assert len(results[method]) == 3
            assert results[method][i].tokens == alone[method][0].tokens


@torch.no_grad()
def test_rnnt_beam_search_weights(model):
    speech, lengths = torch.randn(1, 60, 20), torch.tensor([60])
    hyp, score = model.beam_search(speech,
                                   lengths,
                                   beam_size=3,
                                   ctc_weight=0.1,
                                   transducer_weight=0.9)
    result = model.decode(['rnnt_beam_search'],
                          speech,
                          lengths,
                          beam_size=3,
                          search_ctc_weight=0.1,
                          search_transducer_weight=0.9)['rnnt_beam_search'][0]
    assert result.tokens == hyp
    assert result.score == pytest.approx(score)


@torch.no_grad()
def test_asr_positional_arguments(model):
    speech, lengths = torch.randn(1, 60, 20), torch.tensor([60])
    method = 'ctc_greedy_search'
    expected = model.decode([method], speech, lengths, blank_id=1,
                            blank_penalty=2.0)
    result = model.decode([method], speech, lengths, 1, -1, -1, 0.0, False,
                          0.0, None, 1, 2.0, 0.0, None)
    assert result[method][0].tokens == expected[method][0].tokens
