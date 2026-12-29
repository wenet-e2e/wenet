import itertools

import pytest
import torch

from wenet.models.transducer.joint import TransducerJoint
from wenet.models.transducer.predictor import RNNPredictor
from wenet.models.transducer.search.prefix_beam_search import PrefixBeamSearch
from wenet.models.transformer.ctc import CTC

VOCAB_SIZE = 5
CTC_WEIGHT = 0.3
TRANSDUCER_WEIGHT = 0.7


def _encoder(speech, speech_lengths, chunk_size, num_left_chunks):
    return speech, None


def _beam_search():
    predictor = RNNPredictor(VOCAB_SIZE, 8, 8, 0.0, 8, 1, dropout=0.0)
    joint = TransducerJoint(VOCAB_SIZE, 8, 8, 8)
    ctc = CTC(VOCAB_SIZE, 8)
    for module in (predictor, joint, ctc):
        module.eval()
    return PrefixBeamSearch(_encoder, predictor, joint, ctc, blank=0)


def _score_all_hyps(search, encoder_out):
    """Go through every path with at most one token per frame, and sum the
    probabilities of the paths that emit the same tokens."""
    ctc_probs = search.ctc.log_softmax(encoder_out)[0].exp()
    scores = {}
    for path in itertools.product(range(VOCAB_SIZE),
                                  repeat=encoder_out.size(1)):
        hyp, prob = [0], 1.0
        for t, token in enumerate(path):
            pred_out = search.predictor(torch.tensor([hyp]))[:, -1:]
            logits = search.joint(encoder_out[:, t:t + 1], pred_out)
            probs = logits.softmax(dim=-1).view(-1)
            prob = prob * (TRANSDUCER_WEIGHT * probs[token] +
                           CTC_WEIGHT * ctc_probs[t, token])
            if token != 0:
                hyp = hyp + [token]
        scores[tuple(hyp)] = scores.get(tuple(hyp), 0.0) + prob
    return {hyp: prob.log().item() for hyp, prob in scores.items()}


@pytest.mark.parametrize("seed", range(5))
def test_merge_paths_of_the_same_hyp(seed):
    torch.manual_seed(seed)
    search = _beam_search()
    # Nothing is pruned before the last of the two frames when the beam is as
    # large as the vocabulary, so the search has to be exact. For example,
    # (blank, 1) and (1, blank) are two paths of the same hypothesis.
    encoder_out = torch.randn(1, 2, 8)
    with torch.no_grad():
        scores = _score_all_hyps(search, encoder_out)
        beam, _ = search.prefix_beam_search(
            encoder_out,
            torch.tensor([2]),
            beam_size=VOCAB_SIZE,
            ctc_weight=CTC_WEIGHT,
            transducer_weight=TRANSDUCER_WEIGHT)
    expected = sorted(scores, key=scores.get, reverse=True)[:VOCAB_SIZE]
    assert [tuple(seq.hyp) for seq in beam] == expected
    assert [seq.score for seq in beam
            ] == pytest.approx([scores[hyp] for hyp in expected], abs=1e-4)
