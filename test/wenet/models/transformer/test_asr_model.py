import math

import pytest
import torch

from wenet.models.transformer.asr_model import ASRModel
from wenet.models.transformer.ctc import CTC
from wenet.models.transformer.decoder import BiTransformerDecoder
from wenet.models.transformer.encoder import TransformerEncoder

VOCAB_SIZE = 20
FEAT_DIM = 16
DIM = 32


@pytest.fixture
def model():
    torch.manual_seed(0)
    encoder = TransformerEncoder(FEAT_DIM,
                                 DIM,
                                 attention_heads=2,
                                 linear_units=DIM,
                                 num_blocks=1)
    decoder = BiTransformerDecoder(VOCAB_SIZE,
                                   DIM,
                                   attention_heads=2,
                                   linear_units=DIM,
                                   num_blocks=1,
                                   r_num_blocks=1)
    ctc = CTC(VOCAB_SIZE, DIM)
    # the sign of one encoder dim decides, so only some frames are blank
    ctc.ctc_lo.weight.data[0, 0] = 100.0
    return ASRModel(VOCAB_SIZE,
                    encoder,
                    decoder,
                    ctc,
                    ctc_weight=0.3,
                    reverse_weight=0.3,
                    apply_non_blank_embedding=True).eval()


@pytest.fixture
def utterances(model):
    return [torch.randn(length, FEAT_DIM) * 3 for length in (40, 160)]


def collate(utterances):
    lengths = torch.tensor([utt.size(0) for utt in utterances])
    return torch.nn.utils.rnn.pad_sequence(utterances, True), lengths


def rescore(model, utterances, reverse_weight=0.3):
    results = model.decode(['attention_rescoring'],
                           *collate(utterances),
                           beam_size=4,
                           ctc_weight=0.3,
                           reverse_weight=reverse_weight)
    return results['attention_rescoring']


def loss_att(model, utterances, targets):
    feats, feats_lengths = collate(utterances)
    batch = {
        'feats': feats,
        'feats_lengths': feats_lengths,
        'target': torch.tensor(targets),
        'target_lengths': torch.tensor([len(t) for t in targets]),
        'langs': None,
        'tasks': None,
    }
    return model(batch, torch.device('cpu'))['loss_att'].item()


def test_filter_blank_embedding_drops_padding(model):
    top1 = torch.tensor([[3, 0, 4, 5, 5], [0, 6, 0, 7, 8], [0, 0, 5, 5, 5]])
    ctc_probs = torch.nn.functional.one_hot(top1, VOCAB_SIZE).float()
    encoder_out = torch.randn(3, 5, DIM)
    out, mask = model.filter_blank_embedding(ctc_probs, encoder_out,
                                             torch.tensor([3, 5, 2]))
    assert mask.squeeze(1).tolist() == [[True, True, False], [True] * 3,
                                        [False] * 3]
    assert torch.equal(out[0, :2], encoder_out[0, [0, 2]])
    assert torch.equal(out[1], encoder_out[1, [1, 3, 4]])


@pytest.mark.parametrize('reverse_weight', [0.0, 0.3])
@torch.no_grad()
def test_attention_rescoring_does_not_depend_on_batch(model, utterances,
                                                      reverse_weight):
    batched = rescore(model, utterances, reverse_weight)
    for result, utt in zip(batched, utterances):
        alone = rescore(model, [utt], reverse_weight)[0]
        assert result.tokens == alone.tokens
        assert result.times == alone.times
        assert result.score == pytest.approx(alone.score, abs=1e-4)
        assert result.confidence == pytest.approx(alone.confidence, abs=1e-4)
        assert result.tokens_confidence == pytest.approx(
            alone.tokens_confidence, abs=1e-4)


@torch.no_grad()
def test_loss_does_not_depend_on_batch(model, utterances):
    targets = [[3, 4, 5], [6, 7, 8]]
    alone = [
        loss_att(model, [utt], [target])
        for utt, target in zip(utterances, targets)
    ]
    # the loss is averaged over the batch
    expected = pytest.approx(sum(alone) / 2, abs=1e-4)
    assert loss_att(model, utterances, targets) == expected


@torch.no_grad()
def test_all_frames_blank(model, utterances):
    model.ctc.ctc_lo.bias.data[0] = 1e4
    assert all(math.isfinite(r.score) for r in rescore(model, utterances))
    assert math.isfinite(loss_att(model, utterances, [[3, 4], [5, 6]]))
