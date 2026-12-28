import pytest
import torch

from wenet.models.paraformer.layers import LFR
from wenet.models.paraformer.paraformer import Predictor
from wenet.utils.mask import make_non_pad_mask


@pytest.mark.parametrize('longest', range(24, 30))
def test_lfr_in_a_batch(longest):
    torch.manual_seed(777)
    lens = torch.tensor([longest, 1, 7, 14, 21])
    feats = [torch.randn(n, 4) for n in lens.tolist()]
    batch = torch.nn.utils.rnn.pad_sequence(feats, batch_first=True)
    lfr = LFR()
    out, out_lens = lfr(batch, lens)
    for i, feat in enumerate(feats):
        alone, alone_lens = lfr(feat.unsqueeze(0), lens[i:i + 1])
        assert out_lens[i] == alone_lens[0] == alone.size(1)
        assert torch.equal(out[i, :out_lens[i]], alone[0])


def test_predictor_in_a_batch():
    torch.manual_seed(777)
    predictor = Predictor(16, 1, 1, cnn_groups=1).eval()
    lens = torch.tensor([20, 13, 8, 3])
    mask = make_non_pad_mask(lens).unsqueeze(1)
    # Like the output of the encoder, this is not zero on padding.
    hidden = torch.randn(4, 20, 16)
    with torch.no_grad():
        embeds, token_num, _, _, tp_alphas, _, _ = predictor(hidden, mask=mask)
        for i, n in enumerate(lens.tolist()):
            alone = predictor(hidden[i:i + 1, :n], mask=mask[i:i + 1, :, :n])
            num = int(token_num[i])
            assert num == int(alone[1][0]) > 0
            assert torch.allclose(embeds[i, :num], alone[0][0], atol=1e-6)
            assert torch.allclose(tp_alphas[i, :n * 3], alone[4][0], atol=1e-6)
            assert not tp_alphas[i, n * 3:].any()
