import pytest
import torch
from torch.nn.utils.rnn import pad_sequence

from wenet.models.transformer.encoder import TransformerEncoder

LENGTHS = [1, 2, 57, 58, 99, 100]


@pytest.mark.parametrize("longest", [100, 101, 102])
@torch.no_grad()
def test_output_does_not_depend_on_the_batch(longest):
    torch.manual_seed(777)
    encoder = TransformerEncoder(80,
                                 output_size=32,
                                 attention_heads=4,
                                 linear_units=64,
                                 num_blocks=2,
                                 input_layer='conv1d2',
                                 pos_enc_layer_type='abs_pos_whisper',
                                 activation_type='gelu').eval()
    feats = [torch.randn(length, 80) for length in LENGTHS + [longest]]
    lengths = torch.tensor([len(feat) for feat in feats])

    outputs, masks = encoder(pad_sequence(feats, batch_first=True), lengths)

    assert masks.sum(dim=(1, 2)).tolist() == ((lengths + 1) // 2).tolist()
    for output, mask, feat in zip(outputs, masks, feats):
        alone, _ = encoder(feat.unsqueeze(0), torch.tensor([len(feat)]))
        torch.testing.assert_close(output[mask[0]],
                                   alone[0],
                                   rtol=1e-4,
                                   atol=1e-5)
