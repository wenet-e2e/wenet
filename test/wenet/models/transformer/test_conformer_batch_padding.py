import pytest
import torch
from torch.nn.utils.rnn import pad_sequence

from wenet.models.transformer.encoder import ConformerEncoder

LENGTHS = [57, 83, 124, 163, 164, 165, 166, 167]


def encode(encoder, feats, *chunk):
    with torch.no_grad():
        outputs, masks = encoder(pad_sequence(feats, batch_first=True),
                                 torch.tensor([len(f) for f in feats]), *chunk)
    return [output[mask[0]] for output, mask in zip(outputs, masks)]


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("conf", [
    {},
    {
        'cnn_module_norm': 'layer_norm'
    },
    {
        'macaron_style': False,
        'normalize_before': False
    },
    {
        'input_layer': 'conv2d6'
    },
    {
        'use_sdpa': True
    },
])
@pytest.mark.parametrize("chunk", [(-1, -1), (4, 2)])
def test_conformer_output_does_not_depend_on_the_batch(causal, conf, chunk):
    torch.manual_seed(777)
    encoder = ConformerEncoder(input_size=80,
                               output_size=32,
                               attention_heads=4,
                               linear_units=64,
                               num_blocks=3,
                               use_dynamic_chunk=True,
                               causal=causal,
                               **conf).eval()
    feats = [torch.randn(length, 80) for length in LENGTHS]

    for output, feat in zip(encode(encoder, feats, *chunk), feats):
        torch.testing.assert_close(output,
                                   encode(encoder, [feat], *chunk)[0],
                                   rtol=1e-4,
                                   atol=1e-5)
