import pytest
import torch
from torch.nn.utils.rnn import pad_sequence

from wenet.models.efficient_conformer.encoder import EfficientConformerEncoder
from wenet.models.squeezeformer.encoder import SqueezeformerEncoder

LENGTHS = [57, 83, 124, 163, 164, 165, 166, 167]


def encode(encoder, feats, *chunk):
    with torch.no_grad():
        outputs, masks = encoder(pad_sequence(feats, batch_first=True),
                                 torch.tensor([len(f) for f in feats]), *chunk)
    return [output[mask[0]] for output, mask in zip(outputs, masks)]


@pytest.mark.parametrize("conf", [
    {
        'time_reduction_layer_type': 'conv1d'
    },
    {
        'time_reduction_layer_type': 'conv1d',
        'cnn_norm_type': 'layer_norm'
    },
    {
        'time_reduction_layer_type': 'stream',
        'cnn_norm_type': 'layer_norm',
        'causal': True
    },
    {
        'time_reduction_layer_type': 'conv2d',
        'cnn_norm_type': 'layer_norm'
    },
    {
        'reduce_idx': None,
        'recover_idx': None
    },
])
def test_squeezeformer_output_does_not_depend_on_the_batch(conf):
    torch.manual_seed(777)
    conf = {'reduce_idx': 1, 'recover_idx': 3, **conf}
    encoder = SqueezeformerEncoder(input_size=80,
                                   encoder_dim=32,
                                   output_size=32,
                                   num_blocks=4,
                                   do_rel_shift=False,
                                   **conf).eval()
    feats = [torch.randn(length, 80) for length in LENGTHS]

    for output, feat in zip(encode(encoder, feats), feats):
        torch.testing.assert_close(output,
                                   encode(encoder, [feat])[0],
                                   rtol=1e-4,
                                   atol=1e-5)


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize(
    "conf",
    [
        # as in train_u2++_efficonformer_v1.yaml
        {
            'stride_layer_idx': [1],
            'stride': [2],
            'group_layer_idx': [0, 1]
        },
        # as in train_u2++_efficonformer_v2.yaml
        {
            'input_layer': 'conv2d2',
            'stride_layer_idx': [1, 2],
            'stride': [2, 2],
            'group_layer_idx': [0, 1, 2]
        },
        # only strided layers
        {
            'stride_layer_idx': [1],
            'stride': [3],
            'group_layer_idx': []
        },
        # only grouped attention
        {
            'stride_layer_idx': [],
            'stride': [],
            'group_layer_idx': [0, 1]
        },
    ])
@pytest.mark.parametrize("chunk", [(-1, -1), (4, 2)])
def test_efficient_conformer_output_does_not_depend_on_the_batch(
        causal, conf, chunk):
    torch.manual_seed(777)
    encoder = EfficientConformerEncoder(input_size=80,
                                        output_size=32,
                                        linear_units=64,
                                        num_blocks=4,
                                        cnn_module_norm='layer_norm',
                                        use_dynamic_chunk=True,
                                        causal=causal,
                                        **conf).eval()
    feats = [torch.randn(length, 80) for length in LENGTHS]

    for output, feat in zip(encode(encoder, feats, *chunk), feats):
        torch.testing.assert_close(output,
                                   encode(encoder, [feat], *chunk)[0],
                                   rtol=1e-4,
                                   atol=1e-5)
