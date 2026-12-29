import pytest
import torch

from wenet.models.squeezeformer.encoder import SqueezeformerEncoder


def build(**conf):
    torch.manual_seed(777)
    return SqueezeformerEncoder(input_size=80,
                                encoder_dim=32,
                                output_size=32,
                                num_blocks=4,
                                reduce_idx=1,
                                recover_idx=None,
                                do_rel_shift=False,
                                cnn_module_kernel=7,
                                cnn_norm_type='layer_norm',
                                **conf).eval()


@pytest.mark.parametrize("layer_type", ['conv1d', 'conv2d', 'stream'])
def test_mask_has_the_length_of_the_output(layer_type):
    encoder = build(time_reduction_layer_type=layer_type)
    lengths = [163, 90]
    feats = [torch.randn(1, length, 80) for length in lengths]
    batch = torch.zeros(2, 163, 80)
    for i, feat in enumerate(feats):
        batch[i, :feat.size(1)] = feat[0]
    with torch.no_grad():
        outputs, masks = encoder(batch, torch.tensor(lengths))
        assert masks.size(2) == outputs.size(1)
        for output, mask, feat in zip(outputs, masks, feats):
            alone, _ = encoder(feat, torch.tensor([feat.size(1)]))
            assert mask.sum() == alone.size(1)


@pytest.mark.parametrize("left_chunks", [-1, 2])
def test_streaming_is_the_same_as_the_full_pass(left_chunks):
    encoder = build(time_reduction_layer_type='stream',
                    causal=True,
                    use_dynamic_chunk=True)
    feats = torch.randn(1, 195, 80)
    with torch.no_grad():
        expected, _ = encoder(feats, torch.tensor([195]), 8, left_chunks)
        outputs, masks = encoder.forward_chunk_by_chunk(feats, 8, left_chunks)
    assert masks.size(2) == outputs.size(1)
    torch.testing.assert_close(outputs, expected, rtol=1e-4, atol=1e-5)
