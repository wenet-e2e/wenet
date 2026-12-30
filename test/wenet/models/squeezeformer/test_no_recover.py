import pytest
import torch

from wenet.models.squeezeformer.encoder import SqueezeformerEncoder


def build(reduce_idx=1, recover_idx=None, **conf):
    torch.manual_seed(777)
    return SqueezeformerEncoder(input_size=80,
                                encoder_dim=32,
                                output_size=32,
                                num_blocks=4,
                                reduce_idx=reduce_idx,
                                recover_idx=recover_idx,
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
            assert torch.equal(mask[0], torch.arange(len(output)) < alone.size(1))


@pytest.mark.parametrize("left_chunks", [-1, 0, 2])
@pytest.mark.parametrize("reduce_idx,recover_idx,chunk", [
    (1, None, 7),
    ([1, 2], None, 6),
    ([1, 2], None, 7),
    (1, None, 8),
    (1, 3, 8),
])
@torch.no_grad()
def test_streaming_is_the_same_as_the_full_pass(reduce_idx, recover_idx, chunk,
                                                left_chunks):
    encoder = build(reduce_idx, recover_idx,
                    time_reduction_layer_type='stream',
                    causal=True,
                    use_dynamic_chunk=True)
    # 48 and 49 embedded frames, including a one-frame tail for chunk 8.
    for length in [195, 200]:
        feats = torch.randn(1, length, 80)
        expected, mask = encoder(feats, torch.tensor([length]), chunk,
                                 left_chunks)
        outputs, masks = encoder.forward_chunk_by_chunk(feats, chunk,
                                                        left_chunks)
        assert torch.equal(masks, mask)
        torch.testing.assert_close(outputs, expected, rtol=1e-4, atol=1e-5)


@torch.no_grad()
def test_empty_reduction_steps_keep_cache_alignment():
    encoder = build([1, 2], time_reduction_layer_type='stream',
                    causal=True, use_dynamic_chunk=True)
    feats = torch.randn(1, 39, 80)
    expected, _ = encoder(feats, torch.tensor([39]), 1, 2)
    att = cnn = torch.zeros(0, 0, 0, 0)
    for offset in range(9):
        window = feats[:, 4 * offset:4 * offset + 7]
        mask = torch.ones(1, 1, att.size(2) + 1, dtype=torch.bool)
        out, att, cnn = encoder.forward_chunk(window, offset, 2, att, cnn, mask)
        assert att.size(2) == min(offset + 1, 2)
        assert cnn.shape == (4, 1, 32, 6)
        if offset % 4:
            assert out.size(1) == 0
        else:
            i = offset // 4
            torch.testing.assert_close(out, expected[:, i:i + 1],
                                       rtol=1e-4, atol=1e-5)
