import pytest
import torch

from wenet.models.e_branchformer.encoder import EBranchformerEncoder


def _encoder(cgmlp_conv_kernel, merge_conv_kernel):
    torch.manual_seed(777)
    return EBranchformerEncoder(input_size=80,
                                output_size=32,
                                attention_heads=4,
                                linear_units=64,
                                cgmlp_linear_units=48,
                                cgmlp_conv_kernel=cgmlp_conv_kernel,
                                merge_conv_kernel=merge_conv_kernel,
                                num_blocks=2,
                                use_dynamic_chunk=True,
                                causal=True).eval()


KERNELS = [(15, 3), (15, 15), (3, 15), (15, 1), (1, 3)]


@pytest.mark.parametrize("cgmlp_conv_kernel, merge_conv_kernel", KERNELS)
@pytest.mark.parametrize("chunk_size, num_left_chunks", [(8, -1), (8, 2),
                                                         (1, -1)])
def test_encoder_chunk_by_chunk(cgmlp_conv_kernel, merge_conv_kernel,
                                chunk_size, num_left_chunks):
    encoder = _encoder(cgmlp_conv_kernel, merge_conv_kernel)
    xs = torch.randn(1, 40 * 4 + 3, 80)
    with torch.no_grad():
        full, _ = encoder(xs, torch.tensor([xs.size(1)]), chunk_size,
                          num_left_chunks)
        chunked, _ = encoder.forward_chunk_by_chunk(xs, chunk_size,
                                                    num_left_chunks)
    assert full.shape == (1, 40, 32)
    torch.testing.assert_close(chunked, full, rtol=1e-4, atol=1e-5)


class _ForwardChunk(torch.nn.Module):

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, xs: torch.Tensor, offset: int, cache_size: int,
                att_cache: torch.Tensor, cnn_cache: torch.Tensor):
        return self.encoder.forward_chunk(xs, offset, cache_size, att_cache,
                                          cnn_cache)


@pytest.mark.parametrize("cgmlp_conv_kernel, merge_conv_kernel", KERNELS)
def test_encoder_forward_chunk_jit(cgmlp_conv_kernel, merge_conv_kernel):
    model = _ForwardChunk(_encoder(cgmlp_conv_kernel, merge_conv_kernel))
    script = torch.jit.script(model)
    xs = torch.randn(1, 2, 35, 80)
    caches = [(torch.zeros(0, 0, 0, 0), torch.zeros(0, 0, 0, 0))] * 2
    with torch.no_grad():
        for i in range(2):
            outs = [
                m(xs[:, i], 8 * i, 16, *cache)
                for m, cache in zip((model, script), caches)
            ]
            for a, b in zip(*outs):
                torch.testing.assert_close(a, b)
            caches = [out[1:] for out in outs]


@pytest.mark.parametrize("cgmlp_conv_kernel, merge_conv_kernel", [
    (7, 3),
    (1, 5),
    (7, 31),
])
def test_encoder_output_does_not_depend_on_the_batch(cgmlp_conv_kernel,
                                                     merge_conv_kernel):
    torch.manual_seed(777)
    encoder = EBranchformerEncoder(input_size=80,
                                   output_size=32,
                                   attention_heads=4,
                                   linear_units=64,
                                   cgmlp_linear_units=48,
                                   cgmlp_conv_kernel=cgmlp_conv_kernel,
                                   merge_conv_kernel=merge_conv_kernel,
                                   num_blocks=2,
                                   dropout_rate=0.0,
                                   positional_dropout_rate=0.0,
                                   attention_dropout_rate=0.0,
                                   causal=False).eval()
    with torch.no_grad():
        for layer in encoder.encoders:
            layer.cgmlp.csgu.norm.bias.fill_(0.5)
    feats = [torch.randn(length, 80) for length in (57, 83, 124)]
    padded = torch.nn.utils.rnn.pad_sequence(feats, batch_first=True)
    lengths = torch.tensor([len(f) for f in feats])
    with torch.no_grad():
        batched, masks = encoder(padded, lengths)
        for output, mask, feat in zip(batched, masks, feats):
            alone, _ = encoder(feat.unsqueeze(0), torch.tensor([len(feat)]))
            torch.testing.assert_close(output[mask[0]],
                                       alone[0],
                                       rtol=1e-4,
                                       atol=1e-5)
