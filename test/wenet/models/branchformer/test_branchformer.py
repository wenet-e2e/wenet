import pytest
import torch

from wenet.models.branchformer.encoder import BranchformerEncoder


def _encoder(causal=True, **kwargs):
    torch.manual_seed(777)
    return BranchformerEncoder(input_size=80,
                               output_size=32,
                               attention_heads=4,
                               cgmlp_linear_units=48,
                               cgmlp_conv_kernel=7,
                               num_blocks=3,
                               dropout_rate=0.0,
                               positional_dropout_rate=0.0,
                               attention_dropout_rate=0.0,
                               use_dynamic_chunk=causal,
                               causal=causal,
                               **kwargs)


BRANCHES = [
    dict(use_attn=False),
    dict(use_cgmlp=False),
    dict(merge_method="fixed_ave", cgmlp_weight=0.0),
    dict(merge_method="fixed_ave", cgmlp_weight=1.0),
    dict(merge_method="fixed_ave", cgmlp_weight=[1.0, 0.5, 0.0]),
    dict(merge_method="fixed_ave", cgmlp_weight=[0.0, 0.5, 1.0]),
    dict(merge_method="fixed_ave", cgmlp_weight=[0.5, 0.5, 0.0]),
]


@pytest.mark.parametrize("branches", BRANCHES)
@pytest.mark.parametrize("causal", [True, False])
def test_encoder_train(branches, causal):
    encoder = _encoder(causal, **branches)
    xs, xs_lens = torch.randn(2, 67, 80), torch.tensor([67, 43])
    ys, masks = encoder(xs, xs_lens)
    assert ys.shape == (2, 16, 32)
    ys.masked_select(masks.transpose(1, 2)).pow(2).sum().backward()
    for layer in encoder.encoders:
        if layer.attn is not None:
            assert layer.attn.linear_q.weight.grad.abs().sum() > 0
        if layer.cgmlp is not None:
            assert layer.cgmlp.channel_proj2.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("branches", BRANCHES)
@pytest.mark.parametrize("chunk_size, num_left_chunks", [(8, -1), (8, 2),
                                                         (8, 0)])
def test_encoder_chunk_by_chunk(branches, chunk_size, num_left_chunks):
    encoder = _encoder(**branches).eval()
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


@pytest.mark.parametrize("branches", BRANCHES)
def test_encoder_forward_chunk_jit(branches):
    model = _ForwardChunk(_encoder(**branches).eval())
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


@pytest.mark.parametrize("conf", [
    dict(merge_method="concat"),
    dict(merge_method="fixed_ave"),
    dict(merge_method="learned_ave"),
    dict(use_attn=False),
])
def test_encoder_output_does_not_depend_on_the_batch(conf):
    encoder = _encoder(causal=False, **conf).eval()
    # Non-zero LayerNorm bias ensures masking before csgu.norm is not enough.
    with torch.no_grad():
        for layer in encoder.encoders:
            if layer.cgmlp is not None:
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
