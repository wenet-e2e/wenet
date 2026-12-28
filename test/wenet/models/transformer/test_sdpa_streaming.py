import pytest
import torch

from wenet.models.transformer.encoder import (ConformerEncoder,
                                              TransformerEncoder)

ENCODERS = [
    (TransformerEncoder, dict()),
    (TransformerEncoder, dict(n_kv_head=1, head_dim=8)),
    (ConformerEncoder, dict(causal=True)),
    (ConformerEncoder,
     dict(causal=True,
          selfattention_layer_type='shaw_rel_selfattn',
          pos_enc_layer_type='abs_pos')),
    (TransformerEncoder,
     dict(selfattention_layer_type='rope_abs_selfattn',
          pos_enc_layer_type='rope_pos')),
    (ConformerEncoder,
     dict(causal=True,
          selfattention_layer_type='rope_abs_selfattn',
          pos_enc_layer_type='rope_pos')),
]


def _encoder(encoder_class, use_sdpa, **kwargs):
    torch.manual_seed(777)
    return encoder_class(input_size=80,
                         output_size=32,
                         attention_heads=4,
                         linear_units=64,
                         num_blocks=2,
                         use_dynamic_chunk=True,
                         use_sdpa=use_sdpa,
                         **kwargs).eval()


@pytest.mark.parametrize("encoder_class, kwargs", ENCODERS)
@pytest.mark.parametrize("num_left_chunks", [-1, 2, 0])
def test_sdpa_chunk_by_chunk(encoder_class, kwargs, num_left_chunks):
    encoder = _encoder(encoder_class, True, **kwargs)
    xs = torch.randn(1, 40 * 4 + 3, 80)
    with torch.no_grad():
        full, _ = encoder(xs, torch.tensor([xs.size(1)]), 8, num_left_chunks)
        chunked, _ = encoder.forward_chunk_by_chunk(xs, 8, num_left_chunks)
    assert full.shape == (1, 40, 32)
    torch.testing.assert_close(chunked, full, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("encoder_class, kwargs", ENCODERS)
def test_sdpa_forward_chunk_with_mask(encoder_class, kwargs):
    # A cache of fixed size whose first frames are not valid yet, as it is
    # used to export onnx models
    xs, att_cache = torch.randn(1, 35, 80), torch.randn(2, 4, 16, 16)
    if 'n_kv_head' in kwargs:
        att_cache = att_cache[:, :1]
    att_mask = torch.ones(1, 1, 16 + 8, dtype=torch.bool)
    att_mask[:, :, :12] = False
    outs = []
    with torch.no_grad():
        for use_sdpa in (False, True):
            encoder = _encoder(encoder_class, use_sdpa, **kwargs)
            outs.append(
                encoder.forward_chunk(xs,
                                      16,
                                      16,
                                      att_cache=att_cache,
                                      att_mask=att_mask))
    for manual, sdpa in zip(*outs):
        torch.testing.assert_close(sdpa, manual, rtol=1e-4, atol=1e-5)


class _ForwardChunk(torch.nn.Module):

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, xs: torch.Tensor, offset: int, cache_size: int,
                att_cache: torch.Tensor, cnn_cache: torch.Tensor):
        return self.encoder.forward_chunk(xs, offset, cache_size, att_cache,
                                          cnn_cache)


@pytest.mark.parametrize("encoder_class, kwargs", ENCODERS)
def test_sdpa_forward_chunk_jit(encoder_class, kwargs):
    model = _ForwardChunk(_encoder(encoder_class, True, **kwargs))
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
