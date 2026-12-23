import pytest
import torch

from wenet.models.efficient_conformer.attention import \
    GroupedRelPositionMultiHeadedAttention
from wenet.models.efficient_conformer.encoder import EfficientConformerEncoder


def _encoder(group_layer_idx):
    torch.manual_seed(777)
    # a small version of the encoder in train_u2++_efficonformer_v1_stream.yaml
    return EfficientConformerEncoder(input_size=80,
                                     output_size=32,
                                     attention_heads=4,
                                     linear_units=64,
                                     num_blocks=4,
                                     dropout_rate=0.0,
                                     positional_dropout_rate=0.0,
                                     attention_dropout_rate=0.0,
                                     cnn_module_kernel=15,
                                     causal=True,
                                     cnn_module_norm='layer_norm',
                                     use_dynamic_chunk=True,
                                     stride_layer_idx=1,
                                     stride=2,
                                     group_layer_idx=group_layer_idx,
                                     group_size=3,
                                     stride_kernel=True)


@pytest.mark.parametrize("group_layer_idx", [(0, 1), ()])
def test_encoder_train(group_layer_idx):
    encoder = _encoder(group_layer_idx).train()
    xs = torch.randn(2, 150, 80)
    ys, masks = encoder(xs, torch.tensor([150, 97]))
    assert ys.size(1) == masks.size(2)
    ys.sum().backward()
    for layer in encoder.encoders:
        assert layer.self_attn.linear_k.weight.grad is not None


@pytest.mark.parametrize("group_layer_idx", [(0, 1), ()])
@pytest.mark.parametrize("num_left_chunks", [-1, 2])
def test_encoder_chunk_by_chunk(group_layer_idx, num_left_chunks):
    encoder = _encoder(group_layer_idx).eval()
    # 5 chunks of 12 frames after the 4x subsampling
    chunk_size = 12
    xs = torch.randn(1, 5 * chunk_size * 4 + 3, 80)
    with torch.no_grad():
        full, _ = encoder(xs, torch.tensor([xs.size(1)]), chunk_size,
                          num_left_chunks)
        chunked, _ = encoder.forward_chunk_by_chunk(xs, chunk_size,
                                                    num_left_chunks)
    assert full.shape == (1, 5 * chunk_size // 2, 32)
    torch.testing.assert_close(chunked, full, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("group_layer_idx", [(0, 1), ()])
def test_encoder_chunk_by_chunk_onnx(group_layer_idx):
    encoder = _encoder(group_layer_idx).eval()
    with torch.no_grad():
        # first chunks see a zero cache of the full size, hidden by att_mask
        ys, _ = encoder.forward_chunk_by_chunk(torch.randn(1, 243, 80), 12, 2,
                                               True)
    assert ys.shape == (1, 30, 32)
    assert ys.isfinite().all()


class _ForwardChunk(torch.nn.Module):

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, xs: torch.Tensor, offset: int, cache_size: int,
                att_cache: torch.Tensor, cnn_cache: torch.Tensor):
        return self.encoder.forward_chunk(xs, offset, cache_size, att_cache,
                                          cnn_cache)


@pytest.mark.parametrize("group_layer_idx", [(0, 1), ()])
def test_encoder_forward_chunk_jit(group_layer_idx):
    model = _ForwardChunk(_encoder(group_layer_idx).eval())
    script = torch.jit.script(model)
    xs = torch.randn(1, 2, 51, 80)
    caches = [(torch.zeros(0, 0, 0, 0), torch.zeros(0, 0, 0, 0))] * 2
    with torch.no_grad():
        for i in range(2):
            outs = [
                m(xs[:, i], 6 * i, 24, *cache)
                for m, cache in zip((model, script), caches)
            ]
            for a, b in zip(*outs):
                torch.testing.assert_close(a, b)
            caches = [out[1:] for out in outs]


def test_grouped_attention_cache():
    torch.manual_seed(777)
    attn = GroupedRelPositionMultiHeadedAttention(4, 32, 0.0, 3).eval()
    xs, pos_emb = torch.randn(1, 18, 32), torch.randn(1, 18, 32)
    fake_mask = torch.ones((0, 0, 0), dtype=torch.bool)
    with torch.no_grad():
        full, (k, v) = attn(xs, xs, xs, fake_mask, pos_emb)
        _, cache = attn(xs[:, :12], xs[:, :12], xs[:, :12], fake_mask,
                        pos_emb[:, :12])
        last, new_cache = attn(xs[:, 12:], xs[:, 12:], xs[:, 12:], fake_mask,
                               pos_emb, cache)
    assert k.shape == v.shape == (1, 4, 18, 8)
    torch.testing.assert_close(last, full[:, 12:])
    torch.testing.assert_close(new_cache, (k, v))
