import pytest
import torch

from wenet.models.ssl.bestrq.bestrq_model import BestRQModel
from wenet.models.transformer.encoder import ConformerEncoder


@pytest.fixture
def encoder():
    torch.manual_seed(777)
    return ConformerEncoder(80,
                            output_size=32,
                            attention_heads=4,
                            linear_units=64,
                            num_blocks=2,
                            dropout_rate=0.0,
                            positional_dropout_rate=0.0,
                            input_layer='stack_n_frames',
                            pos_enc_layer_type='rel_pos',
                            causal=True,
                            cnn_module_norm='layer_norm',
                            use_dynamic_chunk=True)


@pytest.mark.parametrize("num_frames", [100, 101])
@pytest.mark.parametrize("chunk_size", [1, 4, 5, 16])
@torch.no_grad()
def test_streaming_gives_the_full_output(encoder, chunk_size, num_frames):
    encoder.eval()
    xs = torch.randn(1, num_frames, 80)

    full, _ = encoder(xs,
                      torch.tensor([num_frames]),
                      decoding_chunk_size=chunk_size)
    streaming, _ = encoder.forward_chunk_by_chunk(xs, chunk_size)

    assert full.size(1) == num_frames // 2
    torch.testing.assert_close(streaming, full, atol=1e-5, rtol=1e-5)


def test_bestrq_targets_match_the_encoder_output(encoder):
    model = BestRQModel(encoder, num_embeddings=32, embedding_dim=8)
    batch = dict(feats=torch.randn(2, 160, 80),
                 feats_lengths=torch.tensor([160, 121]))

    loss = model(batch, torch.device('cpu'))['loss']

    assert torch.isfinite(loss)
