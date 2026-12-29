from types import SimpleNamespace

import pytest
import torch

from wenet.utils.init_model import init_model

DROPOUTS = dict(dropout_rate=0.0, positional_dropout_rate=0.0)
CONFIGS = dict(
    input_dim=80,
    output_dim=20,
    encoder='conformer',
    encoder_conf=dict(output_size=32,
                      attention_heads=4,
                      linear_units=64,
                      num_blocks=2,
                      cnn_module_kernel=7,
                      causal=True,
                      use_dynamic_chunk=True,
                      **DROPOUTS),
    decoder='bitransformer',
    decoder_conf=dict(attention_heads=4,
                      linear_units=64,
                      num_blocks=1,
                      r_num_blocks=1,
                      **DROPOUTS),
    model='transducer',
    predictor='rnn',
    predictor_conf=dict(embed_size=16,
                        output_size=32,
                        embed_dropout=0.0,
                        hidden_size=16,
                        num_layers=1,
                        dropout=0.0),
    joint_conf=dict(enc_output_size=32, pred_output_size=32, join_dim=32),
    model_conf=dict(ctc_weight=0.2,
                    transducer_weight=0.7,
                    attention_weight=0.1,
                    reverse_weight=0.3),
)


@pytest.mark.parametrize("seed,length,chunks", [
    (777, 131, dict()),
    (777, 131, dict(decoding_chunk_size=8, num_decoding_left_chunks=2)),
    (777, 131, dict(decoding_chunk_size=8, simulate_streaming=True)),
    (981, 67, dict()),
])
def test_ctc_attention_rescoring(seed, length, chunks):
    torch.manual_seed(seed)
    model, _ = init_model(SimpleNamespace(), CONFIGS)
    model.eval()
    speech, speech_lengths = torch.randn(1, 131, 80), torch.tensor([length])
    speech[:, length:] = 0
    # without a transducer score, it is the same as the rescoring of the
    # hybrid ctc/attention model
    expected = model.decode(['attention_rescoring'],
                            speech,
                            speech_lengths,
                            beam_size=4,
                            ctc_weight=0.5,
                            reverse_weight=0.3,
                            **chunks)['attention_rescoring'][0]
    with torch.no_grad():
        hyp, score = model.transducer_attention_rescoring(
            speech,
            speech_lengths,
            beam_size=4,
            reverse_weight=0.3,
            ctc_weight=0.5,
            attn_weight=1.0,
            transducer_weight=0.0,
            beam_search_type='ctc',
            **chunks)
    assert list(hyp) == list(expected.tokens)
    assert float(score) == pytest.approx(expected.score, abs=1e-3)
