from types import SimpleNamespace

import pytest
import torch

from wenet.utils.init_model import init_model

REPEATED = 5
DROPOUTS = dict(dropout_rate=0.0, positional_dropout_rate=0.0)
SPECIAL_TOKENS = dict(eot=20,
                      sot=21,
                      translate=22,
                      transcribe=23,
                      sot_prev=24,
                      no_speech=25,
                      no_timestamps=26,
                      timestamp_begin=27)


@pytest.fixture
def model():
    """ A tiny Whisper that repeats one token and never ends """
    configs = dict(
        input_dim=80,
        output_dim=130,
        encoder='transformer',
        encoder_conf=dict(output_size=16,
                          attention_heads=2,
                          linear_units=16,
                          num_blocks=1,
                          input_layer='conv1d2',
                          pos_enc_layer_type='abs_pos_whisper',
                          **DROPOUTS),
        decoder='transformer',
        decoder_conf=dict(attention_heads=2,
                          linear_units=16,
                          num_blocks=1,
                          input_layer='embed_learnable_pe',
                          **DROPOUTS),
        model='whisper',
        model_conf=dict(ctc_weight=0.3),
        tokenizer_conf=dict(special_tokens=SPECIAL_TOKENS),
    )
    torch.manual_seed(777)
    model, _ = init_model(SimpleNamespace(), configs)
    torch.nn.init.zeros_(model.decoder.embed[1].pe)
    torch.nn.init.zeros_(model.decoder.output_layer.weight)
    torch.nn.init.zeros_(model.decoder.output_layer.bias)
    with torch.no_grad():
        model.decoder.output_layer.bias[REPEATED] = 10
    return model.eval()


# 448 positions, 4 of them for the prompt, and the last token is not fed back
@pytest.mark.parametrize("num_frames, num_tokens", [(200, 97), (3000, 445)])
@torch.no_grad()
def test_repetition_stops_at_the_last_position(model, num_frames, num_tokens):
    results = model.decode(['attention'],
                           torch.randn(1, num_frames, 80),
                           torch.tensor([num_frames]),
                           beam_size=2)

    assert results['attention'][0].tokens == [REPEATED] * num_tokens
