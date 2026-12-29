from types import SimpleNamespace

import pytest
import torch

from wenet.utils.init_model import init_model

DROPOUTS = dict(dropout_rate=0.0, positional_dropout_rate=0.0)


@pytest.mark.parametrize("ctc_weight", [0.0, 0.3, 1.0])
def test_loss_for_every_ctc_weight(ctc_weight):
    configs = dict(
        input_dim=80,
        output_dim=20,
        encoder='dual_conformer',
        encoder_conf=dict(output_size=32,
                          attention_heads=4,
                          linear_units=64,
                          num_blocks=1,
                          **DROPOUTS),
        decoder='transformer',
        decoder_conf=dict(attention_heads=4,
                          linear_units=64,
                          num_blocks=1,
                          **DROPOUTS),
        model='ctl_model',
        model_conf=dict(ctc_weight=ctc_weight, n_negatives=0),
    )
    torch.manual_seed(777)
    model, _ = init_model(SimpleNamespace(), configs)
    model.eval()
    speech, speech_lengths = torch.randn(2, 131, 80), torch.tensor([131, 90])
    text, text_lengths = torch.randint(1, 19, (2, 5)), torch.tensor([5, 3])
    text[1, 3:] = -1

    outputs = model(
        dict(feats=speech,
             feats_lengths=speech_lengths,
             target=text,
             target_lengths=text_lengths), torch.device('cpu'))
    outputs['loss'].backward()

    encoder_out, encoder_mask = model.encoder(speech, speech_lengths)
    loss_ctc, _ = model._forward_ctc(encoder_out, encoder_mask, text,
                                     text_lengths)
    loss_att, _ = model._calc_att_loss(encoder_out, encoder_mask, text,
                                       text_lengths)
    expected = ctc_weight * loss_ctc + (1 - ctc_weight) * loss_att
    # without dynamic chunks, the full and the chunk pass are the same
    torch.testing.assert_close(outputs['loss_chunk'], expected)
    torch.testing.assert_close(outputs['loss_full'], expected)
