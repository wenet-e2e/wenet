import pytest
import torch

from wenet.models.ctl_model.encoder import (DualConformerEncoder,
                                            DualTransformerEncoder)


@pytest.mark.parametrize("encoder_class",
                         [DualConformerEncoder, DualTransformerEncoder])
def test_forward_full_with_sdpa(encoder_class):
    encoders = []
    for use_sdpa in (False, True):
        torch.manual_seed(777)
        encoder = encoder_class(80,
                                output_size=32,
                                attention_heads=4,
                                linear_units=64,
                                num_blocks=2,
                                use_sdpa=use_sdpa)
        encoders.append(encoder.eval())
    encoders[1].load_state_dict(encoders[0].state_dict())
    xs, xs_lens = torch.randn(2, 131, 80), torch.tensor([131, 90])

    with torch.no_grad():
        expected, expected_masks = encoders[0].forward_full(xs, xs_lens)
        outputs, masks = encoders[1].forward_full(xs, xs_lens)

    assert torch.equal(masks, expected_masks)
    valid = masks.squeeze(1)
    torch.testing.assert_close(outputs[valid],
                               expected[valid],
                               rtol=1e-4,
                               atol=1e-5)
