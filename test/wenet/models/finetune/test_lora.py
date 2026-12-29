import pytest
import torch

from wenet.models.finetune.lora.utils import inject_lora_to_model
from wenet.models.transformer.encoder import TransformerEncoder

LORA_CONF = {
    'lora_modules': ['encoders'],
    'lora_attn_attr': ['self_attn'],
    'lora_list': ['linear_out', 'linear_q', 'linear_k', 'linear_v'],
    'lora_rank': 2,
    'lora_alpha': 2,
    'lora_dropout': 0,
}


@pytest.mark.parametrize("bias", [True, False])
def test_injected_lora_keeps_the_output(bias):
    torch.manual_seed(777)
    encoder = TransformerEncoder(80,
                                 output_size=16,
                                 attention_heads=2,
                                 linear_units=16,
                                 num_blocks=1,
                                 query_bias=bias,
                                 key_bias=bias,
                                 value_bias=bias).eval()
    xs, xs_lens = torch.randn(1, 40, 80), torch.tensor([40])
    expected, _ = encoder(xs, xs_lens)
    checkpoint = encoder.state_dict()

    inject_lora_to_model(encoder, LORA_CONF)
    result = encoder.load_state_dict(checkpoint, strict=False)
    # lora_B starts at zero, so only the new LoRA weights may be missing
    assert all('lora_' in key for key in result.missing_keys)
    encoder.eval()
    actual, _ = encoder(xs, xs_lens)
    torch.testing.assert_close(actual, expected)
