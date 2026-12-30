import pytest
import torch

from wenet.models.finetune.lora.layers import Linear
from wenet.models.finetune.lora.utils import inject_lora_to_model
from wenet.models.transformer.encoder import (ConformerEncoder,
                                              TransformerEncoder)
from wenet.utils.checkpoint import load_checkpoint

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


@pytest.mark.parametrize("encoder_class",
                         [TransformerEncoder, ConformerEncoder])
def test_load_lora_checkpoint_with_added_bias(tmp_path, encoder_class):

    def build():
        encoder = encoder_class(80,
                                output_size=16,
                                attention_heads=2,
                                linear_units=16,
                                num_blocks=1,
                                query_bias=False,
                                key_bias=False,
                                value_bias=False)
        inject_lora_to_model(encoder, LORA_CONF)
        return encoder

    torch.manual_seed(777)
    # As before, when the LoRA layers always had a bias
    legacy = build()
    layers = [m for m in legacy.modules() if isinstance(m, Linear)]
    without_bias = [m for m in layers if m.bias is None]
    assert len(without_bias) > 0
    for layer in without_bias:
        layer.bias = torch.nn.Parameter(torch.randn(layer.out_features))
    for layer in layers:
        torch.nn.init.normal_(layer.lora_B)
    path = str(tmp_path / 'step_1.pt')
    torch.save(legacy.state_dict(), path)

    encoder = build()
    load_checkpoint(encoder, path)
    xs, xs_lens = torch.randn(1, 40, 80), torch.tensor([40])
    expected, _ = legacy.eval()(xs, xs_lens)
    actual, _ = encoder.eval()(xs, xs_lens)
    torch.testing.assert_close(actual, expected)
    # So a resumed training can go on with the same weights
    names = [name for name, _ in legacy.named_parameters()]
    assert [name for name, _ in encoder.named_parameters()] == names
