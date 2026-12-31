from types import SimpleNamespace

import pytest
import torch

from wenet.models.finetune.lora.layers import Linear
from wenet.models.finetune.lora.utils import (inject_lora_to_model,
                                              reinit_lora_modules)
from wenet.models.paraformer.layers import SanmEncoder
from wenet.models.transformer.encoder import (ConformerEncoder,
                                              TransformerEncoder)
from wenet.utils.checkpoint import load_checkpoint, save_checkpoint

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


@pytest.mark.parametrize(
    "encoder_class, kwargs",
    [
        # linear_k and linear_v are smaller than the input
        (TransformerEncoder, dict(n_kv_head=1, head_dim=8)),
        # linear_q, linear_k and linear_v are smaller, linear_out is larger
        (TransformerEncoder, dict(head_dim=4)),
        # linear_q_k_v is three times as large
        (SanmEncoder, dict()),
    ])
def test_injected_lora_keeps_the_size(encoder_class, kwargs):
    torch.manual_seed(777)
    encoder = encoder_class(80,
                            output_size=16,
                            attention_heads=2,
                            linear_units=16,
                            num_blocks=2,
                            **kwargs).eval()
    xs, xs_lens = torch.randn(1, 40, 80), torch.tensor([40])
    expected, _ = encoder(xs, xs_lens)
    checkpoint = encoder.state_dict()

    lora_list = LORA_CONF['lora_list'] + ['linear_q_k_v']
    inject_lora_to_model(encoder, dict(LORA_CONF, lora_list=lora_list))
    encoder.load_state_dict(checkpoint, strict=False)
    layers = [m for m in encoder.modules() if isinstance(m, Linear)]
    assert any(m.in_features != m.out_features for m in layers)
    actual, _ = encoder.eval()(xs, xs_lens)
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


def build_lora_encoder():
    encoder = TransformerEncoder(80,
                                 output_size=16,
                                 attention_heads=2,
                                 linear_units=16,
                                 num_blocks=1)
    inject_lora_to_model(encoder, LORA_CONF)
    return encoder


# The cv of wenet/bin/train.py merges LoRA into the weights before an epoch
# checkpoint is saved. A step checkpoint is saved in training mode.
@pytest.mark.parametrize("tag, training", [("epoch_0", False),
                                           ("step_0", True)])
@pytest.mark.parametrize("reinit", [False, True])
def test_load_lora_checkpoint_applies_lora_once(tmp_path, tag, training,
                                                reinit):
    torch.manual_seed(777)
    trained = build_lora_encoder()
    for layer in trained.modules():
        if isinstance(layer, Linear):
            torch.nn.init.normal_(layer.lora_B)
    xs, xs_lens = torch.randn(1, 40, 80), torch.tensor([40])
    expected, _ = trained.eval()(xs, xs_lens)
    path = str(tmp_path / '{}.pt'.format(tag))
    save_checkpoint(trained.train(training), path, {
        'tag': tag,
        'train_engine': 'torch_ddp'
    })

    encoder = build_lora_encoder()
    load_checkpoint(encoder, path)
    # A resumed training starts from the weights without LoRA
    for name, value in trained.train().state_dict().items():
        torch.testing.assert_close(encoder.state_dict()[name], value)
    if reinit:
        init_config = SimpleNamespace(mode='simple',
                                      lora_A='unit',
                                      lora_B='unit')
        for name, layer in encoder.named_modules():
            if isinstance(layer, Linear):
                reinit_lora_modules(name, layer, init_config)
    actual, _ = encoder.eval()(xs, xs_lens)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)


# Like in the cache of Hugging Face, there the target has no .pt and no yaml
def test_load_lora_checkpoint_from_link_without_yaml(tmp_path):
    torch.manual_seed(777)
    trained = build_lora_encoder()
    for layer in trained.modules():
        if isinstance(layer, Linear):
            torch.nn.init.normal_(layer.lora_B)
    torch.save(trained.state_dict(), tmp_path / 'blob')
    (tmp_path / 'model.pt').symlink_to(tmp_path / 'blob')

    encoder = build_lora_encoder()
    load_checkpoint(encoder, str(tmp_path / 'model.pt'))
    xs, xs_lens = torch.randn(1, 40, 80), torch.tensor([40])
    torch.testing.assert_close(encoder.eval()(xs, xs_lens)[0],
                               trained.eval()(xs, xs_lens)[0])
