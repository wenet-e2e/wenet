import argparse

import torch
import yaml

from wenet.models.finetune.lora.utils import (inject_lora_to_model,
                                              mark_only_lora_as_trainable)
from wenet.models.transformer.encoder import TransformerEncoder
from wenet.utils.train_utils import (add_lora_args, add_model_args,
                                     freeze_modules)


def parse_model_args(*extra):
    parser = add_model_args(argparse.ArgumentParser())
    return parser.parse_args([
        '--config', 'config.yaml', '--model_dir', 'model_dir', *extra
    ])


def test_freeze_modules_arg_default_and_list():
    assert parse_model_args().freeze_modules == []
    args = parse_model_args('--freeze_modules', 'encoder,ctc')
    assert args.freeze_modules == ['encoder', 'ctc']
    assert parse_model_args('--freeze_modules', '').freeze_modules == []


def test_freeze_modules_matches_parameter_names_and_blocks_gradients():
    model = torch.nn.Module()
    model.encoder = torch.nn.ModuleList(
        [torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)])
    model.decoder = torch.nn.Linear(2, 2)
    model.ctc = torch.nn.Linear(2, 2)
    freeze_modules(model,
                   parse_model_args('--freeze_modules',
                                    'encoder.0,ctc,missing'))
    for name, param in model.named_parameters():
        frozen = name.startswith(('encoder.0.', 'ctc.'))
        assert param.requires_grad is not frozen, name

    out = model.encoder[1](model.decoder(torch.ones(1, 2)))
    out.sum().backward()
    for name, param in model.named_parameters():
        if name.startswith(('encoder.0.', 'ctc.')):
            assert param.grad is None, name
    assert model.encoder[1].weight.grad is not None
    assert model.decoder.weight.grad is not None


LORA_CONF = {
    'lora_modules': ['encoder.encoders'],
    'lora_attn_attr': ['self_attn'],
    'lora_list': ['linear_out', 'linear_q', 'linear_k', 'linear_v'],
    'lora_rank': 2,
    'lora_alpha': 2,
    'lora_dropout': 0,
}


class LoraModel(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.encoder = TransformerEncoder(80,
                                          output_size=16,
                                          attention_heads=2,
                                          linear_units=16,
                                          num_blocks=1)
        self.decoder = torch.nn.Linear(16, 10)


def test_freeze_modules_with_only_optimize_lora():
    model = LoraModel()
    inject_lora_to_model(model, LORA_CONF)
    mark_only_lora_as_trainable(model, bias='lora_only')
    encoder_lora = [
        name for name, _ in model.named_parameters()
        if name.startswith('encoder.') and 'lora_' in name
    ]
    assert encoder_lora

    freeze_modules(model, parse_model_args('--freeze_modules', 'decoder'))
    for name, param in model.named_parameters():
        if name.startswith('decoder.'):
            assert not param.requires_grad, name
        if name in encoder_lora:
            assert param.requires_grad, name

    freeze_modules(model, parse_model_args('--freeze_modules', 'encoder'))
    for name, param in model.named_parameters():
        if name.startswith('encoder.'):
            assert not param.requires_grad, name


def test_default_lora_init_yaml_can_be_read(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    args = add_lora_args(argparse.ArgumentParser()).parse_args([])
    with open(args.lora_init_yaml, 'r', encoding='utf8') as fin:
        configs = yaml.safe_load(fin)
    # The keys that reinit_lora reads
    assert {'init_batch_size', 'init_iters', 'init_config'} <= set(configs)


def test_lora_init_yaml_override():
    parser = add_lora_args(argparse.ArgumentParser())
    args = parser.parse_args(['--lora_init_yaml', 'custom.yaml'])
    assert args.lora_init_yaml == 'custom.yaml'
