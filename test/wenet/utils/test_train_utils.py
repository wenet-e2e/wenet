import argparse
import copy

import pytest
import torch
import yaml

from wenet.models.finetune.lora.utils import (inject_lora_to_model,
                                              mark_only_lora_as_trainable)
from wenet.models.transformer.encoder import TransformerEncoder
from wenet.utils.init_tokenizer import init_tokenizer
from wenet.utils.train_utils import (add_dataset_args, add_lora_args,
                                     add_model_args, freeze_modules,
                                     init_dataset_and_dataloader, reinit_lora)

DATA = 'test/resources/dataset/data.list'


def dataset_configs(dataset='asr'):
    return {
        'dataset': dataset,
        'tokenizer': 'char',
        'tokenizer_conf': {
            'symbol_table_path': 'test/resources/aishell2.words.txt',
            'non_lang_syms_path': None
        },
        'dataset_conf': {
            'shuffle': False,
            'sort': False,
            'batch_conf': {
                'batch_size': 1
            }
        }
    }


def dataset_args(*options):
    parser = add_dataset_args(argparse.ArgumentParser())
    return parser.parse_args(
        ['--train_data', DATA, '--cv_data', DATA, *options])


def build_loaders(configs, tokenizer, *options):
    args = dataset_args(*options)
    return init_dataset_and_dataloader(args, copy.deepcopy(configs),
                                       tokenizer)[2:]


def read_keys(loaders):
    # Two epochs of train and cv
    return [
        sorted(key for batch in loader for key in batch['keys'])
        for loader in loaders for _ in range(2)
    ]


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


def test_dataloader_worker_options():
    configs = dataset_configs()
    tokenizer = init_tokenizer(configs)
    cases = [
        ((), {
            'num_workers': 0,
            'persistent_workers': False,
            'prefetch_factor': None
        }),
        (('--num_workers', '1'), {
            'num_workers': 1,
            'persistent_workers': True,
            'prefetch_factor': 100
        }),
        (('--num_workers', '2', '--prefetch', '3'), {
            'num_workers': 2,
            'persistent_workers': True,
            'prefetch_factor': 3
        }),
    ]
    for options, expected in cases:
        for loader in build_loaders(configs, tokenizer, *options):
            assert loader.num_workers == expected['num_workers']
            assert loader.persistent_workers == expected[
                'persistent_workers']
            assert loader.prefetch_factor == expected['prefetch_factor']


@pytest.mark.parametrize('dataset_type', ['asr', 'ssl'])
def test_dataloaders_without_workers(dataset_type):
    configs = dataset_configs(dataset_type)
    tokenizer = init_tokenizer(configs)

    # The default of --num_workers is 0
    loaders = build_loaders(configs, tokenizer)
    for loader in loaders:
        assert loader.num_workers == 0
        assert loader.persistent_workers is False
        assert loader.prefetch_factor is None
    keys = read_keys(loaders)
    assert all(len(epoch_keys) > 0 for epoch_keys in keys)

    loaders = build_loaders(configs, tokenizer, '--num_workers', '1',
                            '--prefetch', '2')
    for loader in loaders:
        assert loader.persistent_workers is True
        assert loader.prefetch_factor == 2
    assert keys == read_keys(loaders)


@pytest.mark.parametrize('dataset_type', ['asr', 'ssl'])
def test_dataloaders_with_pin_memory_without_workers(dataset_type):
    configs = dataset_configs(dataset_type)
    tokenizer = init_tokenizer(configs)
    for loader in build_loaders(configs, tokenizer, '--pin_memory'):
        assert loader.num_workers == 0
        assert loader.pin_memory is True
        assert sorted(key for batch in loader for key in batch['keys'])


def test_reinit_lora_without_workers(tmp_path):
    configs = dataset_configs()
    tokenizer = init_tokenizer(configs)
    lora_yaml = tmp_path / 'lora.yaml'
    lora_yaml.write_text(yaml.safe_dump({
        'init_batch_size': 1,
        'init_iters': 1,
        'init_config': {
            'mode': 'simple',
            'lora_A': 'unit',
            'lora_B': 'unit'
        }
    }))
    parser = add_dataset_args(add_lora_args(argparse.ArgumentParser()))
    for num_workers in ['0', '1']:
        args = parser.parse_args([
            '--train_data', DATA, '--cv_data', DATA, '--num_workers',
            num_workers, '--lora_init_yaml',
            str(lora_yaml)
        ])
        args.model_dir = str(tmp_path)
        # reinit_lora builds its dataloader before inspecting the model
        reinit_lora(torch.nn.Linear(2, 2), args, configs, tokenizer)
        assert (tmp_path / 'lora_init.pt').exists()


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
