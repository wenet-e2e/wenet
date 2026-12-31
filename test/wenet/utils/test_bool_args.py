import argparse

import pytest

from wenet.bin.recognize import get_args
from wenet.utils.train_utils import add_fsdp_args, add_lora_args

VALUES = [('true', True), ('True', True), ('1', True), ('false', False),
          ('False', False), ('0', False), ('', False)]
TRAIN_ARGS = [
    'use_lora', 'only_optimize_lora', 'lora_reinit', 'fsdp_cpu_offload',
    'fsdp_sync_module_states'
]


def get_train_parser():
    return add_fsdp_args(add_lora_args(argparse.ArgumentParser()))


@pytest.mark.parametrize('name', TRAIN_ARGS)
@pytest.mark.parametrize('value, expected', VALUES)
def test_bool_args_of_train(name, value, expected):
    args = get_train_parser().parse_args(['--' + name, value])
    assert getattr(args, name) is expected


def test_defaults_of_bool_args():
    args = get_train_parser().parse_args([])
    enabled = [name for name in TRAIN_ARGS if getattr(args, name)]
    assert enabled == ['fsdp_sync_module_states']


def test_invalid_bool_arg():
    with pytest.raises(SystemExit):
        get_train_parser().parse_args(['--use_lora', 'flase'])


@pytest.mark.parametrize('value, expected', VALUES)
def test_use_lora_of_recognize(monkeypatch, value, expected):
    monkeypatch.setattr('sys.argv', [
        'recognize.py', '--config', 'train.yaml', '--test_data', 'data.list',
        '--checkpoint', 'final.pt', '--result_dir', 'exp', '--use_lora',
        value
    ])
    assert get_args().use_lora is expected
