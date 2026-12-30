import argparse
import copy

import yaml

from wenet.utils.init_tokenizer import init_tokenizer
from wenet.utils.train_utils import (add_dataset_args, add_lora_args,
                                     init_dataset_and_dataloader)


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


def test_dataloaders_without_workers():
    data = 'test/resources/dataset/data.list'
    configs = {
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
    tokenizer = init_tokenizer(configs)

    def get_keys(*options):
        parser = add_dataset_args(argparse.ArgumentParser())
        args = parser.parse_args(
            ['--train_data', data, '--cv_data', data, *options])
        loaders = init_dataset_and_dataloader(args, copy.deepcopy(configs),
                                              tokenizer)[2:]
        # Two epochs of train and cv
        return [
            sorted(key for batch in loader for key in batch['keys'])
            for loader in loaders for _ in range(2)
        ]

    # The default of --num_workers is 0
    keys = get_keys()
    assert all(len(epoch_keys) > 0 for epoch_keys in keys)
    assert keys == get_keys('--num_workers', '1', '--prefetch', '2')
