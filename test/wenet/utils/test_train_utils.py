import argparse

import yaml

from wenet.utils.train_utils import add_lora_args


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
