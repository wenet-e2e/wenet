import argparse

import yaml

from wenet.utils.train_utils import add_lora_args


def test_default_lora_init_yaml_can_be_read():
    args = add_lora_args(argparse.ArgumentParser()).parse_args([])
    with open(args.lora_init_yaml, 'r', encoding='utf8') as fin:
        configs = yaml.safe_load(fin)
    # The keys that reinit_lora reads
    assert {'init_batch_size', 'init_iters', 'init_config'} <= set(configs)
