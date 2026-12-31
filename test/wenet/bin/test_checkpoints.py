import os
import subprocess
import sys

import torch
import yaml

CONFIG = {
    'encoder': 'transformer',
    'encoder_conf': {
        'output_size': 16,
        'attention_heads': 2,
        'linear_units': 16,
        'num_blocks': 1
    },
    'decoder': 'transformer',
    'decoder_conf': {
        'attention_heads': 2,
        'linear_units': 16,
        'num_blocks': 1
    },
    'tokenizer': 'char',
    'tokenizer_conf': {
        'symbol_table_path': 'test/resources/aishell2.words.txt',
        'non_lang_syms_path': None
    },
    'ctc': 'ctc',
    'ctc_conf': {
        'ctc_blank_id': 0
    },
    'cmvn': None,
    'model': 'asr_model',
    'model_conf': {
        'ctc_weight': 0.3
    },
    'dataset_conf': {
        'fbank_conf': {
            'num_mel_bins': 80
        },
        'shuffle': False,
        'sort': False,
        'batch_conf': {
            'batch_size': 2
        }
    },
    'grad_clip': 5,
    'accum_grad': 1,
    'max_epoch': 1,
    'log_interval': 1,
    'optim': 'adam',
    'optim_conf': {
        'lr': 0.002
    },
    'scheduler': 'warmuplr',
    'scheduler_conf': {
        'warmup_steps': 10
    },
}


def run(script, *args):
    env = dict(os.environ,
               PYTHONPATH=os.getcwd(),
               RANK='0',
               LOCAL_RANK='0',
               WORLD_SIZE='1',
               MASTER_ADDR='127.0.0.1',
               MASTER_PORT='0')
    result = subprocess.run([sys.executable, script, *map(str, args)],
                            env=env,
                            capture_output=True,
                            text=True)
    assert result.returncode == 0, result.stderr[-2000:]


def test_final_checkpoint_is_the_last_epoch(tmp_path):
    config = tmp_path / 'conf.yaml'
    config.write_text(yaml.dump(CONFIG))
    # A link that points nowhere, as left by an earlier training
    final = tmp_path / 'final.pt'
    final.symlink_to('0.pt')
    data = 'test/resources/dataset/data.list'
    run('wenet/bin/train.py', '--device', 'cpu', '--ddp.dist_backend', 'gloo',
        '--config', config, '--train_data', data, '--cv_data', data,
        '--model_dir', tmp_path, '--tensorboard_dir', tmp_path / 'tensorboard',
        '--num_workers', 1, '--prefetch', 2)
    assert final.samefile(tmp_path / 'epoch_0.pt')


def test_freeze_modules(tmp_path):
    config = tmp_path / 'conf.yaml'
    config.write_text(yaml.dump(CONFIG))
    data = 'test/resources/dataset/data.list'
    run('wenet/bin/train.py', '--device', 'cpu', '--ddp.dist_backend', 'gloo',
        '--config', config, '--train_data', data, '--cv_data', data,
        '--model_dir', tmp_path, '--tensorboard_dir', tmp_path / 'tensorboard',
        '--num_workers', 1, '--prefetch', 2, '--freeze_modules', 'encoder')
    before = torch.load(tmp_path / 'init.pt')
    after = torch.load(tmp_path / 'epoch_0.pt')
    changed = [
        name for name in before if not torch.equal(before[name], after[name])
    ]
    # The training updates the other modules, but not the encoder
    assert any(name.startswith('decoder.') for name in changed)
    assert any(name.startswith('ctc.') for name in changed)
    assert any(name.startswith('encoder.') for name in before)
    assert not any(name.startswith('encoder.') for name in changed)


def test_freeze_modules_with_lora(tmp_path):
    config = tmp_path / 'conf.yaml'
    config.write_text(yaml.dump(CONFIG))
    data = 'test/resources/dataset/data.list'
    run('wenet/bin/train.py', '--device', 'cpu', '--ddp.dist_backend', 'gloo',
        '--config', config, '--train_data', data, '--cv_data', data,
        '--model_dir', tmp_path, '--tensorboard_dir', tmp_path / 'tensorboard',
        '--num_workers', 1, '--prefetch', 2, '--use_lora', 'true',
        '--freeze_modules', 'encoder')
    before = torch.load(tmp_path / 'init.pt')
    after = torch.load(tmp_path / 'epoch_0.pt')
    # LoRA parameters inside the frozen module are frozen too
    assert any(name.startswith('encoder.') and 'lora_' in name
               for name in before)
    changed = [
        name for name in before if not torch.equal(before[name], after[name])
    ]
    assert any(name.startswith('decoder.') for name in changed)
    assert any(name.startswith('ctc.') for name in changed)
    assert not any(name.startswith('encoder.') for name in changed)


def test_average_last_checkpoints(tmp_path):
    names = ['init', 'epoch_0', 'epoch_1', 'epoch_2', 'avg_3']
    for i, name in enumerate(names):
        path = tmp_path / '{}.pt'.format(name)
        torch.save({'weight': torch.tensor([10.0**i])}, path)
        os.utime(path, (i, i))
    (tmp_path / 'final.pt').symlink_to('epoch_2.pt')

    dst = tmp_path / 'avg_2.pt'
    run('wenet/bin/average_model.py', '--dst_model', dst, '--src_path',
        tmp_path, '--num', 2)
    # epoch_1 and epoch_2
    assert torch.load(dst)['weight'].item() == (100 + 1000) / 2


def test_average_best_checkpoints_skips_invalid_validation_losses(tmp_path):
    losses = [{'acc': 0.0}, {'loss': float('nan')}, {'loss': -float('inf')},
              {'loss': 0.2}, {'loss': 0.7}, {'loss': 0.1}]
    for step, loss_dict in enumerate(losses):
        tag = 'step_{}'.format(step)
        info = dict(epoch=0, step=step, tag=tag, loss_dict=loss_dict)
        (tmp_path / (tag + '.yaml')).write_text(yaml.safe_dump(info))
        torch.save({'weight': torch.tensor([float(step)])},
                   tmp_path / (tag + '.pt'))

    dst = tmp_path / 'avg_2.pt'
    run('wenet/bin/average_model.py', '--dst_model', dst, '--src_path',
        tmp_path, '--val_best', '--num', 2)
    # The two lowest finite losses are at steps 5 and 3.
    assert torch.load(dst)['weight'].item() == (5 + 3) / 2


def test_average_best_requires_enough_valid_checkpoints(tmp_path):
    info = dict(epoch=0, step=0, tag='epoch_0', loss_dict={'loss': 0.2})
    (tmp_path / 'epoch_0.yaml').write_text(yaml.safe_dump(info))
    info.update(step=1, tag='epoch_1', loss_dict={'loss': float('inf')})
    (tmp_path / 'epoch_1.yaml').write_text(yaml.safe_dump(info))
    dst = tmp_path / 'avg_2.pt'
    result = subprocess.run([
        sys.executable, 'wenet/bin/average_model.py', '--src_path',
        str(tmp_path), '--dst_model', str(dst), '--val_best', '--num', '2'
    ], capture_output=True, text=True)
    assert result.returncode != 0
    assert 'Expected 2 checkpoints, found 1' in result.stderr
    assert not dst.exists()


def test_average_best_no_valid_checkpoints(tmp_path):
    info = dict(epoch=0, step=0, tag='step_0')
    (tmp_path / 'step_0.yaml').write_text(yaml.safe_dump(info))
    info.update(step=1, tag='step_1', loss_dict=None)
    (tmp_path / 'step_1.yaml').write_text(yaml.safe_dump(info))
    dst = tmp_path / 'avg_1.pt'
    result = subprocess.run([
        sys.executable, 'wenet/bin/average_model.py', '--src_path',
        str(tmp_path), '--dst_model', str(dst), '--val_best', '--num', '1'
    ], capture_output=True, text=True)
    assert result.returncode != 0
    assert 'step_0.yaml' in result.stderr
    assert 'step_1.yaml' in result.stderr
    assert 'Expected 1 checkpoints, found 0' in result.stderr
    assert not dst.exists()
