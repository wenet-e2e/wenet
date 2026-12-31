from argparse import Namespace
from contextlib import nullcontext

import pytest
import torch
import torch.distributed as dist
import yaml

from wenet.utils.checkpoint import load_checkpoint
from wenet.utils.executor import Executor
from wenet.utils.train_utils import init_optimizer_and_scheduler, save_model


class StepModel(torch.nn.Module):
    """Records the steps it gets in the batch"""

    no_sync = nullcontext

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))
        self.steps = []
        self.cv_steps = []

    def forward(self, batch, device):
        steps = self.steps if self.training else self.cv_steps
        steps.append(batch.get('steps'))
        return {'loss': self.weight.sum()}


class DeepSpeedModel(StepModel):
    """Counts micro steps like the DeepSpeed engine, also across epochs"""

    def __init__(self, accum_grad):
        super().__init__()
        self.accum_grad = accum_grad
        self.micro_steps = 0

    def is_gradient_accumulation_boundary(self):
        return (self.micro_steps + 1) % self.accum_grad == 0

    def backward(self, loss):
        loss.backward()
        return loss

    def step(self):
        self.micro_steps += 1

    def get_global_grad_norm(self):
        return 0.0


@pytest.fixture
def process_group(tmp_path):
    dist.init_process_group('gloo',
                            init_method='file://{}'.format(tmp_path / 'init'),
                            rank=0,
                            world_size=1)
    yield
    dist.destroy_process_group()


def get_data(num_batches):
    return [{'target_lengths': torch.ones(1)} for _ in range(num_batches)]


def test_model_gets_the_training_step():
    model = StepModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    configs = {'accum_grad': 2}
    data = get_data(4)

    # resume after step 99, one step is one update of the parameters
    executor = Executor(global_step=99)
    executor.train(model, optimizer, scheduler, data, data, None, configs,
                   None, None)
    assert model.steps == [100, 100, 101, 101]

    # cv uses the step of the training, not the index of the cv batch
    executor.cv(model, data, configs)
    assert model.cv_steps == [102] * 4


class Trainer:
    """The parts of wenet/bin/train.py that use the step"""

    def __init__(self, model_dir, checkpoint=None):
        self.model = StepModel()
        infos = load_checkpoint(self.model, checkpoint) if checkpoint else {}
        self.configs = {
            'accum_grad': 2,
            'save_interval': 2,
            'train_engine': 'torch_ddp',
            'model_dir': str(model_dir),
            'optim': 'adam',
            'optim_conf': {
                'lr': 0.002
            },
            'scheduler': 'warmuplr',
            'scheduler_conf': {
                'warmup_steps': 10
            }
        }
        ddp_model = torch.nn.parallel.DistributedDataParallel(self.model)
        self.ddp_model, self.optimizer, self.scheduler = \
            init_optimizer_and_scheduler(Namespace(train_engine='torch_ddp'),
                                         dict(self.configs, init_infos=infos),
                                         ddp_model)
        self.executor = Executor(global_step=infos.get('step', -1))

    def run_epoch(self, epoch):
        self.model.steps.clear()
        self.model.cv_steps.clear()
        self.configs['epoch'] = epoch
        self.executor.train(self.ddp_model, self.optimizer, self.scheduler,
                            get_data(4), get_data(1), None, self.configs, None,
                            None)
        loss_dict = self.executor.cv(self.ddp_model, get_data(1), self.configs)
        lrs = [group['lr'] for group in self.optimizer.param_groups]
        save_model(
            self.ddp_model, {
                'lrs': lrs,
                'step': self.executor.step,
                'tag': 'epoch_{}'.format(epoch),
                'loss_dict': loss_dict,
                **self.configs
            })
        return (list(self.model.steps), list(self.model.cv_steps),
                self.scheduler.last_epoch, lrs)


@pytest.mark.parametrize('tag', ['step_1', 'epoch_0'])
def test_resume_is_like_uninterrupted_training(process_group, tmp_path, tag):
    trainer = Trainer(tmp_path)
    steps, cv_steps, _, _ = trainer.run_epoch(0)
    assert steps == [0, 0, 1, 1]
    # step_1 and epoch_0 have the same weights, so the same step in cv
    assert cv_steps == [2, 2]
    # The files are written as before
    for name, step in [('step_1', 1), ('epoch_0', 2)]:
        infos = yaml.safe_load((tmp_path / (name + '.yaml')).read_text())
        assert (infos['tag'], infos['step']) == (name, step)

    expected_start_lrs = [
        group['lr'] for group in trainer.optimizer.param_groups
    ]
    expected = trainer.run_epoch(1)
    assert expected[:3] == ([2, 2, 3, 3], [4, 4], 3)
    resume_dir = tmp_path / 'resume'
    resume_dir.mkdir()
    resumed = Trainer(resume_dir, str(tmp_path / '{}.pt'.format(tag)))
    # The first update after the resume uses the lr of the next step
    resumed_start_lrs = [
        group['lr'] for group in resumed.optimizer.param_groups
    ]
    assert resumed_start_lrs == expected_start_lrs
    assert resumed.run_epoch(1) == expected
    assert (resume_dir / 'step_3.pt').exists()


@pytest.mark.parametrize(
    'infos',
    [
        {'tag': 'step_1', 'step': 1, 'lrs': [0.1]},
        {'tag': 'epoch_0', 'step': 2, 'lrs': [0.1]},
        # v3.0 started to count from -1
        {'tag': 'epoch_0', 'step': 1, 'lr': 0.1},
    ])  # yapf: disable
def test_step_of_existing_checkpoints(tmp_path, infos):
    model = StepModel()
    torch.save(model.state_dict(), tmp_path / 'model.pt')
    (tmp_path / 'model.yaml').write_text(yaml.dump(infos))
    # Two updates were done, steps 0 and 1
    assert load_checkpoint(model, str(tmp_path / 'model.pt'))['step'] == 1


@pytest.mark.parametrize('engine, steps, saved', [
    ('torch_ddp', [0, 0, 1, 1, 1, 2], ['step_1']),
    ('deepspeed', [0, 0, 1, 1, 2, 2], ['step_1', 'step_2']),
])
def test_uneven_epochs(process_group, monkeypatch, engine, steps, saved):
    model = DeepSpeedModel(2) if engine == 'deepspeed' else StepModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    configs = {
        'accum_grad': 2,
        'save_interval': 1,
        'timeout': 30,
        'train_engine': engine
    }
    tags = []
    monkeypatch.setattr('wenet.utils.executor.save_model',
                        lambda model, info_dict: tags.append(info_dict['tag']))

    # torch starts to count the batches again in every epoch, DeepSpeed does not
    executor = Executor(global_step=-1)
    for _ in range(2):
        executor.train(model, optimizer, scheduler, get_data(3), get_data(1),
                       None, configs, None, None)
    assert model.steps == steps
    assert tags == saved
    if engine == 'torch_ddp':
        assert executor.step == scheduler.last_epoch
