import pytest
import torch

from wenet.utils.scheduler import NoamHoldAnnealing, WarmupLR


def create(scheduler_class, conf, step):
    groups = [{
        'params': [torch.nn.Parameter(torch.zeros(1))],
        'lr': lr
    } for lr in (0.002, 0.0005)]
    optimizer = torch.optim.Adam(groups)
    scheduler = scheduler_class(optimizer, **conf)
    scheduler.set_step(step)
    return optimizer, scheduler


def update(optimizer, scheduler, num_updates):
    """Return the lrs that each update used."""
    lrs = []
    for _ in range(num_updates):
        lrs.append([group['lr'] for group in optimizer.param_groups])
        optimizer.step()
        scheduler.step()
    return lrs


SCHEDULERS = [
    (WarmupLR, {
        'warmup_steps': 4
    }),
    (WarmupLR, {
        'warmup_steps': [4, 0]
    }),
    (WarmupLR, {
        'warmup_steps': 0
    }),
    (NoamHoldAnnealing, {
        'warmup_steps': 4,
        'hold_steps': 3,
        'max_steps': 10,
        'min_lr': 1e-5
    }),
]


@pytest.mark.parametrize('scheduler_class, conf', SCHEDULERS)
def test_resumed_training_uses_the_same_lrs(scheduler_class, conf):
    total_updates = 20
    expected = update(*create(scheduler_class, conf, -1), total_updates)
    for num_updates in range(1, total_updates):
        # The first update is step 0
        step = num_updates - 1
        optimizer, scheduler = create(scheduler_class, conf, step)
        lrs = [group['lr'] for group in optimizer.param_groups]
        assert scheduler.last_epoch == step
        assert scheduler.get_last_lr() == lrs
        assert update(optimizer, scheduler,
                      total_updates - num_updates) == expected[num_updates:]


@pytest.mark.parametrize('scheduler_class, conf', SCHEDULERS)
def test_new_training_keeps_its_first_lr(scheduler_class, conf):
    optimizer, scheduler = create(scheduler_class, conf, -1)
    lrs = [group['lr'] for group in optimizer.param_groups]
    assert scheduler.last_epoch == -1
    assert scheduler.get_last_lr() == lrs
    # set_step(-1) is used by a new training and must not change the lr
    scheduler.set_step(-1)
    assert scheduler.last_epoch == -1
    assert scheduler.get_last_lr() == lrs
    assert [group['lr'] for group in optimizer.param_groups] == lrs


@pytest.mark.parametrize('scheduler_class, conf', SCHEDULERS)
@pytest.mark.parametrize('step', [0, 5, 18])
def test_set_step_restores_scheduler_state(scheduler_class, conf, step):
    optimizer, scheduler = create(scheduler_class, conf, -1)
    update(optimizer, scheduler, 7)
    scheduler.set_step(step)
    expected_optimizer, expected_scheduler = create(scheduler_class, conf,
                                                    step)
    assert scheduler.last_epoch == step
    assert scheduler.state_dict() == expected_scheduler.state_dict()
    lrs = [group['lr'] for group in optimizer.param_groups]
    assert lrs == [
        group['lr'] for group in expected_optimizer.param_groups
    ]
    assert scheduler.get_last_lr() == lrs
    assert update(optimizer, scheduler,
                  5) == update(expected_optimizer, expected_scheduler, 5)
