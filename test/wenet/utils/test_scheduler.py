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


@pytest.mark.parametrize('scheduler_class, conf', [
    (WarmupLR, {
        'warmup_steps': 4
    }),
    (WarmupLR, {
        'warmup_steps': [4, 0]
    }),
    (NoamHoldAnnealing, {
        'warmup_steps': 4,
        'hold_steps': 3,
        'max_steps': 10,
        'min_lr': 1e-5
    }),
])
def test_resumed_training_uses_the_same_lrs(scheduler_class, conf):
    expected = update(*create(scheduler_class, conf, -1), 12)
    for num_updates in range(1, 12):
        # The first update is step 0
        optimizer, scheduler = create(scheduler_class, conf, num_updates - 1)
        lrs = [group['lr'] for group in optimizer.param_groups]
        assert scheduler.get_last_lr() == lrs
        assert update(optimizer, scheduler,
                      12 - num_updates) == expected[num_updates:]
