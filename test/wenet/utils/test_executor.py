from contextlib import nullcontext

import torch

from wenet.utils.executor import Executor


class StepModel(torch.nn.Module):
    """Records the steps it gets in the batch"""

    no_sync = nullcontext

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))
        self.steps = []

    def forward(self, batch, device):
        self.steps.append(batch.get('steps'))
        return {'loss': self.weight.sum()}


def test_model_gets_the_training_step():
    model = StepModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    configs = {'accum_grad': 2}
    data = [{'target_lengths': torch.ones(1)} for _ in range(4)]

    # resume after step 99, one step is one update of the parameters
    executor = Executor(global_step=99)
    executor.train(model, optimizer, scheduler, data, data, None, configs,
                   None, None)
    assert model.steps == [100, 100, 101, 101]

    # cv uses the step of the training, not the index of the cv batch
    model.steps.clear()
    executor.cv(model, data, configs)
    assert model.steps == [102] * 4
