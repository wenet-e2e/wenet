import pytest
import torch

from wenet.models.transformer.label_smoothing_loss import LabelSmoothingLoss


@pytest.mark.parametrize("smoothing", [0.0, 0.1])
def test_length_normalization_ignores_all_padding(smoothing):
    criterion = LabelSmoothingLoss(4, -1, smoothing, normalize_length=True)
    logits = torch.randn(2, 3, 4, requires_grad=True)
    target = torch.full((2, 3), -1)

    loss = criterion(logits, target)
    assert loss.item() == 0.0
    loss.backward()
    torch.testing.assert_close(logits.grad, torch.zeros_like(logits))


def test_traced_length_normalization_follows_target():
    criterion = LabelSmoothingLoss(4, -1, 0.1, normalize_length=True)
    logits = torch.zeros(2, 3, 4)
    target = torch.tensor([[1, 2, -1], [2, 1, -1]])
    traced = torch.jit.trace(criterion, (logits, target))

    shorter = torch.tensor([[1, -1, -1], [2, -1, -1]])
    torch.testing.assert_close(traced(logits, shorter),
                               criterion(logits, shorter))
