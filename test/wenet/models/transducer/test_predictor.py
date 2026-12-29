from typing import List

import pytest
import torch

from wenet.models.transducer.predictor import RNNPredictor


def _predictor(rnn_type):
    torch.manual_seed(777)
    return RNNPredictor(voca_size=20,
                        embed_size=8,
                        output_size=16,
                        embed_dropout=0.0,
                        hidden_size=12,
                        num_layers=2,
                        rnn_type=rnn_type,
                        dropout=0.0).eval()


class _ForwardStep(torch.nn.Module):

    def __init__(self, predictor):
        super().__init__()
        self.predictor = predictor

    def forward(self, tokens: torch.Tensor, padding: torch.Tensor,
                cache: List[torch.Tensor]):
        return self.predictor.forward_step(tokens, padding, cache)


@pytest.mark.parametrize("rnn_type", ["rnn", "lstm", "gru"])
@pytest.mark.parametrize("jit", [False, True])
def test_rnn_predictor_step_by_step(rnn_type, jit):
    predictor = _predictor(rnn_type)
    tokens = torch.randint(0, 20, (3, 7))
    with torch.no_grad():
        full = predictor(tokens)
        assert full.shape == (3, 7, 16)
        step = _ForwardStep(predictor)
        if jit:
            step = torch.jit.script(step)
        cache = predictor.init_state(3, device=tokens.device)
        padding = torch.zeros(3, 1)
        for i in range(tokens.size(1)):
            out, cache = step(tokens[:, i:i + 1], padding, cache)
            torch.testing.assert_close(out, full[:, i:i + 1])
            # as done for the hypotheses of the beam search
            cache = predictor.cache_to_batch(predictor.batch_to_cache(cache))


@pytest.mark.parametrize("rnn_type", ["rnn", "lstm", "gru"])
def test_rnn_predictor_padding(rnn_type):
    predictor = _predictor(rnn_type)
    tokens = torch.randint(0, 20, (2, 1))
    old_cache = [torch.randn(2, 2, 12), torch.randn(2, 2, 12)]
    with torch.no_grad():
        _, cache = predictor.forward_step(tokens, torch.tensor([[0.], [1.]]),
                                          old_cache)
    # a padded step keeps its state
    assert not torch.equal(cache[0][:, 0], old_cache[0][:, 0])
    for new, old in zip(cache, old_cache):
        torch.testing.assert_close(new[:, 1], old[:, 1])
