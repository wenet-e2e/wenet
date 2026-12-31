import torch

from wenet.utils.common import reverse_pad_list


def test_reverse_pad_list_mixed_lengths():
    tokens = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8], [9, 0, 1, 2]])
    lengths = torch.tensor([2, 0, 3], dtype=torch.int32)
    expected = torch.tensor([[2, 1, -2], [-2, -2, -2], [1, 0, 9]],
                            dtype=torch.int32)
    for reverse in (reverse_pad_list, torch.jit.script(reverse_pad_list)):
        actual = reverse(tokens, lengths, -2.)
        assert actual.dtype == expected.dtype
        assert torch.equal(actual, expected)
        assert reverse(tokens, torch.zeros_like(lengths)).shape == (3, 0)


def test_reverse_pad_list_lengths_include_sos():
    tokens = torch.tensor([[1, 2, 3], [4, 5, -1]])
    lengths = torch.tensor([4, 3])
    expected = torch.tensor([[3, 2, 1], [-1, 5, 4]], dtype=torch.int32)
    assert torch.equal(reverse_pad_list(tokens, lengths), expected)


def test_reverse_pad_list_traced_batch_size():
    tokens = torch.tensor([[1, 2, 3], [4, 5, 6]])
    lengths = torch.tensor([3, 1])
    traced = torch.jit.trace(reverse_pad_list, (tokens, lengths))

    # Both the batch size and the longest valid prefix can change.
    result = traced(tokens[:1], torch.tensor([2]))
    assert torch.equal(result, torch.tensor([[2, 1]]))


def test_reverse_pad_list_edge_cases():
    cases = [
        (torch.tensor([[7]]), torch.tensor([1]),
         torch.tensor([[7]], dtype=torch.int32)),
        (torch.tensor([[7]]), torch.tensor([5]),
         torch.tensor([[7]], dtype=torch.int32)),
        (torch.tensor([[7]]), torch.tensor([0]),
         torch.empty((1, 0), dtype=torch.int32)),
        (torch.tensor([[1, 2, 3], [4, 5, 6]]), torch.tensor([0, 0]),
         torch.empty((2, 0), dtype=torch.int32)),
        (torch.zeros((2, 0), dtype=torch.long), torch.zeros(2),
         torch.empty((2, 0), dtype=torch.int32)),
    ]
    reverse_fns = (reverse_pad_list, torch.jit.script(reverse_pad_list))
    for tokens, lengths, expected in cases:
        for reverse in reverse_fns:
            actual = reverse(tokens, lengths)
            assert actual.dtype == expected.dtype
            assert actual.shape == expected.shape
            assert torch.equal(actual, expected)


def test_reverse_pad_list_traced_shapes():
    tokens = torch.tensor([[1, 2, 3], [4, 5, 6]])
    lengths = torch.tensor([3, 1])
    traced = torch.jit.trace(reverse_pad_list, (tokens, lengths))

    wider = torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]])
    result = traced(wider, torch.tensor([4, 1]))
    assert result.dtype == torch.int32
    assert torch.equal(
        result, torch.tensor([[4, 3, 2, 1], [6, -1, -1, -1]]))

    # Lengths past the token width are clamped while tracing.
    result = traced(wider, torch.tensor([9, 1]))
    assert torch.equal(
        result, torch.tensor([[5, 4, 3, 2, 1], [6, -1, -1, -1, -1]]))

    assert traced(wider, torch.tensor([0, 0])).shape == (2, 0)
    result = traced(torch.tensor([[9]]), torch.tensor([1]))
    assert torch.equal(result, torch.tensor([[9]]))
