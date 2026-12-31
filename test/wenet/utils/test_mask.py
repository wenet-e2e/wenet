import pytest
import torch

from wenet.utils.mask import add_optional_chunk_mask, subsequent_chunk_mask


@pytest.mark.parametrize(
    "size, chunk_size",
    [(0, 3), (1, 4), (7, 1), (7, 3), (7, 10), (12, 4)]
)
@pytest.mark.parametrize("left", [-1, 0, 1, 3])
def test_subsequent_chunk_mask(size, chunk_size, left):
    # All frames within a chunk share the same attention window.
    expected = torch.zeros(size, size, dtype=torch.bool)
    for start in range(0, size, chunk_size):
        first = 0 if left < 0 else max(0, start - left * chunk_size)
        expected[start:start + chunk_size, first:start + chunk_size] = True

    mask = subsequent_chunk_mask(size, chunk_size, left)
    assert mask.dtype == torch.bool
    assert torch.equal(mask, expected)


@pytest.mark.parametrize("left", [-1, 0, 2])
def test_subsequent_chunk_mask_zero_length_zero_chunk_size(left):
    # Dynamic chunk training uses chunk_size=max_len, which is zero here.
    mask = subsequent_chunk_mask(0, 0, left)
    assert mask.shape == (0, 0)
    assert mask.dtype == torch.bool


@pytest.mark.parametrize("max_len", [0, 1])
@pytest.mark.parametrize("use_dynamic_left_chunk", [False, True])
@pytest.mark.parametrize("enable_full_context", [False, True])
def test_add_optional_chunk_mask_short_sequences(
    max_len,
    use_dynamic_left_chunk,
    enable_full_context,
):
    xs = torch.zeros(2, max_len, 4)
    masks = torch.ones(2, 1, max_len, dtype=torch.bool)

    chunk_masks = add_optional_chunk_mask(
        xs,
        masks,
        use_dynamic_chunk=True,
        use_dynamic_left_chunk=use_dynamic_left_chunk,
        decoding_chunk_size=0,
        static_chunk_size=0,
        num_decoding_left_chunks=-1,
        enable_full_context=enable_full_context,
    )

    assert chunk_masks.shape == (2, max_len, max_len)
    assert chunk_masks.dtype == torch.bool
    if max_len == 1:
        assert torch.equal(chunk_masks, torch.ones(2, 1, 1, dtype=torch.bool))


@pytest.mark.parametrize(
    "max_len,enable_full_context",
    [
        (2, True),
        (2, False),
        (10, False),
    ],
)
def test_add_optional_chunk_mask_dynamic_left_chunk_zero_left_chunks(
    max_len,
    enable_full_context,
):
    xs = torch.zeros(2, max_len, 4)
    masks = torch.ones(2, 1, max_len, dtype=torch.bool)

    for seed in range(50):
        torch.manual_seed(seed)
        chunk_masks = add_optional_chunk_mask(
            xs,
            masks,
            use_dynamic_chunk=True,
            use_dynamic_left_chunk=True,
            decoding_chunk_size=0,
            static_chunk_size=0,
            num_decoding_left_chunks=-1,
            enable_full_context=enable_full_context,
        )
        assert chunk_masks.shape == (2, max_len, max_len)
        assert chunk_masks.dtype == torch.bool


def test_add_optional_chunk_mask_torchscript_compatible():
    scripted = torch.jit.script(add_optional_chunk_mask)
    xs = torch.zeros(2, 1, 4)
    masks = torch.ones(2, 1, 1, dtype=torch.bool)

    chunk_masks = scripted(
        xs,
        masks,
        True,
        True,
        0,
        0,
        -1,
        True,
        25,
    )
    assert torch.equal(chunk_masks, torch.ones(2, 1, 1, dtype=torch.bool))

    # Also exercise the chunk gather path with bounded left context.
    xs = torch.zeros(2, 7, 4)
    masks = torch.ones(2, 1, 7, dtype=torch.bool)
    chunk_masks = scripted(
        xs,
        masks,
        False,
        False,
        0,
        3,
        1,
        True,
        25,
    )
    expected = masks & subsequent_chunk_mask(7, 3, 1).unsqueeze(0)
    assert torch.equal(chunk_masks, expected)
