import warnings

import pytest
import torch

from wenet.models.sensevoice.sensevoice_small_model import SanmEncoderWithTp


def _make_encoder_pair(**overrides):
    kwargs = {
        'input_size': 24,
        'tp_blocks': 2,
        'output_size': 32,
        'attention_heads': 2,
        'linear_units': 64,
        'num_blocks': 2,
        'dropout_rate': 0.0,
        'positional_dropout_rate': 0.0,
        'attention_dropout_rate': 0.0,
        'kernel_size': 3,
        'normalize_before': True,
    }
    kwargs.update(overrides)
    ref = SanmEncoderWithTp(**kwargs, gradient_checkpointing=False)
    ckpt = SanmEncoderWithTp(**kwargs, gradient_checkpointing=True)
    ckpt.load_state_dict(ref.state_dict(), strict=True)
    return ref, ckpt


@pytest.mark.parametrize(
    'input_size,output_size,tp_blocks,normalize_before',
    [
        (24, 32, 2, True),
        (32, 32, 2, False),
        (16, 16, 0, True),
    ],
)
def test_sanm_encoder_with_tp_gradient_checkpointing(
    input_size, output_size, tp_blocks, normalize_before
):
    torch.manual_seed(777)
    ref, ckpt = _make_encoder_pair(
        input_size=input_size,
        output_size=output_size,
        tp_blocks=tp_blocks,
        normalize_before=normalize_before,
    )
    ref.train()
    ckpt.train()

    xs = torch.randn(2, 10, input_size)
    xs_lens = torch.tensor([10, 7], dtype=torch.long)

    out_ref, mask_ref = ref(xs, xs_lens)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        out_ckpt, mask_ckpt = ckpt(xs, xs_lens)

    assert not any('use_reentrant' in str(w.message) for w in caught)
    assert torch.equal(mask_ref, mask_ckpt)
    torch.testing.assert_close(out_ckpt, out_ref, rtol=1e-5, atol=1e-6)

    ref.zero_grad()
    (out_ref * mask_ref.transpose(1, 2)).sum().backward()
    ckpt.zero_grad()
    (out_ckpt * mask_ckpt.transpose(1, 2)).sum().backward()

    tp_grads_checked = 0
    for (name1, param1), (name2, param2) in zip(
            ref.named_parameters(),
            ckpt.named_parameters(),
    ):
        assert name1 == name2
        if param1.grad is None:
            assert param2.grad is None
        else:
            assert param2.grad is not None, f'Missing grad for {name2}'
            torch.testing.assert_close(
                param2.grad, param1.grad, rtol=1e-5, atol=1e-6
            )
            if name1.startswith('tp_encoders.'):
                tp_grads_checked += 1
    assert (tp_grads_checked > 0) == (tp_blocks > 0)


def test_sanm_encoder_with_tp_gradient_checkpointing_eval():
    torch.manual_seed(777)
    ref, ckpt = _make_encoder_pair()
    ref.eval()
    ckpt.eval()

    xs = torch.randn(2, 8, 24)
    xs_lens = torch.tensor([8, 5], dtype=torch.long)
    with torch.no_grad():
        out_ref, mask_ref = ref(xs, xs_lens)
        out_ckpt, mask_ckpt = ckpt(xs, xs_lens)
    assert torch.equal(mask_ref, mask_ckpt)
    torch.testing.assert_close(out_ckpt, out_ref, rtol=1e-5, atol=1e-6)
