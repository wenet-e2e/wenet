import numpy as np
import pytest
import torch
from torch.nn.utils.rnn import pad_sequence

from wenet.models.ssl.bestrq.bestrq_model import BestRQModel
from wenet.models.transformer.encoder import ConformerEncoder


def _model(**kwargs):
    torch.manual_seed(0)
    encoder = ConformerEncoder(80,
                               output_size=16,
                               attention_heads=2,
                               linear_units=16,
                               num_blocks=1)
    return BestRQModel(encoder, num_embeddings=256, **kwargs)


def test_targets_do_not_depend_on_padding():
    model = _model().eval()
    # log-mel features are far from zero, padding is zero
    feats = [10 + 3 * torch.randn(n, 80) for n in (62, 80, 160)]
    lens = torch.tensor([x.size(0) for x in feats])

    batch = model._stack_features(pad_sequence(feats, batch_first=True), lens)
    batch_ids = model._nearest_embedding_idx(batch)
    for i, x in enumerate(feats):
        alone = model._stack_features(x.unsqueeze(0), lens[i:i + 1])
        n = alone.size(1)
        torch.testing.assert_close(batch[i, :n],
                                   alone[0],
                                   atol=1e-4,
                                   rtol=1e-4)
        alone_ids = model._nearest_embedding_idx(alone)
        assert torch.equal(batch_ids[i, :n], alone_ids[0])


@pytest.fixture
def seeded_masks():
    state = np.random.get_state()
    # Previously sampled both starts outside the single valid target.
    np.random.seed(3)
    yield
    np.random.set_state(state)


def test_short_rows_do_not_limit_long_rows(seeded_masks):
    model = _model()
    lengths = torch.tensor([7, 160, 2])
    x = torch.randn(3, 160, 80)
    _, masks = model._apply_mask_signal(x, lengths)
    assert masks[0, 0] and not masks[0, 1:].any()
    assert masks[1].sum() >= model.mask_length
    assert not masks[2].any()


@pytest.mark.parametrize('lengths', [[7, 160], [7], [7, 8], [2, 5], [0, 0],
                                     [80, 80]])
def test_short_batch_training(lengths, seeded_masks):
    model = _model()
    x = torch.randn(len(lengths), max(lengths), 80, requires_grad=True)
    out = model(dict(feats=x, feats_lengths=torch.tensor(lengths)), x.device)
    assert all(torch.isfinite(v) for v in out.values())
    out['loss'].backward()
    assert torch.isfinite(x.grad).all()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters()
               if p.grad is not None)
    if max(lengths) >= model.stack_frames:
        assert out['num_codes'] > 0
        assert model.encoder_top_n_out.grad.norm() > 0
    else:
        assert out['num_codes'] == out['uniq_num_codes'] == 0
        assert out['codes_acc'] == 0
        torch.testing.assert_close(
            out['loss'], model.features_regularization_weight * out['features_l2'])


def test_no_sampled_targets(seeded_masks):
    model = _model(min_masks=0, features_regularization_weight=0.)
    x = torch.randn(2, 80, 80)
    out = model(dict(feats=x, feats_lengths=torch.tensor([80, 80])), x.device)
    assert out['loss'] == out['num_codes'] == out['codes_acc'] == 0
    out['loss'].backward()
    assert model.encoder_top_n_out.grad.norm() == 0


@pytest.mark.parametrize('lengths', [[62, 80], [80, 80]])
def test_feature_penalty_ignores_padding(lengths, seeded_masks):
    model = _model()
    feats = [torch.randn(n, 80) for n in lengths]
    valid = torch.cat(feats)
    for width, value in [(80, 0.), (80, -57.), (117, 123.)]:
        x = torch.full((2, width, 80), value)
        for row, feat in zip(x, feats):
            row[:len(feat)] = feat
        x.requires_grad_()
        out = model(dict(feats=x, feats_lengths=torch.tensor(lengths)), x.device)
        torch.testing.assert_close(out['features_l2'], valid.square().mean())
        out['features_l2'].backward()
        for grad, feat in zip(x.grad, feats):
            torch.testing.assert_close(grad[:len(feat)], 2 * feat / valid.numel())
            assert not grad[len(feat):].any()
