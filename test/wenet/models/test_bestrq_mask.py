import torch

from wenet.models.ssl.bestrq.mask import compute_mask_indices_v2


def test_compute_mask_indices_v2_no_overlap():
    padding_mask = torch.zeros(2, 100, dtype=torch.bool)

    mask = compute_mask_indices_v2(
        padding_mask.size(),
        padding_mask,
        mask_prob=0.3,
        mask_length=5,
        min_masks=4,
        no_overlap=True,
    )

    # spans that don't overlap mask at least min_masks * mask_length frames
    assert mask.shape == (2, 100)
    assert (mask.sum(dim=1) >= 20).all()
