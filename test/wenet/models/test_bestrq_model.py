import torch
from torch.nn.utils.rnn import pad_sequence

from wenet.models.ssl.bestrq.bestrq_model import BestRQModel
from wenet.models.transformer.encoder import ConformerEncoder


def test_targets_do_not_depend_on_padding():
    torch.manual_seed(0)
    encoder = ConformerEncoder(80,
                               output_size=16,
                               attention_heads=2,
                               linear_units=16,
                               num_blocks=1)
    model = BestRQModel(encoder, num_embeddings=256).eval()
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
