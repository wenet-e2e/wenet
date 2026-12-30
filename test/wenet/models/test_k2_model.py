import sys
from types import SimpleNamespace

import pytest
import torch

from wenet.models.k2.model import K2Model
from wenet.utils.init_model import init_model

DROPOUTS = dict(dropout_rate=0.0, positional_dropout_rate=0.0)


def build_model(**model_conf):
    configs = dict(
        input_dim=80,
        output_dim=20,
        encoder='transformer',
        encoder_conf=dict(output_size=32,
                          attention_heads=4,
                          linear_units=64,
                          num_blocks=1,
                          **DROPOUTS),
        decoder='transformer',
        decoder_conf=dict(attention_heads=4,
                          linear_units=64,
                          num_blocks=1,
                          **DROPOUTS),
        model='k2_model',
        model_conf=dict(ctc_weight=0.3, **model_conf),
    )
    torch.manual_seed(777)
    model, _ = init_model(SimpleNamespace(), configs)
    return model.eval()


@pytest.fixture
def batch():
    torch.manual_seed(777)
    text = torch.randint(1, 19, (2, 5))
    text[1, 3:] = -1
    return dict(feats=torch.randn(2, 131, 80),
                feats_lengths=torch.tensor([131, 90]),
                target=text,
                target_lengths=torch.tensor([5, 3]),
                langs=['en', 'en'],
                tasks=['transcribe', 'transcribe'])


@pytest.fixture
def lfmmi_dir(monkeypatch, tmp_path):
    """ The resources of LF-MMI and a stub of icefall """
    package = tmp_path / 'icefall'
    package.mkdir()
    (package / '__init__.py').touch()
    stub = 'class {}:\n    def __init__(self, *args, **kwargs):\n        pass\n'
    (package / 'mmi.py').write_text(stub.format('LFMMILoss'))
    (package / 'mmi_graph_compiler.py').write_text(
        stub.format('MmiTrainingGraphCompiler'))
    for name in ['', '.mmi', '.mmi_graph_compiler']:
        monkeypatch.delitem(sys.modules, 'icefall' + name, raising=False)
    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / 'tokens.txt').write_text('<blank> 0\n<sos/eos> 19\n')
    (tmp_path / 'words.txt').write_text('<eps> 0\na 1\n')
    return str(tmp_path)


def test_lfmmi_loss_is_used(monkeypatch, batch, lfmmi_dir):
    # The real loss needs k2, only check that it is used
    def lfmmi_loss(self, encoder_out, encoder_mask, text):
        assert encoder_mask.squeeze(1).sum(1).tolist() == [32, 21]
        assert text.equal(batch['target'])
        return encoder_out.sum(), self.ctc.log_softmax(encoder_out)

    monkeypatch.setattr(K2Model, '_calc_lfmmi_loss', lfmmi_loss)
    model = build_model(lfmmi_dir=lfmmi_dir, device='cpu')

    outputs = model(batch, torch.device('cpu'))

    encoder_out, _ = model.encoder(batch['feats'], batch['feats_lengths'])
    torch.testing.assert_close(outputs['loss_ctc'], encoder_out.sum())
    torch.testing.assert_close(
        outputs['loss'],
        0.3 * outputs['loss_ctc'] + 0.7 * outputs['loss_att'])


def test_ctc_loss_without_lfmmi_dir(batch):
    model = build_model()

    outputs = model(batch, torch.device('cpu'))

    encoder_out, encoder_mask = model.encoder(batch['feats'],
                                              batch['feats_lengths'])
    expected, _ = model.ctc(encoder_out,
                            encoder_mask.squeeze(1).sum(1), batch['target'],
                            batch['target_lengths'])
    torch.testing.assert_close(outputs['loss_ctc'], expected)
