import logging
from types import SimpleNamespace
from unittest.mock import Mock

import torch


def test_all_blank_utterance(tmp_path, monkeypatch, caplog):
    from tools import latency_metrics as latency

    (tmp_path / "wav.scp").write_text("quiet example.wav\n")
    (tmp_path / "align").write_text("quiet <blank> <blank>\n")
    (tmp_path / "config").write_text("""
dataset_conf:
  resample_conf: {resample_rate: 16000}
  fbank_conf: {num_mel_bins: 23, frame_length: 25, frame_shift: 10}
""")
    args = SimpleNamespace(gpu=-1, config=tmp_path / "config",
                           wavscp=tmp_path / "wav.scp",
                           alignment=tmp_path / "align", dict="", ckpt="",
                           chunk_size=-1, left_chunks=-1, model_type="ctc")
    model = Mock()
    model.eval.return_value.to.return_value = model
    model.encoder.embed.subsampling_rate = 1
    model.eos_symbol.return_value = 1
    model.encoder.return_value = (torch.zeros(1, 2, 4),
                                  torch.ones(1, 1, 2, dtype=torch.bool))
    model.ctc.log_softmax.return_value = torch.tensor([[[0., -1.], [0., -1.]]])
    monkeypatch.setattr(latency, "get_args", lambda: args)
    monkeypatch.setattr(latency, "read_symbol_table", lambda _: {"<blank>": 0})
    monkeypatch.setattr(latency, "init_model", lambda _, cfg: (model, cfg))
    monkeypatch.setattr(latency, "load_checkpoint", lambda *_: None)
    monkeypatch.setattr(latency, "load_audio",
                        lambda _: (torch.empty(1, 0), 16000))
    monkeypatch.setattr(latency.kaldi, "fbank",
                        lambda *a, **kw: torch.zeros(2, 23))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    with caplog.at_level(logging.WARNING), torch.random.fork_rng(devices=[]):
        latency.main()
    assert "No valid utterances" in caplog.text
