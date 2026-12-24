import io
import json
import runpy
import sys
import tarfile
from pathlib import Path

import pytest
import torch
import yaml

from wenet.dataset.processor import compute_fbank
from wenet.utils.audio_utils import load_audio


@pytest.mark.parametrize("uri", [False, True])
def test_local_shard_path(tmp_path, monkeypatch, uri):
    from tools import compute_shard_cmvn_stats as cmvn

    def unexpected_download(*args, **kwargs):
        pytest.fail("downloader called for a local file")

    monkeypatch.setattr(cmvn, "Popen", unexpected_download)
    path = tmp_path / "local shard.tar"
    path.write_bytes(b"local")
    src = path.as_uri() if uri else str(path)
    dataset = cmvn.AudioIterableDataset("")
    sample, = dataset.url_opener([{"src": src}])
    with sample["stream"] as stream:
        assert stream.read() == b"local"


@pytest.mark.parametrize("sharded", [False, True])
def test_cmvn_matches_training_frames(tmp_path, monkeypatch, sharded):
    root = Path(__file__).resolve().parents[2]
    source = root / "test/resources/dataset/shards/shards_000000000.tar"
    with tarfile.open(source) as archive:
        member = next(m for m in archive if m.name.endswith(".wav"))
        data = archive.extractfile(member).read()

    monkeypatch.chdir(tmp_path)
    if sharded:
        with tarfile.open("part.tar", "w") as archive:
            archive.addfile(member, io.BytesIO(data))
        Path("input").write_text("part.tar\n")
        tool, flag = "compute_shard_cmvn_stats.py", "--in_shard"
    else:
        Path("sample.wav").write_bytes(data)
        Path("input").write_text("utt sample.wav\n")
        tool, flag = "compute_cmvn_stats.py", "--in_scp"

    options = {"num_mel_bins": 24, "frame_length": 20,
               "frame_shift": 15, "window_type": "hamming"}
    conf = {"dataset_conf": {"fbank_conf": {**options, "dither": 0.1}}}
    Path("train.yaml").write_text(yaml.safe_dump(conf))
    script = str(root / "tools" / tool)
    monkeypatch.setattr(sys, "argv", [
        script, "--train_config", "train.yaml", flag, "input",
        "--num_workers", "0", "--out_cmvn", "cmvn.json"
    ])
    runpy.run_path(script, run_name="__main__")
    stats = json.loads(Path("cmvn.json").read_text())

    waveform, rate = load_audio(io.BytesIO(data))
    sample = {"key": "utt", "wav": waveform, "sample_rate": rate}
    feat = compute_fbank(sample, **options, dither=0.0)["feat"]
    assert stats["frame_num"] == len(feat)
    torch.testing.assert_close(torch.tensor(stats["mean_stat"]), feat.sum(0))
    torch.testing.assert_close(torch.tensor(stats["var_stat"]),
                               feat.square().sum(0))
