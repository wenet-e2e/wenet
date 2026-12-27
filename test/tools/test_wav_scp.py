import runpy
import subprocess
import sys
import tarfile
import wave
from pathlib import Path

import pytest

from tools.compute_cmvn_stats import AudioDataset, CollateFunc
from tools.compute_fbank_feats import load_wav_scp, load_wav_segments
from wenet.dataset.kaldi_io import read_mat_ark
from wenet.utils.audio_utils import time_to_sample

TOOLS = Path(__file__).resolve().parents[2] / "tools"


@pytest.fixture
def recording(tmp_path):
    wav = tmp_path / "dev set" / "sample  1.wav"
    wav.parent.mkdir()
    with wave.open(str(wav), "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", ""))
        audio.writeframes(bytes(3200))
    scp = tmp_path / "wav.scp"
    scp.write_text(f"rec\t{wav}\n", encoding="utf-8")
    return scp, str(wav)


def test_fbank_wav_paths(recording, tmp_path):
    scp, wav = recording
    segments = tmp_path / "segments"
    segments.write_text("utt rec 0 0.1\n", encoding="utf-8")
    assert load_wav_scp(scp) == [("rec", wav)]
    assert load_wav_segments(scp, segments) == [("utt", wav, 0, 0.1)]


def test_decimal_segment_boundary():
    assert time_to_sample(0.009, 24000) == 216
    # A genuinely fractional position is still truncated.
    assert time_to_sample(0.009, 44100) == 396


def test_fbank_segment_keeps_complete_frame(recording, tmp_path, monkeypatch):
    scp, _ = recording
    segments = tmp_path / "segments"
    # Samples [16, 416) at 16 kHz are exactly one 25 ms analysis window.
    segments.write_text("utt rec 0.001 0.026\n", encoding="utf-8")
    ark = tmp_path / "feats.ark"
    script = str(TOOLS / "compute_fbank_feats.py")
    monkeypatch.setattr(sys, "argv", [
        script, "--segments", str(segments), str(scp), str(ark),
        str(tmp_path / "feats.scp")
    ])
    runpy.run_path(script, run_name="__main__")
    with ark.open("rb") as stream:
        (key, features), = read_mat_ark(stream)
    assert key == "utt"
    assert features.shape == (1, 80)


def test_cmvn_wav_paths(recording):
    scp, wav = recording
    assert AudioDataset(scp)[0] == ("rec", wav)


@pytest.mark.parametrize("name", ["one,two.wav", "one,two,three.wav"])
def test_cmvn_commas_in_path(recording, name):
    _, wav = recording
    path = Path(wav).rename(Path(wav).with_name(name))
    collate = CollateFunc(feat_dim=80, resample_rate=0)
    frames, _, _ = collate([("full", str(path))])
    assert frames == 8
    frames, _, _ = collate([("segment", f"{path},0.001,0.026")])
    assert frames == 1


def test_cmvn_segment_keeps_complete_frame(tmp_path):
    path = tmp_path / "audio.wav"
    with wave.open(str(path), "wb") as audio:
        audio.setparams((1, 2, 24000, 0, "NONE", ""))
        audio.writeframes(bytes(2400))
    # The end timestamp is sample 864, just enough for a 600-sample frame.
    collate = CollateFunc(feat_dim=80, resample_rate=0)
    frames, _, _ = collate([("utt", f"{path},0.011,0.036")])
    assert frames == 1


def test_wav_duration(recording, tmp_path, monkeypatch):
    scp, _ = recording
    out = tmp_path / "dur"
    script = str(TOOLS / "wav2dur.py")
    monkeypatch.setattr(sys, "argv", [script, str(scp), str(out)])
    runpy.run_path(script)
    assert out.read_text().split() == ["rec", "0.1"]


def test_wav_duration_utf8(recording, tmp_path):
    scp, wav = recording
    path = Path(wav).rename(tmp_path / "录音 01.wav")
    scp.write_text(f"样例\t{path}\n", encoding="utf-8")
    out = tmp_path / "dur"

    subprocess.run([
        sys.executable, "-X", "utf8=0", str(TOOLS / "wav2dur.py"),
        str(scp), str(out)
    ], check=True)

    assert out.read_text(encoding="utf-8").split() == ["样例", "0.1"]


def test_shard_wav_paths(recording, tmp_path):
    scp, _ = recording
    text = tmp_path / "text"
    text.write_text("rec hello\n", encoding="utf-8")
    shards = tmp_path / "shards.list"
    subprocess.run([
        sys.executable, str(TOOLS / "make_shard_list.py"), str(scp),
        str(text), str(tmp_path / "shards"), str(shards)
    ], check=True)
    with tarfile.open(shards.read_text(encoding="utf-8").strip()) as tar:
        assert tar.extractfile("rec.txt").read() == b"hello"
        with wave.open(tar.extractfile("rec.wav")) as audio:
            assert audio.getnframes() == 1600
