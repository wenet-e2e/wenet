import runpy
import subprocess
import sys
import tarfile
import wave
from pathlib import Path

import pytest

from tools.compute_cmvn_stats import AudioDataset
from tools.compute_fbank_feats import load_wav_scp, load_wav_segments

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


def test_cmvn_wav_paths(recording):
    scp, wav = recording
    assert AudioDataset(scp)[0] == ("rec", wav)


def test_wav_duration(recording, tmp_path, monkeypatch):
    scp, _ = recording
    out = tmp_path / "dur"
    script = str(TOOLS / "wav2dur.py")
    monkeypatch.setattr(sys, "argv", [script, str(scp), str(out)])
    runpy.run_path(script)
    assert out.read_text().split() == ["rec", "0.1"]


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
