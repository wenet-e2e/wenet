import glob
import io
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest
import torch
import torchaudio

from wenet.utils.audio_utils import load_audio, save_audio


def test_save_load_consistently():
    wav_paths = glob.glob("test/resources/*.wav")
    for wav_path in wav_paths:
        wav, sr = load_audio(wav_path)
        with io.BytesIO() as f:
            wav = torchaudio.transforms.Resample(sr, sr)(wav)
            wav_short = (wav * (1 << 15))
            wav_short = wav_short.to(torch.int16)
            save_audio(f, wav_short, sr, format="wav")
            f.seek(0)
            b = f.read()

        with io.BytesIO(b) as f:
            new_wav, new_sr = load_audio(f)
            assert new_sr == sr
            assert torch.allclose(new_wav, wav)


@pytest.mark.skipif(not hasattr(torchaudio.utils, "sox_utils"),
                    reason="torchaudio >= 2.9 has no sox_utils")
def test_sox_set_buffer():
    torchaudio.utils.sox_utils.set_buffer_size(16500)


def test_make_shards_propagates_worker_error(tmp_path):
    script = Path(__file__).resolve().parents[2] / "tools/make_shard_list.py"
    wav_scp = tmp_path / "wav.scp"
    text = tmp_path / "text"
    shard_list = tmp_path / "shards.list"
    wav_scp.write_text(f"utt {tmp_path / 'missing.wav'}\n")
    text.write_text("utt hello\n")

    result = subprocess.run(
        [sys.executable, str(script), str(wav_scp), str(text),
         str(tmp_path / "shards"), str(shard_list)],
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0
    assert "missing.wav" in result.stderr
    assert not shard_list.exists()


def test_make_shards_clips_resampling_overshoot(tmp_path):
    script = Path(__file__).resolve().parents[2] / "tools/make_shard_list.py"
    wav = tmp_path / "utt.wav"
    # full scale square wave, resampling 8 kHz to 16 kHz overshoots
    square = torch.where(torch.arange(800) % 80 < 40, 32767, -32768)
    save_audio(str(wav), square.to(torch.int16)[None], 8000)
    wav_scp = tmp_path / "wav.scp"
    text = tmp_path / "text"
    wav_scp.write_text(f"utt {wav}\n")
    text.write_text("utt hello\n")

    subprocess.run(
        [sys.executable, str(script), str(wav_scp), str(text),
         str(tmp_path / "shards"), str(tmp_path / "shards.list")],
        check=True,
    )

    with tarfile.open((tmp_path / "shards.list").read_text().strip()) as tar:
        data = tar.extractfile("utt.wav").read()
    output, _ = load_audio(io.BytesIO(data))
    expected = torchaudio.transforms.Resample(8000, 16000)(
        load_audio(str(wav))[0]).clamp(-1, 32767 / 32768)
    assert torch.allclose(output, expected, atol=2 / 32768)
