import subprocess
import sys
import wave

import numpy as np
import torch
import torchaudio.compliance.kaldi as kaldi

from wenet.dataset.kaldi_io import read_mat


def test_fbank_uses_16bit_sample_range(tmp_path):
    samples = (1000 * np.sin(np.arange(1600) * 0.3)).astype(np.int16)
    path = tmp_path / "utt.wav"
    with wave.open(str(path), "wb") as fout:
        fout.setnchannels(1)
        fout.setsampwidth(2)
        fout.setframerate(16000)
        fout.writeframes(samples.tobytes())
    wav_scp = tmp_path / "wav.scp"
    wav_scp.write_text(f"utt {path}\n")
    scp = tmp_path / "feats.scp"

    cmd = [sys.executable, "-m", "tools.compute_fbank_feats"]
    cmd += [str(wav_scp), str(tmp_path / "feats.ark"), str(scp)]
    subprocess.run(cmd, check=True)

    key, rxfile = scp.read_text().split()
    assert key == "utt"
    feats = read_mat(rxfile)
    expected = kaldi.fbank(torch.from_numpy(samples.astype(np.float32))[None],
                           num_mel_bins=80,
                           energy_floor=0.0,
                           sample_frequency=16000)
    np.testing.assert_allclose(feats, expected.numpy(), rtol=1e-5)
