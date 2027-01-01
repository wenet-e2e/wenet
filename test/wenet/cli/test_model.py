import numpy as np
import pytest
import soundfile as sf
import torch
import yaml

import wenet.dataset.processor as processor
from wenet.cli.model import load_feature

WAV = "test/resources/aishell-BAC009S0724W0121.wav"
LOG_MEL = {
    "feats_type": "log_mel_spectrogram",
    "log_mel_spectrogram_conf": {
        "num_mel_bins": 80
    }
}


def feature_function(model_dir, dataset_conf):
    (model_dir / "train.yaml").write_text(
        yaml.safe_dump({"dataset_conf": dataset_conf}))
    return load_feature(str(model_dir))[0]


def write_stereo(path, first, second, sample_rate):
    sf.write(path, np.stack([first, second], axis=1), sample_rate)
    return str(path)


def test_stereo_uses_the_first_channel(tmp_path):
    mono, sample_rate = sf.read(WAV)
    stereo = write_stereo(tmp_path / "stereo.wav", mono, mono[::-1],
                          sample_rate)
    compute_feature = feature_function(tmp_path, LOG_MEL)
    torch.testing.assert_close(compute_feature(stereo), compute_feature(WAV))


def test_singal_channel_conf(tmp_path):
    mono, sample_rate = sf.read(WAV)
    stereo = write_stereo(tmp_path / "stereo.wav", mono[::-1], mono,
                          sample_rate)
    compute_feature = feature_function(tmp_path, {
        **LOG_MEL, "singal_channel_conf": {
            "channel": 1
        }
    })
    # A mono file has no channel 1 and is used as it is.
    torch.testing.assert_close(compute_feature(stereo), compute_feature(WAV))


def test_dither_is_off(tmp_path):
    compute_feature = feature_function(
        tmp_path, {"fbank_conf": {
            "num_mel_bins": 80,
            "dither": 1.0
        }})
    torch.testing.assert_close(compute_feature(WAV),
                               compute_feature(WAV),
                               rtol=0,
                               atol=0)


@pytest.mark.parametrize("resample_conf, sample_rate", [
    ({"resample_conf": {"resample_rate": 8000}}, 8000),
    ({"resample_conf": {"resample_rate": 16000}}, 16000),
    ({}, 16000),
])
def test_resample_conf(tmp_path, resample_conf, sample_rate):
    compute_feature = feature_function(tmp_path, {
        "fbank_conf": {
            "num_mel_bins": 40
        },
        **resample_conf
    })
    sample = processor.decode_wav({"key": "", "wav": WAV})
    sample = processor.resample(sample, sample_rate)
    sample = processor.compute_fbank(sample, num_mel_bins=40)
    torch.testing.assert_close(compute_feature(WAV), sample["feat"])
