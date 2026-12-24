import json

import numpy as np
import pytest
import soundfile as sf

from tools.analyze_dataset import analyze, read_wav_and_text


def test_shard_silence_uses_native_sample_rate(tmp_path):
    # The shard reader keeps native samples. The same trim indices span
    # twice as many milliseconds at 8 kHz as at 16 kHz.
    samples = np.pad(np.ones(8000, dtype=np.float32), (4096, 8192))
    rows = [{
        "key": str(rate),
        "wav": samples,
        "sample_rate": rate,
        "txt": "abc"
    } for rate in (8000, 16000, 32000)]
    output = tmp_path / "stats"
    analyze(rows, output, 0)

    low, ref, high = map(json.loads,
                         output.read_text(encoding="utf-8").splitlines())
    for key in ("leading_sil", "trailing_sil"):
        assert ref[key] > 0
        assert low[key] == 2 * ref[key]
        assert high[key] == ref[key] / 2


def test_analyze_raw_segment(tmp_path):
    wav = tmp_path / "recording.wav"
    audio = np.zeros(48000)
    audio[12000:30000] = 0.5
    sf.write(wav, audio, 24000)
    recording = {"key": "rec", "wav": str(wav), "txt": "abc"}
    segment = dict(recording, key="utt", start=0.5, end=1.25)
    output = tmp_path / "stats"

    analyze([segment, recording], output, 0)

    utt, rec = map(json.loads, output.read_text(encoding="utf-8").splitlines())
    assert utt["dur"] == 0.75
    assert utt["speed"] == 4
    assert utt["leading_sil"] == utt["trailing_sil"] == 0
    assert utt["wav"] == str(wav)
    assert rec["dur"] == 2
    assert rec["leading_sil"] > 0
    assert rec["trailing_sil"] > 0


def test_analyze_joins_wav_and_text_by_key(tmp_path):
    scp = tmp_path / "wav.scp"
    text = tmp_path / "text"
    scp.write_text("b\tdev set/b  1.wav\na a.wav\n", encoding="utf-8")
    text.write_text("a first line\nb second line\n", encoding="utf-8")
    assert list(read_wav_and_text(scp, text)) == [
        dict(key="b", wav="dev set/b  1.wav", txt="second line"),
        dict(key="a", wav="a.wav", txt="first line")
    ]


def test_analyze_rejects_unpaired_ids(tmp_path):
    scp = tmp_path / "wav.scp"
    text = tmp_path / "text"
    for wav_extra, text_extra in (("b b.wav\n", ""), ("", "b missing\n")):
        scp.write_text("a a.wav\n" + wav_extra, encoding="utf-8")
        text.write_text("a first\n" + text_extra, encoding="utf-8")
        with pytest.raises(ValueError, match="b"):
            list(read_wav_and_text(scp, text))
    scp.write_text("b x.wav\nb y.wav\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate utterance b"):
        list(read_wav_and_text(scp, text))
