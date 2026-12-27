import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from tools.analyze_dataset import analyze, read_tar, read_wav_and_text


def test_directory_entries_preserve_utterances(tmp_path):
    shard = tmp_path / "nested.tar"
    audio = io.BytesIO()
    sf.write(audio, np.zeros(1600), 16000, format="WAV")
    with tarfile.open(shard, "w") as archive:
        for prefix in ["part", "part.v2"]:
            directory = tarfile.TarInfo(prefix)
            directory.type = tarfile.DIRTYPE
            archive.addfile(directory)
            for ext, data in [(".wav", audio.getvalue()), (".txt", b"hello")]:
                entry = tarfile.TarInfo(prefix + "/utt" + ext)
                entry.size = len(data)
                archive.addfile(entry, io.BytesIO(data))
    assert [(row["key"], row["txt"]) for row in read_tar(shard)] == [
        ("part/utt", "hello"),
        ("part.v2/utt", "hello"),
    ]


def test_invalid_last_shard_entry(tmp_path):
    shard = tmp_path / "part.tar"
    audio = io.BytesIO()
    sf.write(audio, np.zeros(1600), 16000, format="WAV")
    with tarfile.open(shard, "w") as archive:
        for key, text in [("first", b"ok"), ("last", b"\xff")]:
            for ext, data in [(".wav", audio.getvalue()), (".txt", text)]:
                entry = tarfile.TarInfo(key + ext)
                entry.size = len(data)
                archive.addfile(entry, io.BytesIO(data))
    assert [row["key"] for row in read_tar(shard)] == ["first"]


def test_analysis_propagates_worker_error(tmp_path):
    data = tmp_path / "data.list"
    data.write_text(json.dumps({"key": "no_audio", "txt": "test"}) + "\n")
    script = Path(__file__).resolve().parents[2] / "tools/analyze_dataset.py"
    result = subprocess.run([
        sys.executable, str(script), "--data_type", "raw", "--data_list",
        str(data), "--num_thread", "1", "--output_dir", str(tmp_path)
    ], capture_output=True, text=True)
    assert result.returncode != 0
    assert "KeyError: 'wav'" in result.stderr
    assert not (tmp_path / "analyze_result").exists()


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
