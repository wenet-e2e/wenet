import json
import runpy
import sys
from argparse import Namespace
from itertools import groupby

import pytest
import torch
import yaml

from wenet.dataset import processor
from wenet.utils.ctc_utils import insert_blank
from wenet.utils.init_model import init_model

KEYS = [f"utt{i}" for i in range(8)]
TEXT = "abcdefgh"
WAV = "test/resources/aishell-BAC009S0724W0121.wav"


def test_insert_blank_empty_target():
    path = insert_blank([], blank_id=3)
    assert path.tolist() == [3]
    assert path.dtype.kind == "i"


def run_alignment(workdir, feats_type, blank_id):
    """Run wenet/bin/alignment.py with a tiny random model."""
    units = ["<unk>", *TEXT, "<sos/eos>"]
    units.insert(blank_id, "<blank>")
    (workdir / "units.txt").write_text(
        "".join(f"{unit} {i}\n" for i, unit in enumerate(units)))
    (workdir / "data.list").write_text("".join(
        json.dumps({
            "key": key,
            "wav": WAV,
            "txt": "" if key == KEYS[1] else TEXT
        }) + "\n" for key in KEYS))
    feats_conf = {"num_mel_bins": 80}
    if feats_type == "fbank":
        feats_conf["dither"] = 1.0
    configs = {
        "input_dim": 80,
        "output_dim": len(units),
        "encoder": "conformer",
        "encoder_conf": {
            "input_layer": "conv2d",
            "output_size": 16,
            "linear_units": 16,
            "num_blocks": 1
        },
        "decoder": "transformer",
        "decoder_conf": {
            "linear_units": 16,
            "num_blocks": 1
        },
        "model_conf": {
            "ctc_weight": 0.3
        },
        "tokenizer": "char",
        "tokenizer_conf": {
            "symbol_table_path": str(workdir / "units.txt"),
            "non_lang_syms_path": None
        },
        "dataset_conf": {
            "feats_type": feats_type,
            f"{feats_type}_conf": feats_conf,
            "filter_conf": {},
            "batch_conf": {},
            # Training options that alignment.py has to turn off.
            "spec_sub": True,
            "cycle": 2,
            "list_shuffle": True
        }
    }
    (workdir / "train.yaml").write_text(yaml.safe_dump(configs))
    torch.manual_seed(0)
    model, _ = init_model(Namespace(), configs)
    # A trained CTC emits its blank in most frames.
    with torch.no_grad():
        model.ctc.ctc_lo.bias[blank_id] += 8
    torch.save(model.state_dict(), workdir / "final.pt")
    argv = [
        "alignment.py", "--config", str(workdir / "train.yaml"),
        "--input_file", str(workdir / "data.list"), "--checkpoint",
        str(workdir / "final.pt"), "--dict", str(workdir / "units.txt"),
        "--result_file", str(workdir / "ali.res"), "--gen_praat",
        # Keep blank frames out of the .lab intervals.
        "--blank_thres", "0.5", "--thres", "0.5"
    ]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sys, "argv", argv)
        runpy.run_module("wenet.bin.alignment", run_name="__main__")
    return units


@pytest.mark.parametrize("feats_type,blank_id", [("fbank", 0),
                                                 ("log_mel_spectrogram", 0),
                                                 ("log_mel_spectrogram", 10)])
def test_alignment(tmp_path, monkeypatch, feats_type, blank_id):
    augmentation = []
    compute_fbank = processor.compute_fbank

    def record_dither(sample, **kwargs):
        augmentation.append(kwargs["dither"])
        return compute_fbank(sample, **kwargs)

    def record_spec_sub(sample):
        augmentation.append("spec_sub")
        return sample

    monkeypatch.setattr(processor, "compute_fbank", record_dither)
    monkeypatch.setattr(processor, "spec_sub", record_spec_sub)
    units = run_alignment(tmp_path, feats_type, blank_id)
    assert augmentation == ([0.0] * len(KEYS) if feats_type == "fbank" else [])
    lines = (tmp_path / "ali.res").read_text().splitlines()
    assert [line.split()[0] for line in lines] == KEYS
    for line in lines:
        key, frames = line.split(" ", 1)
        frames = json.loads(frames)
        assert frames.count(blank_id) > len(frames) / 2
        tokens, labels, position = [], [], 0
        for token, group in groupby(frames):
            length = len(list(group))
            if token != blank_id:
                tokens.append(token)
                # conv2d subsamples 10 ms frames by 4.
                labels.append(f"{position * 0.04:.2f} "
                              f"{(position + length) * 0.04:.2f} {units[token]}")
            position += length
        # Merging repeats and dropping blanks gives the target ids again.
        if key == KEYS[1]:
            assert frames and all(t == blank_id for t in frames)
            assert not tokens
        else:
            assert tokens == [units.index(char) for char in TEXT]
        assert (tmp_path / f"{key}.lab").read_text().splitlines() == labels
        assert (tmp_path / f"{key}.TextGrid").exists()
