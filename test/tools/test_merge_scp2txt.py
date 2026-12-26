import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "tools" / "merge_scp2txt.py"


def merge(tmp_path, text):
    for name, value in {
            "feat": "a a.ark:4\nb b.ark:8\n",
            "frames": "a 3,80\nb 2,80\n",
            "text": text,
            "token": "a A\nb B\n",
            "tokenid": "a 1\nb 2\n",
            "tokens": "a 1,10\nb 1,10\n",
    }.items():
        (tmp_path / name).write_text(value, encoding="utf-8")
    return subprocess.run([
        sys.executable, str(SCRIPT), "--input-scps", "feat:feat",
        "shape:frames:shape", "--output-scps", "text:text", "token:token",
        "tokenid:tokenid", "shape:tokens:shape"
    ], cwd=tmp_path, capture_output=True, encoding="utf-8")


def test_merge_aligned_rows(tmp_path):
    result = merge(tmp_path, "a hello world\nb 你好")
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        "utt:a\tfeat:a.ark:4\tfeat_shape:3,80\ttext:hello world\t"
        "token:A\ttokenid:1\ttoken_shape:1,10",
        "utt:b\tfeat:b.ark:8\tfeat_shape:2,80\ttext:你好\t"
        "token:B\ttokenid:2\ttoken_shape:1,10",
    ]


@pytest.mark.parametrize("text", ["a first\nc wrong", "a first\n", "a first\n\n"])
def test_merge_rejects_bad_row_before_writing_it(tmp_path, text):
    result = merge(tmp_path, text)
    assert result.returncode != 0
    assert "line 2" in result.stderr
    assert "text" in result.stderr
    assert len(result.stdout.splitlines()) == 1
    assert result.stdout.startswith("utt:a\t")


def test_merge_preserves_drive_colons_before_optional_types(tmp_path):
    # On POSIX, a relative directory named D: exercises the same CLI syntax.
    root = tmp_path if sys.platform == 'win32' else tmp_path / 'D:'
    data = root / 'scp files'
    data.mkdir(parents=True)
    path = data if sys.platform == 'win32' else data.relative_to(tmp_path)
    for name in ('feat', 'text', 'token', 'tokenid', 'shape'):
        value = 'sample.ark:42' if name == 'feat' else name
        (data / name).write_text(f'utt {value}\n', encoding='utf-8')

    result = subprocess.run([
        sys.executable, str(SCRIPT), '--input-scps',
        f'feat:{path}/feat', f'shape:{path}/shape:shape', '--output-scps',
        f'text:{path}/text:str', f'token:{path}/token',
        f'tokenid:{path}/tokenid', f'shape:{path}/shape:shape'
    ], cwd=tmp_path, capture_output=True, encoding='utf-8')
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == (
        'utt:utt\tfeat:sample.ark:42\tfeat_shape:shape\ttext:text\t'
        'token:token\ttokenid:tokenid\ttoken_shape:shape')
