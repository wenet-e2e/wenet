import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def tokenize(tmp_path, line, symbols, *options):
    path = tmp_path / "symbols"
    path.write_text(symbols, encoding="utf-8")
    cmd = [sys.executable, str(ROOT / "tools/text2token.py"),
           "-s", "1", "-l", str(path), *options]
    return subprocess.check_output(cmd, input=(line + "\n").encode("utf-8"),
                                   timeout=5).decode("utf-8").strip()


def test_blank_symbol_lines_do_not_stall(tmp_path):
    assert tokenize(tmp_path, "utt A[+]B", "\n[+]\n  \n") == "utt A [+] B"


@pytest.mark.parametrize("line, symbols", [
    ("\ufeffutt A[NOISE]B", "[NOISE]\n"),
    ("utt A[NOISE]B", "\ufeff[NOISE]\n"),
])
def test_utf8_bom_in_stdin_or_symbols(tmp_path, line, symbols):
    assert tokenize(tmp_path, line, symbols) == "utt A [NOISE] B"


def test_utf8_bom_in_text_file(tmp_path):
    path = tmp_path / "text"
    path.write_text("utt1 AB\nutt2 CD\n", encoding="utf-8-sig")
    output = subprocess.check_output([
        sys.executable, str(ROOT / "tools/text2token.py"), "-s", "1", str(path)
    ], timeout=5)
    assert output.decode("utf-8").splitlines() == ["utt1 A B", "utt2 C D"]


@pytest.mark.parametrize("size, expected",
                         [(1, "utt A [x] B"), (2, "utt A[x] B")])
def test_symbol_consumes_one_character_slot(tmp_path, size, expected):
    assert tokenize(tmp_path, "utt A[x]B", "[x]\n", "-n", str(size)) == expected


def test_non_language_symbols_in_phone_mode(tmp_path):
    assert tokenize(tmp_path, "utt sil <NOISE> aa", "<NOISE>\n", "-t",
                    "phn") == "utt <space> <NOISE> aa"


def test_non_language_symbols_in_bpe_mode(tmp_path):
    model = ROOT / "test/resources/librispeech.train_960_unigram5000.bpemodel"
    options = ("-t", "cn_char_en_bpe", "-m", str(model))
    words = tokenize(tmp_path, "utt HELLO", "<NOISE>\n", *options)
    actual = tokenize(tmp_path, "utt HELLO<NOISE>中", "<NOISE>\n", *options)
    assert actual == words + " <NOISE> 中"
