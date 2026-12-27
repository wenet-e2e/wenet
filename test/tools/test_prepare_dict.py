import subprocess
import sys
from pathlib import Path

import sentencepiece as spm


def test_prepare_dict_hangul(tmp_path):
    script = Path(__file__).resolve().parents[2] / "tools/fst/prepare_dict.py"
    prefix = tmp_path / "ko"
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(["그 없이"]),
        model_prefix=str(prefix),
        model_type="bpe",
        vocab_size=11,
    )
    model = prefix.with_suffix(".model")
    units = tmp_path / "units.txt"
    words = tmp_path / "words.txt"
    lexicon = tmp_path / "lexicon.txt"
    units.write_text("▁없이 0\n▁그 1\n그 2\n我 3\n们 4\n", encoding="utf-8")
    words.write_text("없이\n그\n我们\n밖\n", encoding="utf-8")

    output = subprocess.check_output(
        [sys.executable, script, units, words, lexicon, model],
        text=True,
    )
    assert lexicon.read_text(encoding="utf-8") == "없이 ▁없이\n그 ▁그\n我们 我 们\n"
    assert output == "Ignoring words 밖, which contains oov unit\n"
