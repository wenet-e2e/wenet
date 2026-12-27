import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_reduce_keeps_listed_utterances(tmp_path):
    src = tmp_path / "src"
    dest = tmp_path / "out"
    turnlist = tmp_path / "turnlist"
    src.mkdir()
    (src / "utt2spk").write_text("a1 a\na2 a\nb1 b\n")
    (src / "text").write_text("a1 one\na2 two\nb1 three\n")
    turnlist.write_text("a2\nb1\n")

    subprocess.run(["tools/reduce_data_dir.sh", src, turnlist, dest],
                   cwd=ROOT,
                   check=True)

    assert (dest / "text").read_text() == "a2 two\nb1 three\n"
    assert (dest / "utt2spk").read_text() == "a2 a\nb1 b\n"
    assert (dest / "spk2utt").read_text() == "a a2\nb b1\n"


def test_reduce_fails_on_missing_turnlist(tmp_path):
    (tmp_path / "utt2spk").write_text("a1 a\n")
    result = subprocess.run(
        [ROOT / "tools/reduce_data_dir.sh", ".", "missing", "out"],
        cwd=tmp_path,
    )
    assert result.returncode != 0
