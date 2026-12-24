import subprocess
from pathlib import Path


def test_subset_keeps_whole_speaker(tmp_path):
    root = Path(__file__).resolve().parents[2]
    src = tmp_path / "src"
    dest = tmp_path / "subset"
    src.mkdir()
    (src / "spk2utt").write_text("a a1 a2\nb b1 b2\n")
    (src / "utt2spk").write_text("a1 a\na2 a\nb1 b\nb2 b\n")
    (src / "wav.scp").write_text("a1 1.wav\na2 2.wav\nb1 3.wav\nb2 4.wav\n")

    subprocess.run(
        ["tools/subset_data_dir.sh", "--speakers", src, "1", dest],
        cwd=root,
        check=True,
    )

    selected = (dest / "spk2utt").read_text()
    assert selected in ("a a1 a2\n", "b b1 b2\n")
    for name in ("utt2spk", "wav.scp"):
        rows = (src / name).read_text().splitlines()
        assert (dest / name).read_text().splitlines() == [
            row for row in rows if row.startswith(selected[0])
        ]
