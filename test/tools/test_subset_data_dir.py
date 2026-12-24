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


def test_subset_keeps_audio_for_selected_segments(tmp_path):
    root = Path(__file__).resolve().parents[2]
    src = tmp_path / "src"
    dest = tmp_path / "subset"
    src.mkdir()
    (src / "utt2spk").write_text("a1 a\nb1 b\nb2 b\n")
    (src / "segments").write_text("a1 r1 0 1\nb1 r2 0 1\nb2 r2 1 2\n")
    (src / "wav.scp").write_text("r1 one.wav\nr2 two.wav\n")

    cmd = ["tools/subset_data_dir.sh", "--last", src, "2", dest]
    subprocess.run(cmd, cwd=root, check=True)

    assert (dest / "segments").read_text() == "b1 r2 0 1\nb2 r2 1 2\n"
    assert (dest / "wav.scp").read_text() == "r2 two.wav\n"

    # HKUST keeps segments after splitting the audio into utterances.
    (src / "wav.scp").write_text("a1 1.wav\nb1 2.wav\nb2 3.wav\n")
    subprocess.run(cmd, cwd=root, check=True)
    assert (dest / "wav.scp").read_text() == "b1 2.wav\nb2 3.wav\n"
