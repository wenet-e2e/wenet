import subprocess
from pathlib import Path


def test_librispeech_stage_one_rerun(tmp_path):
    root = Path(__file__).resolve().parents[2]
    recipe = root / "examples/librispeech/s0"
    (tmp_path / "tools").symlink_to(root / "tools", target_is_directory=True)
    (tmp_path / "path.sh").symlink_to(recipe / "path.sh")
    # Stop after the merge, before CMVN needs audio and torchaudio.
    merge, _ = (recipe / "run.sh").read_text().split("tools/compute_cmvn_stats.py", 1)
    groups = {
        "train_960": ["train_clean_100", "train_clean_360", "train_other_500"],
        "dev": ["dev_clean", "dev_other"],
    }
    data = tmp_path / "data"
    for splits in groups.values():
        for split in splits:
            (data / split).mkdir(parents=True)
            (data / split / "wav.scp").write_text(f"{split} {split}.flac\n")
            (data / split / "text").write_text(f"{split} HELLO\n")

    for _ in range(2):
        subprocess.run(
            ["bash", "-s", "--", "--stage", "1", "--stop_stage", "1"],
            input=merge + "fi\n", text=True, cwd=tmp_path, check=True,
        )
        for group, splits in groups.items():
            for name in ("wav.scp", "text"):
                expected = "".join((data / s / name).read_text() for s in splits)
                assert (data / group / name).read_text() == expected
