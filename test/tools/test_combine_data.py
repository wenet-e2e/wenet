import subprocess
from pathlib import Path


def test_combine_extra_files(tmp_path):
    root = Path(__file__).resolve().parents[2]
    (tmp_path / "tools").symlink_to(root / "tools", target_is_directory=True)
    for utt, gender in [("b", "F"), ("a", "M")]:
        src = tmp_path / utt
        src.mkdir()
        (src / "utt2spk").write_text(f"{utt} {utt}\n")
        (src / "utt2gender").write_text(f"{utt} {gender}\n")

    subprocess.run(
        ["tools/combine_data.sh", "--extra-files", "utt2gender",
         "--skip-fix", "true", "combined", "b", "a"],
        cwd=tmp_path,
        check=True,
    )

    assert (tmp_path / "combined/utt2gender").read_text() == "a M\nb F\n"
