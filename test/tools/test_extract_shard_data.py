import io
import subprocess
import sys
import tarfile


def test_extract_text_with_spawn(tmp_path):
    shard = tmp_path / "data.tar"
    with tarfile.open(shard, "w") as archive:
        text = b"hello"
        member = tarfile.TarInfo("utt.txt")
        member.size = len(text)
        archive.addfile(member, io.BytesIO(text))

    shard_list = tmp_path / "data.list"
    shard_list.write_text(f"{shard}\n")
    output = tmp_path / "text"
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import multiprocessing as mp; mp.set_start_method('spawn'); "
            "from tools.extract_shard_data import main; main()",
            str(shard_list),
            str(output),
            "text",
            "--num_workers",
            "1",
        ],
        check=True,
    )
    assert output.read_text() == "utt hello\n"
