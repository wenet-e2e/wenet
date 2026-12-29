import io
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest


@pytest.mark.parametrize("mode", ["audio", "cmvn"])
def test_yield_before_decoding_next_utterance(mode, monkeypatch):
    from tools import compute_shard_cmvn_stats, extract_shard_data

    module = compute_shard_cmvn_stats if mode == "cmvn" else extract_shard_data
    if mode == "cmvn":
        dataset = module.AudioIterableDataset("")
    else:
        dataset = module.AudioIterableDataset("", mode)

    decoded = []

    def decode(stream):
        payload = stream.read()
        decoded.append(payload)
        if payload == b"broken":
            raise ValueError("bad audio")
        return payload, 16000

    monkeypatch.setattr(module, "load_audio", decode)
    source = io.BytesIO()
    with tarfile.open(fileobj=source, mode="w") as archive:
        for data in (b"first", b"second", b"broken"):
            directory = tarfile.TarInfo(data.decode())
            directory.type = tarfile.DIRTYPE
            archive.addfile(directory)
            member = tarfile.TarInfo(data.decode() + "/utt.wav")
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
    source.seek(0)
    rows = iter(dataset.tar_file_and_group({"src": "test", "stream": source}))
    assert next(rows)["key"] == "first/utt"
    assert decoded == [b"first"]
    assert [row["key"] for row in rows] == ["second/utt"]
    assert source.closed


def test_directory_members_are_not_dataset_examples():
    from wenet.dataset.datapipes import TarsDataPipe

    source = io.BytesIO()
    with tarfile.open(fileobj=source, mode="w") as archive:
        directory = tarfile.TarInfo("part.v2")
        directory.type = tarfile.DIRTYPE
        archive.addfile(directory)
        text = tarfile.TarInfo("part.v2/utt.txt")
        text.size = 2
        archive.addfile(text, io.BytesIO(b"ok"))
    source.seek(0)
    sample = {"file_name": "data.list", "line": "part.tar", "stream": source}
    rows = list(TarsDataPipe([sample]))
    assert [(row["key"], row["txt"]) for row in rows] == [("part.v2/utt", "ok")]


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


@pytest.mark.parametrize("mode", ["audio", "cmvn"])
@pytest.mark.parametrize(
    "url",
    [
        "https://bucket.example/shard-0.tar?X-Amz-Date=20261215&X-Amz-Signature=ab",
        "http://host.example/data/shard 0.tar",
    ],
)
def test_remote_url_is_one_argv_item(url, mode, monkeypatch):
    from tools import compute_shard_cmvn_stats, extract_shard_data

    module = compute_shard_cmvn_stats if mode == "cmvn" else extract_shard_data
    if mode == "cmvn":
        dataset = module.AudioIterableDataset("")
    else:
        dataset = module.AudioIterableDataset("", mode)

    calls = []

    class FakePopen:
        def __init__(self, cmd, **kwargs):
            calls.append((cmd, kwargs))
            self.stdout = io.BytesIO()

    monkeypatch.setattr(module, "Popen", FakePopen)
    (sample,) = dataset.url_opener([{"src": url}])

    cmd, kwargs = calls[0]
    assert cmd == ["wget", "-q", "-O", "-", url]
    assert not kwargs.get("shell", False)
    assert sample["stream"] is sample["process"].stdout


@pytest.mark.parametrize("mode", ["text", "duration", "audio", "cmvn", "dataset"])
def test_read_shard_from_pipe(mode):
    from tools import compute_shard_cmvn_stats, extract_shard_data
    from wenet.dataset.datapipes import TarsDataPipe

    shard = Path(__file__).parents[1] / "resources/dataset/shards/shards_000000000.tar"
    # Like the downloader, provide a non-seekable stdout without using the network.
    command = [
        sys.executable,
        "-c",
        "import sys; sys.stdout.buffer.write(open(sys.argv[1], 'rb').read())",
        str(shard),
    ]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        sample = {"src": str(shard), "stream": process.stdout, "process": process}
        if mode == "dataset":
            sample.update(file_name="data.list", line=str(shard))
            rows = list(TarsDataPipe([sample]))
        else:
            if mode == "cmvn":
                dataset = compute_shard_cmvn_stats.AudioIterableDataset("")
            else:
                dataset = extract_shard_data.AudioIterableDataset("", mode)
            rows = list(dataset.tar_file_and_group(sample))
    assert process.returncode == 0
    assert len(rows) == 2
    for row in rows:
        if mode == "dataset":
            assert row["txt"] and row["wav"]
        elif mode == "text":
            assert row["txt"]
        elif mode == "duration":
            assert row["duration"] > 0
        else:
            assert row["wav"].numel() > 0
            assert row["sample_rate"] > 0
