import io
import os
import tarfile
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlparse

import pytest

from wenet.cli.hub import Hub
from wenet.cli.model import load_or_download


@pytest.fixture
def model_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    return tmp_path


def write_archive(path, members):
    with tarfile.open(path, "w:gz") as tar:
        for name, content in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))
    return path


def patch_urlretrieve(monkeypatch, archive_or_error, calls):
    def fake_urlretrieve(url, filename=None, reporthook=None, data=None):
        calls.append(url)
        if isinstance(archive_or_error, BaseException):
            raise archive_or_error
        with open(archive_or_error, "rb") as src, open(filename, "wb") as dst:
            dst.write(src.read())
        return filename, None

    monkeypatch.setattr("wenet.cli.hub.urlretrieve", fake_urlretrieve)


def cache_dir(home, model_name="whisper-tiny"):
    return home / ".wenet" / model_name


def install_archive(monkeypatch, home, members):
    archive = write_archive(home / "model.tar.gz", members)
    calls = []
    patch_urlretrieve(monkeypatch, archive, calls)
    return calls


@pytest.mark.parametrize("name", [
    "whisper-tiny", "whisper-base", "whisper-small", "whisper-medium",
    "whisper-large-v3", "whisper-large-v3-turbo"
])
def test_whisper_model_name(name, monkeypatch):
    # An unknown name is returned unchanged and used as a local directory.
    monkeypatch.setattr(Hub, "download_model", lambda model: f"hub/{model}")
    assert load_or_download(name) == f"hub/{name}"
    assert Hub.assets[name] == f"{name}.tar.gz"


def test_download_model_uses_modelscope_file_url(model_home, monkeypatch):
    calls = install_archive(monkeypatch, model_home, {
        "whisper-tiny/final.pt": b"weights",
        "whisper-tiny/train.yaml": b"config",
    })

    model_dir = Hub.download_model("whisper-tiny")

    assert model_dir == str(cache_dir(model_home))
    assert len(calls) == 1
    parsed = urlparse(calls[0])
    assert parsed.scheme == "https"
    assert parsed.netloc == "modelscope.cn"
    assert parsed.path == (
        "/api/v1/datasets/wenet/wenet_pretrained_models/repo")
    assert parse_qs(parsed.query) == {
        "Revision": ["master"],
        "FilePath": ["whisper-tiny.tar.gz"],
    }
    assert (cache_dir(model_home) / "final.pt").read_bytes() == b"weights"
    assert (cache_dir(model_home) / "train.yaml").read_bytes() == b"config"
    assert sorted(os.listdir(model_dir)) == ["final.pt", "train.yaml"]


def test_download_model_preserves_http_error(model_home, monkeypatch):
    url = (
        "https://modelscope.cn/api/v1/datasets/wenet/"
        "wenet_pretrained_models/repo?FilePath=whisper-tiny.tar.gz")
    error = HTTPError(url, 404, "Not Found", None, None)
    patch_urlretrieve(monkeypatch, error, [])

    with pytest.raises(RuntimeError) as excinfo:
        Hub.download_model("whisper-tiny")

    assert isinstance(excinfo.value.__cause__, HTTPError)
    assert excinfo.value.__cause__.code == 404


@pytest.mark.parametrize(
    "members, expected, expected_weights",
    [
        (
            {
                "final.pt": b"flat-weights",
                "train.yaml": b"flat-config",
            },
            ["final.pt", "train.yaml"],
            b"flat-weights",
        ),
        (
            {
                "final.pt": b"root-weights",
                "train.yaml": b"root-config",
                "notes/info.txt": b"extra",
            },
            ["final.pt", "notes", "train.yaml"],
            b"root-weights",
        ),
        (
            {
                "model/final.pt": b"nested-weights",
                "model/train.yaml": b"nested-config",
            },
            ["final.pt", "train.yaml"],
            b"nested-weights",
        ),
    ],
    ids=["flat", "root-with-aux", "single-top-level-dir"],
)
def test_archive_layouts(model_home, monkeypatch, members, expected,
                         expected_weights):
    calls = install_archive(monkeypatch, model_home, members)

    model_dir = Hub.download_model("whisper-tiny")

    assert len(calls) == 1
    assert sorted(os.listdir(model_dir)) == expected
    assert (cache_dir(model_home) / "final.pt").read_bytes() == expected_weights
    assert (cache_dir(model_home) / "train.yaml").is_file()


def make_corrupt_archive(home):
    path = home / "corrupt.tar.gz"
    path.write_bytes(b"not a tar archive")
    return path


def make_truncated_archive(home):
    path = write_archive(home / "truncated.tar.gz", {
        "model/final.pt": b"weights" * 100,
        "model/train.yaml": b"config",
    })
    data = path.read_bytes()
    path.write_bytes(data[:len(data) // 2])
    return path


@pytest.mark.parametrize(
    "make_archive",
    [make_corrupt_archive, make_truncated_archive],
    ids=["corrupt", "truncated"],
)
def test_invalid_archive_raises_extract_error(model_home, monkeypatch,
                                              make_archive):
    archive = make_archive(model_home)
    patch_urlretrieve(monkeypatch, archive, [])

    with pytest.raises(RuntimeError,
                       match="Failed to extract model archive"):
        Hub.download_model("whisper-tiny")

    assert os.listdir(cache_dir(model_home)) == []


def test_empty_archive_raises_missing_files(model_home, monkeypatch):
    archive = write_archive(model_home / "empty.tar.gz", {})
    patch_urlretrieve(monkeypatch, archive, [])

    with pytest.raises(
            RuntimeError, match="missing required files: final.pt, "
            "train.yaml"):
        Hub.download_model("whisper-tiny")

    assert os.listdir(cache_dir(model_home)) == []


def test_missing_required_file_does_not_update_cache(model_home, monkeypatch):
    model_dir = cache_dir(model_home)
    model_dir.mkdir(parents=True)
    old_weights = model_dir / "final.pt"
    old_weights.write_bytes(b"old-weights")
    archive = write_archive(model_home / "incomplete.tar.gz", {
        "train.yaml": b"new-config",
    })
    patch_urlretrieve(monkeypatch, archive, [])

    with pytest.raises(RuntimeError, match="final.pt"):
        Hub.download_model("whisper-tiny")

    assert old_weights.read_bytes() == b"old-weights"
    assert not (model_dir / "train.yaml").exists()
    assert os.listdir(model_dir) == ["final.pt"]


def test_multiple_top_level_directories_raise(model_home, monkeypatch):
    archive = write_archive(model_home / "multi.tar.gz", {
        "first/final.pt": b"weights-1",
        "first/train.yaml": b"config-1",
        "second/final.pt": b"weights-2",
        "second/train.yaml": b"config-2",
    })
    patch_urlretrieve(monkeypatch, archive, [])

    with pytest.raises(
            RuntimeError, match="missing required files: final.pt, "
            "train.yaml"):
        Hub.download_model("whisper-tiny")

    assert os.listdir(cache_dir(model_home)) == []


def test_cache_hit_requires_regular_files(model_home, monkeypatch):
    model_dir = cache_dir(model_home)
    model_dir.mkdir(parents=True)
    (model_dir / "final.pt").mkdir()
    (model_dir / "train.yaml").write_bytes(b"cached-config")
    calls = install_archive(monkeypatch, model_home, {
        "final.pt": b"new-weights",
        "train.yaml": b"new-config",
    })

    result = Hub.download_model("whisper-tiny")

    assert result == str(model_dir)
    assert len(calls) == 1
    assert (model_dir / "final.pt").is_file()
    assert (model_dir / "final.pt").read_bytes() == b"new-weights"


def test_complete_cache_skips_download(model_home, monkeypatch):
    model_dir = cache_dir(model_home)
    model_dir.mkdir(parents=True)
    (model_dir / "final.pt").write_bytes(b"weights")
    (model_dir / "train.yaml").write_bytes(b"config")
    calls = []
    patch_urlretrieve(monkeypatch,
                      AssertionError("download should not be called"), calls)

    result = Hub.download_model("whisper-tiny")

    assert result == str(model_dir)
    assert calls == []


def test_download_failure_keeps_cache_and_cleans_temp(model_home, monkeypatch):
    model_dir = cache_dir(model_home)
    model_dir.mkdir(parents=True)
    old_file = model_dir / "units.txt"
    old_file.write_bytes(b"keep-me")
    calls = []

    def failing_urlretrieve(url, filename=None, reporthook=None, data=None):
        calls.append(url)
        with open(filename, "wb") as fout:
            fout.write(b"partial-download")
        raise HTTPError(url, 500, "Server Error", None, None)

    monkeypatch.setattr("wenet.cli.hub.urlretrieve", failing_urlretrieve)

    with pytest.raises(RuntimeError,
                       match="Failed to download model archive") as excinfo:
        Hub.download_model("whisper-tiny")

    assert isinstance(excinfo.value.__cause__, HTTPError)
    assert calls and "FilePath=whisper-tiny.tar.gz" in calls[0]
    assert old_file.read_bytes() == b"keep-me"
    assert os.listdir(model_dir) == ["units.txt"]


def test_punc_archive_uses_punc_required_files(model_home, monkeypatch):
    calls = install_archive(monkeypatch, model_home, {
        "punc/final.zip": b"punc-model",
        "punc/units.txt": b"punc-units",
        "punc/jieba_usr_dict": b"dict",
    })

    model_dir = Hub.download_model("punc")

    punc_dir = cache_dir(model_home, "punc")
    assert model_dir == str(punc_dir)
    assert parse_qs(urlparse(calls[0]).query)["FilePath"] == ["punc.tar.gz"]
    assert sorted(os.listdir(punc_dir)) == [
        "final.zip", "jieba_usr_dict", "units.txt"
    ]
    assert (punc_dir / "final.zip").read_bytes() == b"punc-model"
    assert (punc_dir / "units.txt").read_bytes() == b"punc-units"


def test_complete_punc_cache_skips_download(model_home, monkeypatch):
    punc_dir = cache_dir(model_home, "punc")
    punc_dir.mkdir(parents=True)
    (punc_dir / "final.zip").write_bytes(b"punc-model")
    (punc_dir / "units.txt").write_bytes(b"punc-units")
    calls = []
    patch_urlretrieve(monkeypatch,
                      AssertionError("download should not be called"), calls)

    result = Hub.download_model("punc")

    assert result == str(punc_dir)
    assert calls == []


def test_archive_ignores_macos_metadata(model_home, monkeypatch):
    calls = install_archive(monkeypatch, model_home, {
        "._sensevoice_small": b"appledouble",
        "sensevoice_small/final.pt": b"weights",
        "sensevoice_small/train.yaml": b"config",
        "sensevoice_small/._final.pt": b"appledouble",
        "sensevoice_small/.DS_Store": b"metadata",
    })

    model_dir = Hub.download_model("sensevoice_small")

    assert len(calls) == 1
    assert "FilePath=sensevoice_small.tar.gz" in calls[0]
    assert sorted(os.listdir(model_dir)) == ["final.pt", "train.yaml"]
    assert (cache_dir(model_home, "sensevoice_small") /
            "final.pt").read_bytes() == b"weights"
