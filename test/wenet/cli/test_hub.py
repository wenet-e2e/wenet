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


@pytest.mark.parametrize("name", [
    "whisper-tiny", "whisper-base", "whisper-small", "whisper-medium",
    "whisper-large-v3", "whisper-large-v3-turbo"
])
def test_whisper_model_name(name, monkeypatch):
    # An unknown name is returned unchanged and used as a local directory.
    monkeypatch.setattr(Hub, "download_model", lambda model: f"hub/{model}")
    assert load_or_download(name) == f"hub/{name}"
    assert Hub.assets[name] == f"{name}.tar.gz"


def test_download_model_uses_modelscope_file_url(model_home, monkeypatch,
                                                 tmp_path):
    archive = write_archive(
        tmp_path / "good.tar.gz", {
            "model/final.pt": b"weights",
            "model/train.yaml": b"config",
        })
    calls = []
    patch_urlretrieve(monkeypatch, archive, calls)

    model_dir = Hub.download_model("whisper-tiny")

    assert model_dir == os.path.join(model_home, ".wenet", "whisper-tiny")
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
    assert (tmp_path / ".wenet" / "whisper-tiny" / "final.pt").is_file()
    assert (tmp_path / ".wenet" / "whisper-tiny" / "train.yaml").is_file()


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
