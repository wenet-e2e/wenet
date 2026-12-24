import pytest

from wenet.cli.hub import Hub
from wenet.cli.model import load_or_download


@pytest.mark.parametrize("name", [
    "whisper-tiny", "whisper-base", "whisper-small", "whisper-medium",
    "whisper-large-v3", "whisper-large-v3-turbo"
])
def test_whisper_model_name(name, monkeypatch):
    # An unknown name is returned unchanged and used as a local directory.
    monkeypatch.setattr(Hub, "download_model", lambda model: f"hub/{model}")
    assert load_or_download(name) == f"hub/{name}"
    assert Hub.assets[name] == f"{name}.tar.gz"
