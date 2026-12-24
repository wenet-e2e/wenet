# Copyright (c) 2022  Mddct(hamddct@gmail.com)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlretrieve

import tqdm


def _is_archive_metadata(name):
    return name.startswith("._") or name in (".DS_Store", "__MACOSX")


def _get_payload_dir(extract_dir):
    entries = [
        entry for entry in os.listdir(extract_dir)
        if not _is_archive_metadata(entry)
    ]
    if len(entries) == 1:
        only_entry = os.path.join(extract_dir, entries[0])
        if os.path.isdir(only_entry):
            return only_entry
    return extract_dir


def _missing_files(directory, required_files):
    return [
        filename for filename in required_files
        if not os.path.isfile(os.path.join(directory, filename))
    ]


def download(url: str,
             dest: str,
             only_child=True,
             required_files=()):
    """Download a model archive from url and extract it into dest.
    """
    assert os.path.exists(dest)
    print('Downloading {} to {}'.format(url, dest))

    def progress_hook(t):
        last_b = [0]

        def update_to(b=1, bsize=1, tsize=None):
            if tsize not in (None, -1):
                t.total = tsize
            displayed = t.update((b - last_b[0]) * bsize)
            last_b[0] = b
            return displayed

        return update_to

    # Keep the temporary files on the same filesystem as dest.
    with tempfile.TemporaryDirectory(dir=dest) as temp_dir:
        tar_path = os.path.join(temp_dir, "model.tar.gz")
        extract_dir = os.path.join(temp_dir, "extracted")
        os.makedirs(extract_dir)

        with tqdm.tqdm(unit='B',
                       unit_scale=True,
                       unit_divisor=1024,
                       miniters=1,
                       desc="model.tar.gz") as t:
            try:
                urlretrieve(url,
                            filename=tar_path,
                            reporthook=progress_hook(t),
                            data=None)
            except OSError as e:
                raise RuntimeError(
                    f"Failed to download model archive from {url}") from e
            t.total = t.n

        try:
            with tarfile.open(tar_path, 'r') as tar:
                tar.extractall(path=extract_dir)
        except (tarfile.TarError, OSError, EOFError) as e:
            raise RuntimeError(
                f"Failed to extract model archive from {url}") from e

        payload_dir = _get_payload_dir(extract_dir)
        missing = _missing_files(payload_dir, required_files)
        if missing:
            raise RuntimeError(
                f"Model archive from {url} is missing required files: "
                f"{', '.join(missing)}")

        for item in os.listdir(payload_dir):
            if _is_archive_metadata(item):
                continue
            source_item = os.path.join(payload_dir, item)
            dest_item = os.path.join(dest, item)
            if os.path.exists(dest_item):
                if os.path.isdir(dest_item):
                    shutil.rmtree(dest_item)
                else:
                    os.remove(dest_item)
            shutil.move(source_item, dest)
            print(f"Extract {source_item} to {dest}")


class Hub(object):
    """Hub for wenet pretrain model
    """
    # TODO(Binbin Zhang): make assets class to support more models
    assets = {
        "wenetspeech": "wenetspeech_u2pp_conformer_exp.tar.gz",
        "whisper-tiny": "whisper-tiny.tar.gz",
        "whisper-base": "whisper-base.tar.gz",
        "whisper-small": "whisper-small.tar.gz",
        "whisper-medium": "whisper-medium.tar.gz",
        "whisper-large-v3": "whisper-large-v3.tar.gz",
        "whisper-large-v3-turbo": "whisper-large-v3-turbo.tar.gz",
        "paraformer": "paraformer.tar.gz",
        "firered": "firered.tar.gz",
        "sensevoice_small": "sensevoice_small.tar.gz",
        "punc": "punc.tar.gz"
    }

    def __init__(self) -> None:
        pass

    @staticmethod
    def download_model(model_name: str) -> str:
        if model_name not in Hub.assets.keys():
            print('ERROR: Unsupported model {} !!!'.format(model_name))
            sys.exit(1)
        required_files = (
            ("final.zip", "units.txt")
            if model_name == "punc" else ("final.pt", "train.yaml")
        )
        model = Hub.assets[model_name]
        model_dir = os.path.join(Path.home(), ".wenet", model_name)
        if not os.path.exists(model_dir):
            os.makedirs(model_dir)
        if not _missing_files(model_dir, required_files):
            return model_dir
        # If not exist, download
        params = urlencode({
            "Revision": "master",
            "FilePath": model,
        })
        model_url = (
            "https://modelscope.cn/api/v1/datasets/"
            "wenet/wenet_pretrained_models/repo?"
            f"{params}"
        )
        download(model_url,
                 model_dir,
                 only_child=True,
                 required_files=required_files)
        return model_dir
