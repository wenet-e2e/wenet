#!/usr/bin/env python3

# Copyright (c) 2024 Timekettle Inc. (authors: Sirui Li)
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

import argparse
import io
import logging
import os
import tarfile
from subprocess import PIPE, Popen
from urllib.parse import urlparse
from urllib.request import url2pathname

import soundfile
import torch
from torch.utils.data import DataLoader, IterableDataset
from tqdm import tqdm

from wenet.utils.audio_utils import load_audio, save_audio

AUDIO_FORMAT_SETS = set(["flac", "mp3", "m4a", "ogg", "opus", "wav", "wma"])


class AudioIterableDataset(IterableDataset):
    def __init__(self, file_list, flag):
        self.file_list = file_list
        self.flag = flag

    def parse_file_list(self):
        worker_info = torch.utils.data.get_worker_info()
        with open(self.file_list, "r") as f:
            parsed_files = [{"src": line.strip()} for line in f]

        if worker_info:
            # split workload
            worker_id = worker_info.id
            num_workers = worker_info.num_workers
            parsed_files = parsed_files[worker_id::num_workers]

        return parsed_files

    def url_opener(self, data):
        for sample in data:
            assert "src" in sample
            url = sample["src"]
            try:
                pr = urlparse(url)
                # urlparse treats a Windows drive letter as a URL scheme.
                if os.path.isabs(url) or pr.scheme == "":
                    stream = open(url, "rb")
                elif pr.scheme == "file":
                    stream = open(url2pathname(pr.path), "rb")
                # network file, such as HTTP(HDFS/OSS/S3)/HTTPS/SCP
                else:
                    # No shell: it would cut a presigned url at the first '&'
                    cmd = ["wget", "-q", "-O", "-", url]
                    process = Popen(cmd, stdout=PIPE)
                    sample.update(process=process)
                    stream = process.stdout
                sample.update(stream=stream)
                yield sample
            except Exception as ex:
                logging.warning("Failed to open {}".format(url))

    def tar_file_and_group(self, sample):
        assert "stream" in sample
        stream = None
        try:
            # Downloader stdout cannot rewind during tar format detection.
            streaming = "process" in sample
            mode = "r|*" if streaming else "r:*"
            stream = tarfile.open(fileobj=sample["stream"], mode=mode)
            prev_prefix = None
            example = {}
            valid = True
            for tarinfo in stream:
                if tarinfo.isdir():
                    continue
                name = tarinfo.name
                pos = name.rfind(".")
                assert pos > 0
                prefix, postfix = name[:pos], name[pos + 1 :]
                if prev_prefix is not None and prefix != prev_prefix:
                    example["key"] = prev_prefix
                    if valid:
                        yield example
                    example = {}
                    valid = True
                with stream.extractfile(tarinfo) as file_obj:
                    try:
                        if postfix == "txt" and self.flag == "text":
                            example["txt"] = file_obj.read().decode("utf8").strip()
                        elif postfix in AUDIO_FORMAT_SETS and self.flag == "duration":
                            audio = io.BytesIO(file_obj.read()) if streaming else file_obj
                            info = soundfile.info(audio)
                            example["duration"] = info.duration
                        elif postfix in AUDIO_FORMAT_SETS and self.flag == "audio":
                            audio = io.BytesIO(file_obj.read()) if streaming else file_obj
                            waveform, sample_rate = load_audio(audio)
                            example["wav"] = waveform
                            example["sample_rate"] = sample_rate
                        elif self.flag == "content":
                            example[postfix] = file_obj.read()
                    except Exception as ex:
                        valid = False
                        logging.warning("{} error to parse {}".format(ex, name))
                prev_prefix = prefix
            if prev_prefix is not None and valid:
                example["key"] = prev_prefix
                yield example
        except Exception as ex:
            logging.warning(
                "In tar_file_and_group: {} when processing {}".format(ex, sample["src"])
            )
        finally:
            if stream is not None:
                stream.close()
            if "process" in sample:
                sample["process"].communicate()
            sample["stream"].close()

    def __iter__(self):
        parsed_files = self.parse_file_list()

        for sample in self.url_opener(parsed_files):
            yield from self.tar_file_and_group(sample)


def main():
    parser = argparse.ArgumentParser(
        description="Extract text or duration from shard data"
    )
    parser.add_argument("in_file", type=str, help="Input file list")
    parser.add_argument("out_file", type=str, help="Output file")
    parser.add_argument(
        "flag",
        type=str,
        choices=["text", "duration", "audio", "content"],
        help="Mode: text or duration",
    )
    parser.add_argument(
        "--num_workers", type=int, default=8, help="Number of worker threads"
    )
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")

    args = parser.parse_args()

    dataset = AudioIterableDataset(args.in_file, args.flag)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        collate_fn=list,
    )

    total_duration = 0.0

    if args.flag in ["text", "duration"]:
        f = open(args.out_file, "w")
    else:
        os.makedirs(args.out_file, exist_ok=True)

    with tqdm() as pbar:
        for batch in dataloader:
            for result in batch:
                key = result["key"]
                if args.flag == "text":
                    text = result["txt"]
                    print(f"{key} {text}", file=f)
                elif args.flag == "duration":
                    duration = result["duration"]
                    total_duration += duration
                    print(f"{key} {duration}", file=f)
                elif args.flag == "audio":
                    sample_rate = result["sample_rate"]
                    wav = result["wav"]
                    duration = wav.shape[-1] / sample_rate
                    total_duration += duration
                    save_audio(f"{args.out_file}/{key}.wav", wav, sample_rate)
                elif args.flag == "content":
                    for postfix, content in result.items():
                        if postfix != "key":
                            out_file = f"{args.out_file}/{key}.{postfix}"
                            with open(out_file, "wb") as f1:
                                f1.write(content)
            pbar.update()

    if args.flag in ["text", "duration"]:
        f.close()

    print(
        f"Mode: {args.flag} total duration: {total_duration / 3600} h "
        f"saved to: {args.out_file}"
    )


if __name__ == "__main__":
    main()
