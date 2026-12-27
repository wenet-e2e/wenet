#!/usr/bin/env python3
# encoding: utf-8

import sys

from wenet.utils.audio_utils import load_audio

scp = sys.argv[1]
dur_scp = sys.argv[2]

with open(scp, 'r', encoding='utf-8') as f, \
        open(dur_scp, 'w', encoding='utf-8') as fout:
    cnt = 0
    total_duration = 0
    for line in f:
        wav_id, fname = line.strip().split(maxsplit=1)
        cnt += 1
        waveform, rate = load_audio(fname)
        frames = len(waveform[0])
        duration = frames / float(rate)
        total_duration += duration
        fout.write('{} {}\n'.format(wav_id, duration))
    print('process {} utts'.format(cnt))
    print('total {} s'.format(total_duration))
