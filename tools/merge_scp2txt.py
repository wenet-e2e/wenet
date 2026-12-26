#!/usr/bin/env python3
# encoding: utf-8

from __future__ import print_function, unicode_literals

import argparse
import codecs
import logging
import re
import sys
from contextlib import ExitStack
from distutils.util import strtobool
from io import open
from itertools import zip_longest

PY2 = sys.version_info[0] == 2
sys.stdin = codecs.getreader('utf-8')(sys.stdin if PY2 else sys.stdin.buffer)
sys.stdout = codecs.getwriter('utf-8')(
    sys.stdout if PY2 else sys.stdout.buffer)


# Special types:
def shape(x):
    """Change str to List[int]

    >>> shape('3,5')
    [3, 5]
    >>> shape(' [3, 5] ')
    [3, 5]

    """

    # x: ' [3, 5] ' -> '3, 5'
    x = x.strip()
    if x[0] == '[':
        x = x[1:]
    if x[-1] == ']':
        x = x[:-1]

    return list(map(int, x.split(',')))


def parse_scp(spec):
    key, value = spec.strip().split(':', 1)
    # A Windows drive colon precedes a slash, unlike the optional :type.
    return key, re.split(r':(?![/\\])', value, maxsplit=1)[0]


def get_parser():
    parser = argparse.ArgumentParser(
        description='Given each file paths with such format as '
        '<key>:<file>:<type>. type> can be omitted and the default '
        'is "str". e.g. {} '
        '--input-scps feat:data/feats.scp shape:data/utt2feat_shape:shape '
        '--input-scps feat:data/feats2.scp shape:data/utt2feat2_shape:shape '
        '--output-scps text:data/text shape:data/utt2text_shape:shape '
        '--scps utt2spk:data/utt2spk'.format(sys.argv[0]),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--input-scps',
                        type=str,
                        nargs='*',
                        action='append',
                        default=[],
                        help='files for the inputs')
    parser.add_argument('--output-scps',
                        type=str,
                        nargs='*',
                        action='append',
                        default=[],
                        help='files for the outputs')
    parser.add_argument('--scps',
                        type=str,
                        nargs='+',
                        default=[],
                        help='The files except for the input and outputs')
    parser.add_argument('--verbose',
                        '-V',
                        default=1,
                        type=int,
                        help='Verbose option')
    parser.add_argument('--allow-one-column',
                        type=strtobool,
                        default=False,
                        help='Allow one column in input scp files. '
                        'In this case, the value will be empty string.')
    parser.add_argument('--out',
                        '-O',
                        type=str,
                        help='The output filename. '
                        'If omitted, then output to sys.stdout')
    return parser


if __name__ == '__main__':
    parser = get_parser()
    args = parser.parse_args()
    args.scps = [args.scps]

    # logging info
    logfmt = "%(asctime)s (%(module)s:%(lineno)d) %(levelname)s: %(message)s"
    if args.verbose > 0:
        logging.basicConfig(level=logging.INFO, format=logfmt)
    else:
        logging.basicConfig(level=logging.WARN, format=logfmt)

    assert (len(args.input_scps) == 1)
    inputs = dict(parse_scp(spec) for spec in args.input_scps[0])
    assert ('feat' in inputs)
    assert ('shape' in inputs)

    assert (len(args.output_scps) == 1)
    outputs = dict(parse_scp(spec) for spec in args.output_scps[0])
    assert ('shape' in outputs)
    assert ('text' in outputs)
    assert ('token' in outputs)
    assert ('tokenid' in outputs)

    files = [
        inputs['feat'], inputs['shape'], outputs['text'], outputs['token'],
        outputs['tokenid'], outputs['shape']
    ]
    fields = ['feat', 'feat_shape', 'text', 'token', 'tokenid', 'token_shape']
    with ExitStack() as stack:
        fids = [
            stack.enter_context(open(f, 'r', encoding='utf-8')) for f in files
        ]
        out = sys.stdout
        if args.out is not None:
            out = stack.enter_context(open(args.out, 'w', encoding='utf-8'))

        for number, lines in enumerate(zip_longest(*fids), 1):
            key = None
            row = []
            for field, path, line in zip(fields, files, lines):
                parts = line.split() if line is not None else []
                if not parts:
                    parser.error('{}: missing utterance at line {}'.format(
                        path, number))
                if key is None:
                    key = parts[0]
                    row.append('utt:{}'.format(key))
                elif parts[0] != key:
                    parser.error('{}: expected {} at line {}, got {}'.format(
                        path, key, number, parts[0]))
                row.append('{}:{}'.format(field, ' '.join(parts[1:])))
            out.write('\t'.join(row) + '\n')
