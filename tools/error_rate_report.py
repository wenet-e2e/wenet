"""JSON Lines output shared by compute-wer.py and compute-cer.py."""

import json


def _alignment(labels, predictions):
    for ref, hyp in zip(labels, predictions):
        if not ref:
            op = 'ins'
        elif not hyp:
            op = 'del'
        else:
            op = 'cor' if ref == hyp else 'sub'
        yield {'ref': ref or None, 'hyp': hyp or None, 'op': op}


def print_jsonl(result, kind, **fields):
    counts = {key: result[key] for key in ('all', 'cor', 'sub', 'del', 'ins')}
    errors = counts['sub'] + counts['del'] + counts['ins']
    rate = errors * 100.0 / counts['all'] if counts['all'] else 0.0
    if kind == 'utterance':
        fields['alignment'] = list(_alignment(result['lab'], result['rec']))
    print(json.dumps({
        'type': kind,
        **fields,
        **counts,
        'error_rate_percent': rate,
    }))
