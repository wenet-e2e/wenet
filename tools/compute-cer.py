#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import codecs
import re
import sys
import unicodedata

remove_tag = True
tag_pattern = re.compile(r'<[^<>\s]+>')
spacelist = [' ', '\t', '\r', '\n']
puncts = [
    '!', ',', '?', '、', '。', '！', '，', '；', '？', '：', '「', '」', '︰', '『', '』',
    '《', '》'
]


def characterize(string):
    res = []
    i = 0
    while i < len(string):
        char = string[i]
        if char in puncts:
            i += 1
            continue
        cat1 = unicodedata.category(char)
        # https://unicodebook.readthedocs.io/unicode.html#unicode-categories
        if cat1 == 'Zs' or cat1 == 'Cn' or char in spacelist:  # space or not assigned
            i += 1
            continue
        if cat1 == 'Lo':  # letter-other
            res.append(char)
            i += 1
        else:
            # Keep complete tags like <unk><噪声> separate, even with CJK text.
            if char == '<':
                tag = tag_pattern.match(string, i)
                if tag:
                    res.append(tag.group())
                    i = tag.end()
                    continue
            j = i + 1
            while j < len(string):
                c = string[j]
                if ord(c) >= 128 or c in spacelist or c in puncts:
                    break
                if c == '<' and tag_pattern.match(string, j):
                    break
                j += 1
            res.append(string[i:j])
            i = j
    return res


def split_utterance(line, tochar):
    """Keep the utterance ID intact when splitting the transcript."""
    if not tochar:
        return line.split()
    fields = line.split(maxsplit=1)
    if len(fields) == 2:
        return [fields[0], *characterize(fields[1])]
    return fields


def stripoff_tags(x):
    if not x:
        return ''
    chars = []
    i = 0
    T = len(x)
    while i < T:
        if x[i] == '<':
            while i < T and x[i] != '>':
                i += 1
            i += 1
        else:
            chars.append(x[i])
            i += 1
    return ''.join(chars)


def normalize(sentence, ignore_words, cs, split=None):
    """ sentence, ignore_words are both in unicode
    """
    new_sentence = []
    for token in sentence:
        x = token
        if not cs:
            x = x.upper()
        if x in ignore_words:
            continue
        if remove_tag:
            x = stripoff_tags(x)
        if not x:
            continue
        if split and x in split:
            new_sentence += split[x]
        elif not x.startswith(("<", "[", "{")):  # keep tags whole
            for k in x:
                new_sentence.append(k)
        else:
            new_sentence.append(x)
    return new_sentence


class Calculator:

    _UNIT_COST = {'cor': 0, 'sub': 1, 'del': 1, 'ins': 1}

    def __init__(self):
        self.data = {}
        self.space = []
        self.cost = self._UNIT_COST.copy()

    def _align_unit_cost(self, lab, rec):
        # Myers' bit-vector update. Bit j-1 describes column j. Each
        # adjacent distance difference is -1, 0 or +1 for unit edit costs.
        # Build masks only for tokens that occur in the reference.
        matches = dict.fromkeys(lab, 0)
        for j in range(1, len(rec)):
            if rec[j] in matches:
                matches[rec[j]] |= 1 << (j - 1)

        columns = len(rec) - 1
        mask = (1 << columns) - 1
        width = (columns + 7) // 8
        # The initial distance row is 0, 1, 2, ... .
        plus, minus = mask, 0
        for i in range(1, len(lab)):
            equal = matches[lab[i]]
            vertical = equal | minus
            horizontal = (((equal & plus) + plus) ^ plus) | equal
            vertical_plus = minus | (mask & ~(horizontal | plus))
            vertical_minus = plus & horizontal

            # Column zero increases by one at each new row.
            shifted = (vertical_plus << 1) | 1
            plus = ((vertical_minus << 1) | ~(vertical | shifted)) & mask
            minus = shifted & vertical

            # A +1 from above or from the left permits a deletion or
            # insertion. Keep both masks so traceback can break ties.
            row = self.space[i]
            row[:width] = vertical_plus.to_bytes(width, 'little')
            row[width:2 * width] = plus.to_bytes(width, 'little')
        return width

    def _align_scalar(self, lab, rec):
        correct, substitute, delete, insert = range(4)
        for i in range(len(lab)):
            row = self.space[i]
            if len(row) < len(rec):
                row.extend(bytes(len(rec) - len(row)))
            row[0] = delete
        for j in range(1, len(rec)):
            self.space[0][j] = insert
        # Preserve the tie order: deletion, insertion, then diagonal.
        previous = list(range(len(rec)))
        current = [0] * len(rec)
        for i in range(1, len(lab)):
            row = self.space[i]
            current[0] = i
            for j in range(1, len(rec)):
                best = previous[j] + self.cost['del']
                direction = delete
                dist = current[j - 1] + self.cost['ins']
                if dist < best:
                    best = dist
                    direction = insert
                match = lab[i] == rec[j]
                dist = previous[j - 1] + self.cost['cor' if match else 'sub']
                if dist < best:
                    best = dist
                    direction = correct if match else substitute
                current[j] = best
                row[j] = direction
            previous, current = current, previous

    def calculate(self, lab, rec):
        # Keep the alignment sentinels local to this call. Hypotheses may
        # be reused for another reference with the same utterance ID.
        lab = ['', *lab]
        rec = ['', *rec]
        correct, substitute, delete, insert = range(4)
        while len(self.space) < len(lab):
            self.space.append(bytearray())
        for token in lab:
            if token not in self.data and len(token) > 0:
                self.data[token] = {
                    'all': 0,
                    'cor': 0,
                    'sub': 0,
                    'ins': 0,
                    'del': 0
                }
        for token in rec:
            if token not in self.data and len(token) > 0:
                self.data[token] = {
                    'all': 0,
                    'cor': 0,
                    'sub': 0,
                    'ins': 0,
                    'del': 0
                }
        # The bit-vector recurrence assumes unit costs. Keep the scalar
        # path for custom costs and short sequences.
        width = 0
        if min(len(lab), len(rec)) > 32 and self.cost == self._UNIT_COST:
            width = self._align_unit_cost(lab, rec)
        else:
            self._align_scalar(lab, rec)
        # Tracing back
        result = {
            'lab': [],
            'rec': [],
            'all': 0,
            'cor': 0,
            'sub': 0,
            'ins': 0,
            'del': 0
        }
        i = len(lab) - 1
        j = len(rec) - 1
        while i or j:
            if not width:
                direction = self.space[i][j]
            elif not i:
                direction = insert
            elif not j:
                direction = delete
            else:
                byte, bit = divmod(j - 1, 8)
                if self.space[i][byte] & (1 << bit):
                    direction = delete
                elif self.space[i][width + byte] & (1 << bit):
                    direction = insert
                else:
                    direction = correct if lab[i] == rec[j] else substitute
            if direction == correct:  # correct
                if len(lab[i]) > 0:
                    self.data[lab[i]]['all'] = self.data[lab[i]]['all'] + 1
                    self.data[lab[i]]['cor'] = self.data[lab[i]]['cor'] + 1
                    result['all'] = result['all'] + 1
                    result['cor'] = result['cor'] + 1
                result['lab'].append(lab[i])
                result['rec'].append(rec[j])
                i = i - 1
                j = j - 1
            elif direction == substitute:  # substitution
                if len(lab[i]) > 0:
                    self.data[lab[i]]['all'] = self.data[lab[i]]['all'] + 1
                    self.data[lab[i]]['sub'] = self.data[lab[i]]['sub'] + 1
                    result['all'] = result['all'] + 1
                    result['sub'] = result['sub'] + 1
                result['lab'].append(lab[i])
                result['rec'].append(rec[j])
                i = i - 1
                j = j - 1
            elif direction == delete:  # deletion
                if len(lab[i]) > 0:
                    self.data[lab[i]]['all'] = self.data[lab[i]]['all'] + 1
                    self.data[lab[i]]['del'] = self.data[lab[i]]['del'] + 1
                    result['all'] = result['all'] + 1
                    result['del'] = result['del'] + 1
                result['lab'].append(lab[i])
                result['rec'].append("")
                i = i - 1
            elif direction == insert:  # insertion
                if len(rec[j]) > 0:
                    self.data[rec[j]]['ins'] = self.data[rec[j]]['ins'] + 1
                    result['ins'] = result['ins'] + 1
                result['lab'].append("")
                result['rec'].append(rec[j])
                j = j - 1
        result['lab'].reverse()
        result['rec'].reverse()
        return result

    def overall(self):
        result = {'all': 0, 'cor': 0, 'sub': 0, 'ins': 0, 'del': 0}
        for token in self.data:
            result['all'] = result['all'] + self.data[token]['all']
            result['cor'] = result['cor'] + self.data[token]['cor']
            result['sub'] = result['sub'] + self.data[token]['sub']
            result['ins'] = result['ins'] + self.data[token]['ins']
            result['del'] = result['del'] + self.data[token]['del']
        return result

    def cluster(self, data):
        result = {'all': 0, 'cor': 0, 'sub': 0, 'ins': 0, 'del': 0}
        for token in data:
            if token in self.data:
                result['all'] = result['all'] + self.data[token]['all']
                result['cor'] = result['cor'] + self.data[token]['cor']
                result['sub'] = result['sub'] + self.data[token]['sub']
                result['ins'] = result['ins'] + self.data[token]['ins']
                result['del'] = result['del'] + self.data[token]['del']
        return result

    def keys(self):
        return list(self.data.keys())


def width(string):
    return sum(1 + (unicodedata.east_asian_width(c) in "AFW") for c in string)


def default_cluster(word):
    # Some characters have no name, such as control and private use characters
    unicode_names = [unicodedata.name(char, '') for char in word]
    for i in reversed(range(len(unicode_names))):
        if unicode_names[i].startswith('DIGIT'):  # 1
            unicode_names[i] = 'Number'  # 'DIGIT'
        elif (unicode_names[i].startswith('CJK UNIFIED IDEOGRAPH')
              or unicode_names[i].startswith('CJK COMPATIBILITY IDEOGRAPH')):
            # 明 / 郎
            unicode_names[i] = 'Mandarin'  # 'CJK IDEOGRAPH'
        elif (unicode_names[i].startswith('LATIN CAPITAL LETTER')
              or unicode_names[i].startswith('LATIN SMALL LETTER')):
            # A / a
            unicode_names[i] = 'English'  # 'LATIN LETTER'
        elif unicode_names[i].startswith('HIRAGANA LETTER'):  # は こ め
            unicode_names[i] = 'Japanese'  # 'GANA LETTER'
        elif (unicode_names[i].startswith('AMPERSAND')
              or unicode_names[i].startswith('APOSTROPHE')
              or unicode_names[i].startswith('COMMERCIAL AT')
              or unicode_names[i].startswith('DEGREE CELSIUS')
              or unicode_names[i].startswith('EQUALS SIGN')
              or unicode_names[i].startswith('FULL STOP')
              or unicode_names[i].startswith('HYPHEN-MINUS')
              or unicode_names[i].startswith('LOW LINE')
              or unicode_names[i].startswith('NUMBER SIGN')
              or unicode_names[i].startswith('PLUS SIGN')
              or unicode_names[i].startswith('SEMICOLON')):
            # & / ' / @ / ℃ / = / . / - / _ / # / + / ;
            del unicode_names[i]
        else:
            return 'Other'
    if len(unicode_names) == 0:
        return 'Other'
    if len(unicode_names) == 1:
        return unicode_names[0]
    for i in range(len(unicode_names) - 1):
        if unicode_names[i] != unicode_names[i + 1]:
            return 'Other'
    return unicode_names[0]


def print_summary(result, emit_json, name='Overall', source=None):
    if emit_json:
        if source is None:
            emit_json(result, 'overall')
        else:
            emit_json(result, 'cluster', name=name, source=source)
        return
    if result['all'] != 0:
        wer = float(result['ins'] + result['sub'] +
                    result['del']) * 100.0 / result['all']
    else:
        wer = 0.0
    print('%s -> %4.2f %%' % (name, wer), end=' ')
    print('N=%d C=%d S=%d D=%d I=%d' %
          (result['all'], result['cor'], result['sub'], result['del'],
           result['ins']))


def usage():
    print("compute-wer.py : compute word error rate (WER) \
          and align recognition results and references.")
    print("         usage : python compute-wer.py [--cs={0,1}] \
          [--cluster=foo] [--ig=ignore_file] [--char={0,1}] [--v={0,1}] \
          [--padding-symbol={space,underline}] test.ref test.hyp > test.wer")
    print("   --format=FORMAT : text (default) or jsonl. "
          "Use --v=0 for the overall score only.")
    print("   --mode=MODE : handle reference IDs absent from the hypothesis "
          "file: present (skip, default), all (count deletions), "
          "strict (fail).")


if __name__ == '__main__':
    if len(sys.argv) == 1:
        usage()
        sys.exit(0)
    calculator = Calculator()
    cluster_file = ''
    ignore_words = set()
    tochar = False
    verbose = 1
    padding_symbol = ' '
    case_sensitive = False
    output_format = 'text'
    mode = 'present'
    max_words_per_line = sys.maxsize
    split = None
    while len(sys.argv) > 3:
        a = '--format='
        if sys.argv[1].startswith(a):
            output_format = sys.argv.pop(1)[len(a):]
            if output_format not in ('text', 'jsonl'):
                sys.exit("--format must be text or jsonl")
            continue
        a = '--mode='
        if sys.argv[1].startswith(a):
            mode = sys.argv.pop(1)[len(a):]
            if mode not in ('present', 'all', 'strict'):
                sys.exit("--mode must be present, all or strict")
            continue
        a = '--maxw='
        if sys.argv[1].startswith(a):
            b = sys.argv[1][len(a):]
            del sys.argv[1]
            max_words_per_line = int(b)
            if max_words_per_line <= 0:
                sys.exit("--maxw must be a positive integer")
            continue
        a = '--rt='
        if sys.argv[1].startswith(a):
            b = sys.argv[1][len(a):].lower()
            del sys.argv[1]
            remove_tag = b not in ('0', 'false')
            continue
        a = '--cs='
        if sys.argv[1].startswith(a):
            b = sys.argv[1][len(a):].lower()
            del sys.argv[1]
            case_sensitive = b not in ('0', 'false')
            continue
        a = '--cluster='
        if sys.argv[1].startswith(a):
            cluster_file = sys.argv[1][len(a):]
            del sys.argv[1]
            continue
        a = '--splitfile='
        if sys.argv[1].startswith(a):
            split_file = sys.argv[1][len(a):]
            del sys.argv[1]
            split = dict()
            with codecs.open(split_file, 'r', 'utf-8-sig') as fh:
                for line in fh:  # line in unicode
                    words = line.strip().split()
                    if len(words) >= 2:
                        split[words[0]] = words[1:]
            continue
        a = '--ig='
        if sys.argv[1].startswith(a):
            ignore_file = sys.argv[1][len(a):]
            del sys.argv[1]
            with codecs.open(ignore_file, 'r', 'utf-8-sig') as fh:
                for line in fh:  # line in unicode
                    line = line.strip()
                    if len(line) > 0:
                        ignore_words.add(line)
            continue
        a = '--char='
        if sys.argv[1].startswith(a):
            b = sys.argv[1][len(a):].lower()
            del sys.argv[1]
            tochar = b not in ('0', 'false')
            continue
        a = '--v='
        if sys.argv[1].startswith(a):
            b = sys.argv[1][len(a):].lower()
            del sys.argv[1]
            verbose = 0
            try:
                verbose = int(b)
            except Exception:
                if b != 'false':
                    verbose = 1
            continue
        a = '--padding-symbol='
        if sys.argv[1].startswith(a):
            b = sys.argv[1][len(a):].lower()
            del sys.argv[1]
            if b == 'space':
                padding_symbol = ' '
            elif b == 'underline':
                padding_symbol = '_'
            continue
        if True or sys.argv[1].startswith('-'):
            # ignore invalid switch
            del sys.argv[1]
            continue

    emit_json = None
    if output_format == 'jsonl':
        from error_rate_report import print_jsonl as emit_json

    if not case_sensitive:
        ig = set([w.upper() for w in ignore_words])
        ignore_words = ig

    default_clusters = {}
    default_words = {}

    ref_file = sys.argv[1]
    hyp_file = sys.argv[2]
    rec_set = {}
    if split and not case_sensitive:
        newsplit = dict()
        for w in split:
            words = split[w]
            for i in range(len(words)):
                words[i] = words[i].upper()
            newsplit[w.upper()] = words
        split = newsplit

    with codecs.open(hyp_file, 'r', 'utf-8-sig') as fh:
        for line in fh:
            array = split_utterance(line, tochar)
            if len(array) == 0:
                continue
            fid = array[0]
            rec_set[fid] = normalize(array[1:], ignore_words, case_sensitive,
                                     split)

    # compute error rate on the interaction of reference file and hyp file
    for line in open(ref_file, 'r', encoding='utf-8-sig'):
        array = split_utterance(line, tochar)
        if len(array) == 0:
            continue
        fid = array[0]
        if fid not in rec_set:
            if mode == 'strict':
                sys.exit(f"No hypothesis for utterance {fid}")
            if mode == 'present':
                continue
        lab = normalize(array[1:], ignore_words, case_sensitive, split)
        rec = rec_set.get(fid, [])
        if verbose and not emit_json:
            print('\nutt: %s' % fid)

        for word in rec + lab:
            if word not in default_words:
                default_cluster_name = default_cluster(word)
                if default_cluster_name not in default_clusters:
                    default_clusters[default_cluster_name] = {}
                if word not in default_clusters[default_cluster_name]:
                    default_clusters[default_cluster_name][word] = 1
                default_words[word] = default_cluster_name

        result = calculator.calculate(lab, rec)
        if verbose and emit_json:
            emit_json(result, 'utterance', id=fid,
                      hypothesis_present=fid in rec_set)
        elif verbose:
            if result['all'] != 0:
                wer = float(result['ins'] + result['sub'] +
                            result['del']) * 100.0 / result['all']
            else:
                wer = 0.0
            print('WER: %4.2f %%' % wer, end=' ')
            print('N=%d C=%d S=%d D=%d I=%d' %
                  (result['all'], result['cor'], result['sub'], result['del'],
                   result['ins']))
            space = {}
            space['lab'] = []
            space['rec'] = []
            for idx in range(len(result['lab'])):
                len_lab = width(result['lab'][idx])
                len_rec = width(result['rec'][idx])
                length = max(len_lab, len_rec)
                space['lab'].append(length - len_lab)
                space['rec'].append(length - len_rec)
            upper_lab = len(result['lab'])
            upper_rec = len(result['rec'])
            lab1, rec1 = 0, 0
            while lab1 < upper_lab or rec1 < upper_rec:
                if verbose > 1:
                    print('lab(%s):' % fid, end=' ')
                else:
                    print('lab:', end=' ')
                lab2 = min(upper_lab, lab1 + max_words_per_line)
                for idx in range(lab1, lab2):
                    token = result['lab'][idx]
                    print('{token}'.format(token=token), end='')
                    for n in range(space['lab'][idx]):
                        print(padding_symbol, end='')
                    print(' ', end='')
                print()
                if verbose > 1:
                    print('rec(%s):' % fid, end=' ')
                else:
                    print('rec:', end=' ')
                rec2 = min(upper_rec, rec1 + max_words_per_line)
                for idx in range(rec1, rec2):
                    token = result['rec'][idx]
                    print('{token}'.format(token=token), end='')
                    for n in range(space['rec'][idx]):
                        print(padding_symbol, end='')
                    print(' ', end='')
                print('\n', end='\n')
                lab1 = lab2
                rec1 = rec2

    if verbose and not emit_json:
        print('==================================================='
              '========================')
        print()

    result = calculator.overall()
    print_summary(result, emit_json)
    if not verbose and not emit_json:
        print()

    if verbose:
        for cluster_id in default_clusters:
            result = calculator.cluster(k
                                        for k in default_clusters[cluster_id])
            print_summary(result, emit_json, cluster_id, 'default')
        if len(cluster_file) > 0:  # compute separated WERs for word clusters
            cluster_id = ''
            cluster = []
            for line in open(cluster_file, 'r', encoding='utf-8-sig'):
                for token in line.split():
                    # end of cluster reached, like </Keyword>
                    if token[0:2] == '</' and token[len(token) - 1] == '>' and \
                       token.lstrip('</').rstrip('>') == cluster_id :
                        members = set(cluster) if case_sensitive else {
                            word.upper() for word in cluster
                        }
                        result = calculator.cluster(members)
                        print_summary(result, emit_json, cluster_id, 'custom')
                        cluster_id = ''
                        cluster = []
                    # begin of cluster reached, like <Keyword>
                    elif (token[0] == '<' and token[len(token) - 1] == '>'
                          and cluster_id == ''):
                        cluster_id = token.lstrip('<').rstrip('>')
                        cluster = []
                    # general terms, like WEATHER / CAR / ...
                    else:
                        cluster.append(token)
        if not emit_json:
            print()
            print('======================================='
                  '====================================')
