import json
import runpy
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("script", ["compute-wer.py", "compute-cer.py"])
@pytest.mark.parametrize("width", [0, -1])
def test_reject_nonpositive_alignment_width(script, width, tmp_path):
    path = Path(__file__).resolve().parents[2] / "tools" / script
    # Empty transcripts keep a regression from printing unbounded alignments.
    transcript = tmp_path / "text"
    transcript.touch()
    result = subprocess.run([
        sys.executable, str(path), f"--maxw={width}", str(transcript),
        str(transcript)
    ], capture_output=True, text=True)
    assert result.returncode != 0
    assert "--maxw" in result.stderr


@pytest.mark.parametrize("script", ["compute-wer.py", "compute-cer.py"])
def test_alignment_width_one(script, tmp_path):
    path = Path(__file__).resolve().parents[2] / "tools" / script
    transcript = tmp_path / "text"
    transcript.write_text("utt a b\n", encoding="utf-8")
    output = subprocess.check_output([
        sys.executable, str(path), "--maxw=1", str(transcript),
        str(transcript)
    ], text=True, timeout=10)
    assert output.count("lab:") == output.count("rec:") == 2


@pytest.mark.parametrize("script", ["compute-wer.py", "compute-cer.py"])
def test_verbose_alignment_preserves_utterance_id(script, tmp_path):
    path = Path(__file__).resolve().parents[2] / "tools" / script
    transcript = tmp_path / "text"
    transcript.write_text("录音_1 a b\n", encoding="utf-8")

    output = subprocess.check_output([
        sys.executable, "-X", "utf8", str(path), "--v=2", "--maxw=1",
        str(transcript), str(transcript)
    ], encoding="utf-8")

    assert output.count("lab(录音_1):") == 2
    assert output.count("rec(录音_1):") == 2


@pytest.mark.parametrize("script", ["compute-wer.py", "compute-cer.py"])
def test_reuse_alignment_space_across_utterances(script):
    path = Path(__file__).resolve().parents[2] / "tools" / script
    calculator = runpy.run_path(str(path))["Calculator"]
    scorer = calculator()

    for ref, hyp in [("abcde", "a"), ("a", "abcde"), ("", "ab"),
                     ("abc", ""), ("", ""), ("abc", "axc")]:
        result = scorer.calculate(list(ref), list(hyp))
        assert result == calculator().calculate(list(ref), list(hyp))

    # Only the first two rows were needed for the long hypothesis.
    assert len(scorer.space[-1]) == 2
    assert all(isinstance(row, bytearray) for row in scorer.space)


@pytest.mark.parametrize("script", ["compute-wer.py", "compute-cer.py"])
def test_long_alignment_keeps_ties_and_compact_traceback(script):
    path = Path(__file__).resolve().parents[2] / "tools" / script
    scorer = runpy.run_path(str(path))["Calculator"]()
    # Swaps at both ends exercise the tie order across byte boundaries.
    middle = ["语"] * 255
    ref = ["A", "B"] + middle + ["C", "D"]
    hyp = ["B", "A"] + middle + ["D", "C"]
    result = scorer.calculate(ref, hyp)
    assert result["lab"] == ["", "A", "B"] + middle + ["", "C", "D"]
    assert result["rec"] == ["B", "A", ""] + middle + ["D", "C", ""]
    assert result["cor"] == len(middle) + 2
    assert result["ins"] == result["del"] == 2
    assert scorer.cluster(["B", "D"])["sub"] == 0
    assert sum(map(len, scorer.space)) < len(ref) * len(hyp) // 2


@pytest.mark.parametrize("script", ["compute-wer.py", "compute-cer.py"])
def test_alignment_reuse_across_lengths_and_costs(script):
    path = Path(__file__).resolve().parents[2] / "tools" / script
    calculator = runpy.run_path(str(path))["Calculator"]
    scorer = calculator()
    tokens = list("语aB") * 45
    for n, m in [(129, 64), (63, 65), (33, 0), (0, 128), (64, 129)]:
        ref, hyp = tokens[:n], tokens[1:1 + m]
        assert scorer.calculate(ref, hyp) == calculator().calculate(ref, hyp)

    # Switch back to the scalar path on the same rows for custom costs.
    ref, hyp = ["语"] * 64 + ["A"], ["语"] * 64 + ["B"]
    for cost in [1, 3, 1]:
        scorer.cost["sub"] = cost
        result = scorer.calculate(ref, hyp)
        assert result["cor"] == 64
        assert result["sub"] == (1 if cost == 1 else 0)
        assert result["ins"] == result["del"] == (0 if cost == 1 else 1)


@pytest.mark.parametrize("script", ["compute-wer.py", "compute-cer.py"])
def test_scoring_reuses_hypothesis_without_changing_inputs(script):
    path = Path(__file__).resolve().parents[2] / "tools" / script
    scorer = runpy.run_path(str(path))["Calculator"]()
    ref, hyp = ["A"], ["B"]
    first = scorer.calculate(ref, hyp)
    # The CLI looks up the same hypothesis again for a repeated ID.
    second = scorer.calculate(["A"], hyp)
    assert second == first
    assert ref == ["A"]
    assert hyp == ["B"]
    assert scorer.overall() == {"all": 2, "cor": 0, "sub": 2, "ins": 0, "del": 0}


@pytest.mark.parametrize("script", ["compute-wer.py", "compute-cer.py"])
def test_alignment_ties_preserve_token_counts(script):
    path = Path(__file__).resolve().parents[2] / "tools" / script
    scorer = runpy.run_path(str(path))["Calculator"]()
    # Swapping two tokens costs the same as two substitutions. The old
    # deletion-first path matches A and counts B as inserted and deleted.
    result = scorer.calculate(["A", "B"], ["B", "A"])
    assert result["lab"] == ["", "A", "B"]
    assert result["rec"] == ["B", "A", ""]
    assert scorer.cluster(["A"])["cor"] == 1
    b = scorer.cluster(["B"])
    assert b["ins"] == b["del"] == 1
    assert b["sub"] == 0


@pytest.mark.parametrize("script", ["compute-wer.py", "compute-cer.py"])
@pytest.mark.parametrize("option", ["cs", "rt", "char", "v"])
def test_false_matches_zero(script, option, tmp_path):
    path = Path(__file__).resolve().parents[2] / "tools" / script
    ref, hyp = tmp_path / "ref", tmp_path / "hyp"
    ref.write_text("utt Hello,world <noise>\n", encoding="utf-8")
    hyp.write_text("utt hello,world\n", encoding="utf-8")

    def score(value):
        return subprocess.check_output([
            sys.executable, str(path), f"--{option}={value}",
            str(ref), str(hyp)
        ])

    assert score("False") == score("0")


@pytest.mark.parametrize("script,units", [
    ("compute-wer.py", 2),
    ("compute-cer.py", 10),
])
def test_ascii_punctuation_in_character_mode(script, units, tmp_path):
    path = Path(__file__).resolve().parents[2] / "tools" / script
    ref, hyp = tmp_path / "ref", tmp_path / "hyp"
    ref.write_text("utt Hello world\n", encoding="utf-8")
    hyp.write_text("utt Hello,world!? <noise,other>\n", encoding="utf-8")

    output = subprocess.check_output([
        sys.executable, str(path), "--char=1", "--v=0", str(ref), str(hyp)
    ], text=True)

    assert (f"Overall -> 0.00 % N={units} C={units} S=0 D=0 I=0"
            in output.splitlines())


@pytest.mark.parametrize("script", ["compute-wer.py", "compute-cer.py"])
@pytest.mark.parametrize("remove,insertions", [(1, 0), (0, 2)])
def test_unicode_tags_in_character_mode(script, remove, insertions, tmp_path):
    path = Path(__file__).resolve().parents[2] / "tools" / script
    ref, hyp = tmp_path / "ref", tmp_path / "hyp"
    ref.write_text("utt A你好\n", encoding="utf-8")
    hyp.write_text("utt A<噪声><笑声>你好\n", encoding="utf-8")

    output = subprocess.check_output([
        sys.executable, "-X", "utf8", str(path), "--char=1", f"--rt={remove}",
        "--v=0", str(ref), str(hyp)
    ], encoding="utf-8")

    assert f"N=3 C=3 S=0 D=0 I={insertions}\n" in output


@pytest.mark.parametrize("ref_word,hyp_word,counts", [
    ("don't", "dont", "N=5 C=4 S=0 D=1 I=0"),
    ("नमस्ते", "नमस्त", "N=6 C=5 S=0 D=1 I=0"),
    ("[noise]", "a", "N=1 C=0 S=1 D=0 I=0"),
])
def test_cer_splits_words_that_are_not_alnum(ref_word, hyp_word, counts,
                                             tmp_path):
    path = Path(__file__).resolve().parents[2] / "tools" / "compute-cer.py"
    ref, hyp = tmp_path / "ref", tmp_path / "hyp"
    ref.write_text(f"utt {ref_word}\n", encoding="utf-8")
    hyp.write_text(f"utt {hyp_word}\n", encoding="utf-8")

    output = subprocess.check_output([
        sys.executable, "-X", "utf8", str(path), "--v=0", str(ref), str(hyp)
    ], encoding="utf-8")

    assert counts in output


@pytest.mark.parametrize("script", ["compute-wer.py", "compute-cer.py"])
@pytest.mark.parametrize("signed", ["ref", "hyp", "split", "ignore", "cluster"])
def test_utf8_bom_in_scoring_inputs(script, signed, tmp_path):
    path = Path(__file__).resolve().parents[2] / "tools" / script
    files = {
        "ref": "u1 PAIR SKIP\nu2 C\n",
        "hyp": "u1 A X\nu2 C\n",
        "split": "PAIR A B\n",
        "ignore": "SKIP\n",
        "cluster": "<Keyword> B </Keyword>\n",
    }
    for name, text in files.items():
        encoding = "utf-8-sig" if signed == name else "utf-8"
        (tmp_path / name).write_text(text, encoding=encoding)

    output = subprocess.check_output([
        sys.executable, str(path), "--char=0", "--v=1",
        f"--splitfile={tmp_path / 'split'}", f"--ig={tmp_path / 'ignore'}",
        f"--cluster={tmp_path / 'cluster'}", str(tmp_path / "ref"),
        str(tmp_path / "hyp")
    ], text=True, timeout=10)

    assert "Overall -> 33.33 % N=3 C=2 S=1 D=0 I=0" in output.splitlines()
    assert "Keyword -> 100.00 % N=1 C=0 S=1 D=0 I=0" in output.splitlines()


@pytest.mark.parametrize("script", ["compute-wer.py", "compute-cer.py"])
def test_utf8_cluster(script, tmp_path):
    path = Path(__file__).resolve().parents[2] / "tools" / script
    text = tmp_path / "text"
    text.write_text("utt 봄 눈\n", encoding="utf-8")
    cluster = tmp_path / "cluster"
    cluster.write_text("<Keyword> 봄 </Keyword>\n", encoding="utf-8")

    output = subprocess.check_output([
        sys.executable, str(path), "--char=0", "--v=1", f"--cluster={cluster}",
        str(text), str(text)
    ], text=True)

    assert "Keyword -> 0.00 % N=1 C=1 S=0 D=0 I=0" in output.splitlines()


@pytest.mark.parametrize("script", ["compute-wer.py", "compute-cer.py"])
@pytest.mark.parametrize("prefix", ["", "录音_"])
@pytest.mark.parametrize("character_mode", [0, 1])
def test_scoring_preserves_utterance_ids(script, prefix, character_mode, tmp_path):
    test_dir = Path(__file__).resolve().parents[1]
    path = test_dir.parent / "tools" / script
    sample = test_dir / "resources" / "dataset" / "text"
    rows = [line.split(maxsplit=1) for line in
            sample.read_text(encoding="utf-8").splitlines()]
    ref, hyp = tmp_path / "ref", tmp_path / "hyp"
    ref.write_text("".join(f"{prefix}{uid} {text}\n" for uid, text in rows),
                   encoding="utf-8")
    hyp.write_text(
        f"{prefix}{rows[1][0]}\t{rows[1][1]}\n"
        f"{prefix}{rows[0][0]}\n",
        encoding="utf-8",
    )

    output = subprocess.check_output([
        sys.executable, "-X", "utf8", str(path), f"--char={character_mode}",
        "--v=0", str(ref), str(hyp)
    ], encoding="utf-8")

    # The empty AISHELL hypothesis must count as deletions. The LibriSpeech
    # hypothesis is listed first and must still match its own reference.
    cer = script == "compute-cer.py"
    deletions = len(rows[0][1]) if character_mode or cer else 1
    english_words = rows[1][1].split()
    correct = sum(map(len, english_words)) if cer else len(english_words)
    assert f"N={correct + deletions} C={correct} S=0 D={deletions} I=0" in output


def test_cer_splitfile(tmp_path):
    path = Path(__file__).resolve().parents[2] / "tools" / "compute-cer.py"
    ref, hyp, split = tmp_path / "ref", tmp_path / "hyp", tmp_path / "split"
    ref.write_text("utt 12개 사과\n", encoding="utf-8")
    hyp.write_text("utt 열 두 개 사 과\n", encoding="utf-8")
    split.write_text("12개 열 두 개\n", encoding="utf-8")

    output = subprocess.check_output([
        sys.executable, "-X", "utf8", str(path), "--char=0", "--v=0",
        f"--splitfile={split}", str(ref), str(hyp)
    ], encoding="utf-8")

    assert "Overall -> 0.00 % N=5 C=5 S=0 D=0 I=0" in output.splitlines()


@pytest.mark.parametrize("script, token", [("compute-wer.py", "aps"),
                                           ("compute-cer.py", "a")])
@pytest.mark.parametrize("cs", [0, 1])
def test_cluster_case(script, token, cs, tmp_path):
    path = Path(__file__).resolve().parents[2] / "tools" / script
    ref, hyp = tmp_path / "ref", tmp_path / "hyp"
    ref.write_text(f"utt 봄 {token}\n", encoding="utf-8")
    hyp.write_text("utt 봄\n", encoding="utf-8")
    cluster = tmp_path / "cluster"
    cluster.write_text(f"<Lower> {token} </Lower>\n"
                       f"<Upper> {token.upper()} </Upper>\n"
                       f"<Both> {token} {token.upper()} </Both>\n",
                       encoding="utf-8")

    lines = subprocess.check_output([
        sys.executable, "-X", "utf8", str(path), "--char=0", "--v=1",
        f"--cs={cs}", f"--cluster={cluster}", str(ref), str(hyp)
    ], encoding="utf-8").splitlines()

    deleted = "100.00 % N=1 C=0 S=0 D=1 I=0"
    empty = "0.00 % N=0 C=0 S=0 D=0 I=0"
    assert f"Lower -> {deleted}" in lines
    assert f"Upper -> {empty if cs else deleted}" in lines
    assert f"Both -> {deleted}" in lines


@pytest.mark.parametrize("script", ["compute-wer.py", "compute-cer.py"])
@pytest.mark.parametrize("cs", [0, 1])
def test_repeated_cluster_member_does_not_reweight_errors(script, cs, tmp_path):
    path = Path(__file__).resolve().parents[2] / "tools" / script
    ref, hyp = tmp_path / "ref", tmp_path / "hyp"
    ref.write_text("utt a b b\n", encoding="utf-8")
    hyp.write_text("utt b b\n", encoding="utf-8")
    cluster = tmp_path / "cluster"
    cluster.write_text("<Group> a a b </Group>\n", encoding="utf-8")

    output = subprocess.check_output([
        sys.executable, "-X", "utf8", str(path), "--char=0", "--v=1",
        f"--cs={cs}", f"--cluster={cluster}", str(ref), str(hyp)
    ], encoding="utf-8")
    assert "Group -> 33.33 % N=3 C=2 S=0 D=1 I=0" in output.splitlines()


@pytest.mark.parametrize("script", ["compute-wer.py", "compute-cer.py"])
def test_character_without_a_unicode_name(script, tmp_path):
    path = Path(__file__).resolve().parents[2] / "tools" / script
    transcript = tmp_path / "text"
    # A private use character and a zero byte
    transcript.write_text("utt a \ue000 b\x00\n", encoding="utf-8")
    output = subprocess.check_output(
        [sys.executable, "-X", "utf8", str(path), str(transcript), str(transcript)],
        encoding="utf-8",
        timeout=10)
    assert "Other -> 0.00 % N=2 C=2 S=0 D=0 I=0" in output


@pytest.mark.parametrize("script", ["compute-wer.py", "compute-cer.py"])
def test_missing_hypothesis_modes(script, tmp_path):
    path = Path(__file__).resolve().parents[2] / "tools" / script
    ref, hyp = tmp_path / "ref", tmp_path / "hyp"
    ref.write_text("ok a\nmissing b c\nempty d\n", encoding="utf-8")
    # An explicit empty transcript is present and always counts as a deletion.
    hyp.write_text("empty\nok a\n", encoding="utf-8")

    def score(*options):
        return subprocess.run([
            sys.executable, "-X", "utf8", str(path), "--v=0", *options,
            str(ref), str(hyp)
        ], capture_output=True, encoding="utf-8", timeout=10)

    default = score()
    assert default.returncode == 0
    assert "Overall -> 50.00 % N=2 C=1 S=0 D=1 I=0" in default.stdout
    assert score("--mode=present").stdout == default.stdout

    all_refs = score("--mode=all")
    assert all_refs.returncode == 0
    assert "Overall -> 75.00 % N=4 C=1 S=0 D=3 I=0" in all_refs.stdout

    strict = score("--mode=strict")
    assert strict.returncode != 0
    assert "missing" in strict.stderr
    assert score("--mode=unknown").returncode != 0


def score_jsonl(script, tmp_path, *options):
    path = Path(__file__).resolve().parents[2] / "tools" / script
    output = subprocess.check_output([
        sys.executable, "-X", "utf8", str(path), "--format=jsonl", *options,
        str(tmp_path / "ref"), str(tmp_path / "hyp")
    ], encoding="utf-8", cwd=tmp_path)
    return [json.loads(line) for line in output.splitlines()]


@pytest.mark.parametrize("script", ["compute-wer.py", "compute-cer.py"])
def test_jsonl_alignment_and_counts(script, tmp_path):
    (tmp_path / "ref").write_text('例_1 a b 语\nempty c\nlost d\nextra\n',
                                  encoding="utf-8")
    (tmp_path / "hyp").write_text('例_1 a " 语\nempty\nextra _\n',
                                  encoding="utf-8")
    cluster = tmp_path / "cluster"
    cluster.write_text("<English> a b </English>", encoding="utf-8")

    records = score_jsonl(script, tmp_path, "--mode=all", "--maxw=1",
                          "--padding-symbol=underline", f"--cluster={cluster}")
    first, empty, lost, extra, overall, *clusters = records
    assert first["type"] == "utterance" and first["id"] == "例_1"
    assert first["alignment"] == [
        {"ref": "A", "hyp": "A", "op": "cor"},
        {"ref": "B", "hyp": '"', "op": "sub"},
        {"ref": "语", "hyp": "语", "op": "cor"},
    ]
    assert empty["hypothesis_present"] and not lost["hypothesis_present"]
    assert lost["alignment"] == [{"ref": "D", "hyp": None, "op": "del"}]
    assert extra["alignment"] == [{"ref": None, "hyp": "_", "op": "ins"}]
    assert extra["error_rate_percent"] == 0.0
    assert overall == {
        "type": "overall", "all": 5, "cor": 2, "sub": 1, "del": 2, "ins": 1,
        "error_rate_percent": 80.0
    }
    assert [(r["source"], r["all"]) for r in clusters
            if r["name"] == "English"] == [("default", 4), ("custom", 2)]
    assert score_jsonl(script, tmp_path, "--mode=all", "--v=0") == [overall]


@pytest.mark.parametrize("script", ["compute-wer.py", "compute-cer.py"])
def test_jsonl_missing_hypotheses(script, tmp_path):
    (tmp_path / "ref").write_text("missing word\n", encoding="utf-8")
    (tmp_path / "hyp").write_text("", encoding="utf-8")
    summary, = score_jsonl(script, tmp_path)
    assert summary["type"] == "overall" and summary["all"] == 0
    with pytest.raises(subprocess.CalledProcessError) as error:
        score_jsonl(script, tmp_path, "--mode=strict")
    assert not error.value.output
