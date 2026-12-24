import subprocess
import sys
from pathlib import Path


def test_zero_length_feature_does_not_stop_filtering(tmp_path):
    def row(key, frames, tokens):
        return (f"utt:{key}\tfeat:a.wav\tfeat_shape:{frames},80\ttext:a"
                f"\ttoken:a\ttokenid:1\ttoken_shape:{tokens},10\n")

    source = tmp_path / "format.data"
    output = tmp_path / "filtered.data"
    keep = [row("first", 10, 1), row("last", 2.5, 3)]
    source.write_text(keep[0] + row("empty", 0, 1) + row("silent", 0, 0)
                      + row("too_long", 20, 2) + row("ratio", 1, 10)
                      + keep[1])
    script = Path(__file__).resolve().parents[2] / "tools/remove_longshortdata.py"
    subprocess.run([
        sys.executable, str(script), "--data_file", str(source),
        "--output_data_file", str(output)
    ], check=True)
    assert output.read_text() == "".join(keep)
