import json
import subprocess
import sys
from pathlib import Path


def test_make_raw_list_preserves_spaces_in_wav_path(tmp_path):
    script = Path(__file__).resolve().parents[2] / "tools/make_raw_list.py"
    wav_scp = tmp_path / "wav.scp"
    text = tmp_path / "text"
    output = tmp_path / "data.list"
    wav = "ko dev/sample  1.wav"
    wav_scp.write_text(f"utt\t{wav}\n", encoding="utf-8")
    text.write_text("utt 봄 눈\n", encoding="utf-8")

    subprocess.run(
        [sys.executable, str(script), str(wav_scp), str(text), str(output)],
        check=True,
    )

    assert json.loads(output.read_text(encoding="utf-8")) == {
        "key": "utt",
        "wav": wav,
        "txt": "봄 눈",
    }
