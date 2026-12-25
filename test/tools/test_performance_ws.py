import asyncio
import runpy
import subprocess
from argparse import Namespace
from pathlib import Path

import pytest
import soundfile as sf


def test_score_from_other_directory(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[2] / "tools/websocket/performance-ws.py"
    main = runpy.run_path(str(script))["main"]

    async def recognize(data, ws_uri):
        return {"text": "이제", "time": 0.1}

    monkeypatch.setitem(main.__globals__, "ws_rec", recognize)
    monkeypatch.chdir(tmp_path)
    sf.write("audio.wav", [0.0] * 1600, 16000)
    Path("wav.scp").write_text("utt audio.wav\n")
    Path("ref").write_text("utt 이제\n", encoding="utf-8")
    args = Namespace(wav_scp="wav.scp", trans="ref", save_to="hyp",
                     num_concurrence=1, ws_uri="")
    asyncio.run(main(args))
    report = Path("hyp-test-1.cer.txt").read_text(encoding="utf-8")
    assert "Overall -> 0.00 % N=2 C=2 S=0 D=0 I=0" in report

    args.trans = "missing"
    with pytest.raises(subprocess.CalledProcessError):
        asyncio.run(main(args))
