import numpy as np
import pytest

from wenet.utils.cmvn import load_cmvn


def test_load_kaldi_text_cmvn(tmp_path):
    # compute-cmvn-stats --binary=false: [ sum.. count / sumsq.. 0 ]
    path = tmp_path / "global_cmvn"
    path.write_text("[ 2 4 10\n 6 20 0 ]\n")
    mean, istd = load_cmvn(str(path), is_json=False)
    # count=10, mean=[0.2, 0.4], var=[0.6-0.04, 2.0-0.16]
    np.testing.assert_allclose(mean, [0.2, 0.4])
    np.testing.assert_allclose(istd, [1 / np.sqrt(0.56), 1 / np.sqrt(1.84)])


@pytest.mark.parametrize("payload", [
    b"\x00BDM \x04\x02\x00\x00\x00" + b"\x00" * 16,
    b"\x00BDM \x04\x02\x00\x00\x00" + bytes([0x81, 0x8d, 0xfe, 0xff]) * 8,
])
def test_load_kaldi_binary_cmvn_exits_with_hint(tmp_path, payload):
    # compute-cmvn-stats writes binary by default; the file starts with
    # b"\0B" and its float payload is not valid text
    path = tmp_path / "global_cmvn"
    path.write_bytes(payload)
    with pytest.raises(SystemExit) as exc:
        load_cmvn(str(path), is_json=False)
    assert exc.value.code == 1
