"""Audio I/O that does not depend on torchaudio's I/O backends.

torchaudio 2.9 removed torchaudio.info and the sox effects, and routes
torchaudio.load/save through TorchCodec. soundfile (libsndfile) reads and
writes wav, flac, ogg/opus and mp3; other formats fall back to
torchaudio.load.
"""

import io
import os
from decimal import Decimal
from typing import Optional

import soundfile as sf
import torch
import torchaudio


def time_to_sample(seconds: float, sample_rate: int) -> int:
    """Truncate fractional samples without losing exact decimal boundaries.

    For example, the timestamp 0.009 at 24 kHz denotes sample 216, but
    multiplying the binary float gives 215.99999999999997.
    """
    return int(Decimal(str(seconds)) * sample_rate)


def load_audio(file, frame_offset: int = 0, num_frames: int = -1):
    """Like torchaudio.load with its defaults: returns a float32 waveform
    of shape (channels, frames), scaled to [-1, 1], and the sample rate.
    For wav the samples are the ones torchaudio.load returns. Opus is
    decoded at the rate it was encoded from, where torchaudio's FFmpeg and
    sox backends decoded it at 48 kHz.

    Args:
        file: path or file-like object
        frame_offset: number of frames to skip
        num_frames: number of frames to read, -1 for all
    """
    pos = file.tell() if isinstance(file, io.IOBase) else None
    try:
        data, sample_rate = sf.read(file,
                                    frames=num_frames,
                                    start=frame_offset,
                                    dtype='float32',
                                    always_2d=True)
    except RuntimeError:  # soundfile.LibsndfileError
        if pos is not None:
            file.seek(pos)
        return torchaudio.load(file,
                               frame_offset=frame_offset,
                               num_frames=num_frames)
    return torch.from_numpy(data.T.copy()), sample_rate


def audio_sample_rate(file) -> int:
    """Sample rate of an audio file, leaving a file-like object where it
    was."""
    pos = file.tell() if isinstance(file, io.IOBase) else None
    try:
        return sf.info(file).samplerate
    except RuntimeError:  # soundfile.LibsndfileError
        if pos is not None:
            file.seek(pos)
        return load_audio(file)[1]
    finally:
        if pos is not None:
            file.seek(pos)


def save_audio(file, waveform: torch.Tensor, sample_rate: int,
               format: Optional[str] = None):
    """Write a (channels, frames) waveform. Without format, soundfile takes
    it from the file name (a file object needs one). wav is 16-bit PCM for
    an int16 tensor and 32-bit float otherwise (torchaudio.save's
    defaults); other formats use soundfile's default subtype."""
    if format is None and isinstance(file, (str, os.PathLike)):
        ext = os.path.splitext(os.fspath(file))[1]
    else:
        ext = format or ''
    subtype = None
    if ext.lstrip('.').lower() == 'wav':
        subtype = 'PCM_16' if waveform.dtype == torch.int16 else 'FLOAT'
    data = waveform.detach().cpu()
    if data.is_floating_point():
        data = data.float()
    sf.write(file, data.numpy().T, sample_rate, format=format,
             subtype=subtype)
