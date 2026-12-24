"""Audio I/O, resampling and windowing.

Reference semantics implemented here:
  * decode with libsndfile as float32 (torchaudio's soundfile backend did exactly this:
    SoundFile.read(frames, 'float32', always_2d=True)); the decoded length is the number of
    frames actually read, not the header estimate (matters for some FNJV mp3 files);
  * mono = mean over channels;
  * resample with torchaudio.functional.resample (default sinc_interp_hann, width 6, rolloff 0.99);
  * windows of int(3*sr) samples with hop int(1*sr), starts 0..n-w; a file shorter than one
    window is zero-padded to exactly one window; a trailing partial window is dropped.

We call soundfile directly instead of torchaudio.load so that no other torchaudio backend
(e.g. ffmpeg inside the container) can change decoded lengths.
"""

from __future__ import annotations

import os
import unicodedata
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

WINDOW_SECONDS = 3.0
HOP_SECONDS = 1.0


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", str(text))


# --------------------------------------------------------------------------------------
# NFC-safe file resolution
# --------------------------------------------------------------------------------------

_DIR_INDEX: Dict[str, Dict[str, str]] = {}


def dir_index(directory: Path) -> Dict[str, str]:
    """Map NFC(file name) -> real file name for one directory (cached per process)."""
    key = str(directory)
    if key not in _DIR_INDEX:
        index: Dict[str, str] = {}
        with os.scandir(directory) as it:
            for entry in it:
                norm = nfc(entry.name)
                if norm in index and index[norm] != entry.name:
                    raise RuntimeError(f"Two files normalise to the same NFC name in {directory}: {norm!r}")
                index[norm] = entry.name
        _DIR_INDEX[key] = index
    return _DIR_INDEX[key]


def resolve_in_dir(directory: Path, name: str) -> Path:
    """Resolve a metadata file name inside `directory`, comparing NFC forms; fail loudly."""
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"Audio directory does not exist: {directory}")
    real = dir_index(directory).get(nfc(name))
    if real is None:
        raise FileNotFoundError(f"Audio file not found (after NFC normalisation): {name!r} in {directory}")
    return directory / real


# --------------------------------------------------------------------------------------
# Decoding and resampling
# --------------------------------------------------------------------------------------

def read_audio(path: Path) -> Tuple[np.ndarray, int]:
    """Decode to float32 [n_frames, n_channels] with libsndfile. Split membership (audit.splits) is checked first."""
    import soundfile as sf
    from audit.splits import check_audio_path

    check_audio_path(path)

    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return data, int(sr)


def resample(mono, orig_sr: int, target_sr: int):
    """torchaudio.functional.resample with its defaults; identity when the rates match."""
    import torchaudio

    if int(orig_sr) == int(target_sr):
        return mono
    return torchaudio.functional.resample(mono, int(orig_sr), int(target_sr))


def load_mono(path: Path, target_sr: int):
    """Return (mono [1, n] float32 torch tensor, sample_rate) resampled to target_sr."""
    import torch

    data, sr = read_audio(path)
    wave = torch.from_numpy(data).t()                  # [channels, n] like channels_first
    mono = torch.mean(wave, dim=0, keepdim=True)
    if sr != int(target_sr):
        mono = resample(mono, sr, int(target_sr))
        sr = int(target_sr)
    return mono, sr


# --------------------------------------------------------------------------------------
# Windowing
# --------------------------------------------------------------------------------------

def window_params(sr: int, window_s: float = WINDOW_SECONDS, hop_s: float = HOP_SECONDS) -> Tuple[int, int]:
    return int(window_s * sr), int(hop_s * sr)


def window_starts(n_samples: int, sr: int, window_s: float = WINDOW_SECONDS,
                  hop_s: float = HOP_SECONDS) -> List[int]:
    """Start samples of all windows (reference split_into_windows)."""
    w, h = window_params(sr, window_s, hop_s)
    n_eff = max(int(n_samples), w)        # shorter files are padded to one window
    return list(range(0, n_eff - w + 1, h))


def window_times(n_samples: int, sr: int, window_s: float = WINDOW_SECONDS,
                 hop_s: float = HOP_SECONDS) -> Tuple[np.ndarray, np.ndarray]:
    """(starts, ends) in seconds as float32, computed as start/sr and (start+w)/sr."""
    w, _ = window_params(sr, window_s, hop_s)
    starts = window_starts(n_samples, sr, window_s, hop_s)
    s = np.asarray([st / sr for st in starts], dtype=np.float32)
    e = np.asarray([(st + w) / sr for st in starts], dtype=np.float32)
    return s, e


def birdnet_batch(mono, sr: int, window_s: float = WINDOW_SECONDS, hop_s: float = HOP_SECONDS):
    """Frame a mono [1, n] tensor into a float32 numpy batch [k, int(window_s*sr)] plus times."""
    import torch

    w, h = window_params(sr, window_s, hop_s)
    x = mono.reshape(-1)
    n = int(x.numel())
    if n < w:
        x = torch.nn.functional.pad(x, (0, w - n))
    frames = x.unfold(0, w, h)                          # [k, w] view
    batch = frames.contiguous().float().numpy().astype(np.float32, copy=False)
    starts, ends = window_times(n, sr, window_s, hop_s)
    if batch.shape[0] != starts.shape[0]:
        raise RuntimeError(f"Window count mismatch: frames={batch.shape[0]} starts={starts.shape[0]}")
    return batch, starts, ends
