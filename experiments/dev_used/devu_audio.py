"""Audio arms of experiment U1 ("is the archive-only band used?").

Every arm maps one recording to a mono float32 tensor [1, n] at the encoder's sample rate.

  direct   native -> encoder sr                       (pamwsl.audio.load_mono; arm `full`, target audio)
  filt     native -> via_sr (sharp resampler, see `resample_sharp`) -> AnuraSet snippet filter at the SAME
           normalised frequencies, zero phase -> encoder sr with pamwsl's default resampler, i.e. exactly
           the step the 22.05 kHz AnuraSet recordings take in this pipeline.  The AnuraSet filter (Canas et al. 2023) is a 5th-order
           Butterworth band-pass 1-10,000 Hz designed at 22,050 Hz and applied forward-backward
           (scipy sosfiltfilt). Running the same coefficients at via_sr scales every frequency by
           via_sr / 22050, so the cut-off is c = 10 kHz * via_sr / 22050:
             via_sr 22050 -> c = 10 kHz   (`bm10`: literally the AnuraSet snippet chain)
             via_sr 26460 -> c = 12 kHz   (`lp12`)
             via_sr 30870 -> c = 14 kHz   (`lp14`)
             via_sr 48000 -> c = 21.77 kHz (`null`: same code path and coefficients, but the cut-off
                              lies above everything BirdNET (mel <= 15 kHz) and Perch 2.0 (32 kHz
                              input) can see)
  plant    a base arm (bm10 for FNJV, direct for target audio) plus band-limited Gaussian noise in
           [f_lo, f_hi] at `level_db` relative to the RMS of the base signal in the reference band
           (1-10 kHz), continuous over the whole file. The noise realisation depends only on
           (plant seed, recording key, encoder sr), so the three levels share one realisation.

Channel handling is pamwsl's (mean over channels); no level normalisation in any arm.
"""

from __future__ import annotations

import zlib
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence, Tuple

import numpy as np

ANURASET_SR = 22050
CANAS_ORDER = 5
CANAS_BAND_HZ = (1.0, 10000.0)


def canas_sos() -> np.ndarray:
    """SOS of the AnuraSet snippet filter in normalised frequency (Nyquist = 1)."""
    from scipy.signal import butter

    nyq = ANURASET_SR / 2.0
    return butter(CANAS_ORDER, [CANAS_BAND_HZ[0] / nyq, CANAS_BAND_HZ[1] / nyq], btype="bandpass", output="sos")


SHARP_WIDTH = 256      # zero crossings of the windowed sinc (pamwsl / torchaudio default: 6)
SHARP_ROLLOFF = 0.99


def resample_sharp(mono, orig_sr: int, target_sr: int):
    """native -> via_sr with a long Hann-windowed sinc (flat to ~0.98 of the lower Nyquist). The default
    6-crossing kernel of pamwsl.audio.resample already loses 1.5 dB at 0.82 Nyquist (9 kHz at 22.05 kHz),
    which would be a second, uncontrolled band loss inside the AnuraSet pass band."""
    import torchaudio

    if int(orig_sr) == int(target_sr):
        return mono
    return torchaudio.functional.resample(mono, int(orig_sr), int(target_sr), lowpass_filter_width=SHARP_WIDTH,
                                          rolloff=SHARP_ROLLOFF)


def load_native_mono(path: Path):
    """(mono [1, n] float32 tensor at the file's own rate, rate): pamwsl decoding, mean over channels."""
    import torch

    from pamwsl.audio import read_audio

    data, sr = read_audio(path)
    return torch.mean(torch.from_numpy(data).t(), dim=0, keepdim=True), int(sr)


def cutoff_hz(via_sr: int) -> float:
    return CANAS_BAND_HZ[1] * float(via_sr) / ANURASET_SR


def zero_phase_canas(x: np.ndarray) -> np.ndarray:
    """Forward-backward AnuraSet filter on a 1-D signal sampled at the arm's via_sr."""
    from scipy.signal import sosfiltfilt

    return sosfiltfilt(canas_sos(), np.asarray(x, dtype=np.float64))


def band_power(x: np.ndarray, sr: int, lo: float, hi: float, nperseg: int = 4096) -> float:
    """Mean-square of x inside [lo, hi) Hz (Welch, Hann, 50 % overlap; density integrated over the band)."""
    from scipy.signal import welch

    x = np.asarray(x, dtype=np.float64).reshape(-1)
    n = min(int(nperseg), x.size)
    f, p = welch(x, fs=sr, window="hann", nperseg=n, noverlap=n // 2, detrend=False, scaling="density")
    m = (f >= lo) & (f < hi)
    if not m.any():
        return 0.0
    return float(p[m].sum() * (f[1] - f[0]))


def db(num: float, den: float) -> float:
    if num <= 0 or den <= 0:
        return float("-inf") if den > 0 else float("nan")
    return float(10.0 * np.log10(num / den))


def plant_seed(seed: int, key: str, sr: int) -> Sequence[int]:
    return [int(seed), zlib.crc32(str(key).encode("utf-8")), int(sr)]


def planted_noise(n: int, sr: int, band: Sequence[float], seed: Sequence[int], order: int = 8) -> np.ndarray:
    """Unit-RMS Gaussian noise limited to `band` (zero-phase Butterworth band-pass of `order`)."""
    from scipy.signal import butter, sosfiltfilt

    if band[1] >= sr / 2:
        raise ValueError(f"planted band {band} does not fit below Nyquist of {sr} Hz")
    rng = np.random.default_rng(list(seed))
    w = rng.standard_normal(int(n))
    sos = butter(int(order), [float(band[0]), float(band[1])], btype="bandpass", fs=sr, output="sos")
    y = sosfiltfilt(sos, w)
    rms = float(np.sqrt(np.mean(y * y)))
    if not np.isfinite(rms) or rms <= 0:
        raise ValueError("planted noise has no power")
    return y / rms


def add_plant(x: np.ndarray, sr: int, key: str, plant: Mapping[str, Any]) -> Tuple[np.ndarray, Dict[str, float]]:
    """x (1-D, at the encoder sr) + noise at plant['level_db'] re the reference-band RMS of x."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    ref = plant["ref_band_hz"]
    p_ref = band_power(x, sr, float(ref[0]), float(ref[1]))
    if not p_ref > 0:
        raise ValueError(f"{key}: no power in the reference band {ref}")
    noise = planted_noise(x.size, sr, plant["band_hz"], plant_seed(int(plant["seed"]), key, sr),
                          order=int(plant.get("order", 8)))
    gain = float(np.sqrt(p_ref) * 10.0 ** (float(plant["level_db"]) / 20.0))
    return x + gain * noise, {"ref_rms": float(np.sqrt(p_ref)), "noise_rms": gain}


def arm_audio(audio_path: Path, key: str, sr: int, arm: Mapping[str, Any]):
    """(mono float32 torch tensor [1, n] at `sr`, stats dict) for one recording and one arm spec.

    arm: {'kind': 'direct'} | {'kind': 'filt', 'via_sr': int}
         | {'kind': 'plant', 'base': <arm spec>, 'plant': {band_hz, ref_band_hz, level_db, seed[, order]}}
    stats: realised band levels of the returned signal (dB re the reference band 1-10 kHz).
    """
    import torch

    from pamwsl.audio import load_mono, resample

    kind = arm["kind"]
    stats: Dict[str, Any] = {}
    if kind == "direct":
        mono, _ = load_mono(audio_path, int(sr))
    elif kind == "filt":
        via_sr = int(arm["via_sr"])
        native, native_sr = load_native_mono(audio_path)
        via = resample_sharp(native, native_sr, via_sr)
        del native
        y = zero_phase_canas(via.reshape(-1).numpy())
        mono = resample(torch.from_numpy(y.astype(np.float32)).reshape(1, -1), via_sr, int(sr))
    elif kind == "rt":
        # round trip through via_sr with the pamwsl default resampler (native-input `bl22`)
        via_sr = int(arm["via_sr"])
        via, _ = load_mono(audio_path, via_sr)
        mono = resample(via, via_sr, int(sr))
        del via
    elif kind == "plant":
        base, _ = arm_audio(audio_path, key, sr, arm["base"])
        y, pstats = add_plant(base.reshape(-1).numpy(), int(sr), key, arm["plant"])
        stats.update(pstats)
        mono = torch.from_numpy(y.astype(np.float32)).reshape(1, -1)
    else:
        raise ValueError(f"unknown arm kind {kind}")
    if not bool(torch.isfinite(mono).all()):
        raise ValueError(f"{key}: non-finite samples after arm {kind}")
    stats.update(level_stats(mono.reshape(-1).numpy(), int(sr), arm.get("measure") or {}))
    return mono.to(torch.float32), stats


def level_stats(x: np.ndarray, sr: int, measure: Mapping[str, Any]) -> Dict[str, float]:
    """Band levels in dB re the reference band; `measure`: {'ref_band_hz': [lo, hi], 'bands': {name: [lo, hi]}}."""
    if not measure:
        return {}
    ref = measure["ref_band_hz"]
    p_ref = band_power(x, sr, float(ref[0]), float(ref[1]))
    out = {"n_samples": int(np.asarray(x).size), "ref_power": p_ref}
    for name, (lo, hi) in measure["bands"].items():
        hi = min(float(hi), sr / 2.0)
        out[f"{name}_db"] = db(band_power(x, sr, float(lo), hi), p_ref)
    return out
