"""Perch 2.0 embedding extractor on the standard 3 s / 1 s window grid.

Perch 2.0 = Kaggle google/bird-vocalization-classifier/tensorFlow2/perch_v2/2 (official jax2tf
SavedModel): input 5 s mono at 32 kHz, output 'embedding' [n, 1536].

To keep bags, labels, segment targets and every cache check identical to the BirdNET runs, the
window grid is the same: 3 s windows with 1 s hop, framed at 32 kHz (audio.birdnet_batch). Each 3 s
window is centred in a 5 s input with zeros on both sides (3 s snippets centred in 5 s). Caches use the standard NPZ format (<key>.birdnet_segments.npz,
the suffix names the format, not the model) in their own directories; rows are 1536-d.

The GPU SavedModel is called in microbatches of `microbatch` windows (2 in the AnuraSet runs, where
larger TF/XLA batches failed); a short last microbatch is padded by repeating its last row and the
padding rows are dropped.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Callable, Optional

import numpy as np

PERCH_SR = 32000
PERCH_INPUT_SECONDS = 5.0
PERCH_DIM = 1536
WINDOW_SAMPLES = 3 * PERCH_SR
INPUT_SAMPLES = int(PERCH_INPUT_SECONDS * PERCH_SR)


def sha256_tree(root: Path) -> str:
    """sha256 over (relative path, file sha256) of every file under `root`, sorted by path."""
    from .provenance import sha256_file

    root = Path(root)
    h = hashlib.sha256()
    for p in sorted(q for q in root.rglob("*") if q.is_file()):
        h.update(p.relative_to(root).as_posix().encode("utf-8"))
        h.update(b"\0")
        h.update(sha256_file(p).encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()


def center_pad(batch: np.ndarray, length: int = INPUT_SAMPLES) -> np.ndarray:
    """[n, w] -> [n, length], the w samples centred, zeros on both sides (left gets the floor)."""
    n, w = batch.shape
    if w > length:
        raise ValueError(f"window of {w} samples does not fit a {length}-sample input")
    pad = length - w
    return np.pad(batch, ((0, 0), (pad // 2, pad - pad // 2))).astype(np.float32, copy=False)


class PerchEmbedder:
    """Embedding output of the Perch 2.0 SavedModel for 3 s windows at 32 kHz."""

    sample_rate = PERCH_SR
    dim = PERCH_DIM

    def __init__(self, model_dir: Path, expected_sha256: Optional[str] = None, microbatch: int = 2,
                 call: Optional[Callable[[np.ndarray], np.ndarray]] = None) -> None:
        """`call` (tests only) replaces the SavedModel: float32 [m, INPUT_SAMPLES] -> [m, PERCH_DIM]."""
        self.microbatch = int(microbatch)
        if self.microbatch < 1:
            raise ValueError("microbatch must be >= 1")
        self.model_dir = Path(model_dir)
        if call is not None:
            self._call, self.backend, self.devices = call, "test-callable", []
            self.precision = None
            return
        if not (self.model_dir / "saved_model.pb").is_file():
            raise FileNotFoundError(f"Perch 2.0 SavedModel not found: {self.model_dir}")
        if expected_sha256:
            got = sha256_tree(self.model_dir)
            if got != expected_sha256:
                raise ValueError(f"Perch 2.0 model tree sha256 {got} != expected {expected_sha256}")
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        from audit import precision as _prec  # refuses to run without the float32 environment
        _prec.require_env("PerchEmbedder")
        import tensorflow as tf  # type: ignore

        _p32 = _prec.tf_fp32(tf, "PerchEmbedder")   # TF32 off BEFORE any device query / model load, checked
        gpus = tf.config.list_physical_devices("GPU")
        for g in gpus:  # several extract workers share one GPU
            tf.config.experimental.set_memory_growth(g, True)
        model = tf.saved_model.load(str(self.model_dir))
        sig = model.signatures["serving_default"]
        keys = list(sig.structured_input_signature[1])
        if len(keys) != 1:
            raise ValueError(f"Unexpected Perch 2.0 input signature: {keys}")
        self._model, key = model, keys[0]  # keep the model alive with its signature
        self._call = lambda x: sig(**{key: tf.constant(x)})["embedding"].numpy()
        self.backend = f"tensorflow {tf.__version__} tf32=off"
        self.devices = [g.name for g in gpus]
        self.precision = dict(_p32, gpus=_prec.tf_gpu_names(tf))
        _prec.tf_provenance_line(_p32, self.precision["gpus"])

    def _run(self, x: np.ndarray) -> np.ndarray:
        out = np.asarray(self._call(np.ascontiguousarray(x, dtype=np.float32)), dtype=np.float32)
        if out.shape != (x.shape[0], PERCH_DIM):
            raise RuntimeError(f"Unexpected Perch output shape {out.shape} for input {x.shape}")
        return out

    def embed(self, batch: np.ndarray) -> np.ndarray:
        batch = np.ascontiguousarray(batch, dtype=np.float32)
        if batch.ndim != 2 or batch.shape[1] != WINDOW_SAMPLES:
            raise ValueError(f"Perch batch must be [n, {WINDOW_SAMPLES}] (3 s at 32 kHz), got {batch.shape}")
        x = center_pad(batch)
        parts = []
        for i in range(0, len(x), self.microbatch):
            part = x[i:i + self.microbatch]
            valid = len(part)
            if valid < self.microbatch:
                part = np.concatenate([part, np.repeat(part[-1:], self.microbatch - valid, axis=0)], axis=0)
            parts.append(self._run(part)[:valid])
        if not parts:
            raise ValueError("Empty Perch batch")
        return np.concatenate(parts, axis=0)


# ======================================================================================
# Native 5-s input (rule: no model input is ever padded with zeros).
# The functions above (3 s centred in 5 s) are kept unchanged for the padded-input mode.
# ======================================================================================
NATIVE_GRID = "av2_make_grid_5s_v1"      # written into native cache / bank fingerprints
NATIVE_SHORT_RULE = "tile"                # audio shorter than 5 s: real audio repeated to 5 s (never zeros)


class NativeInputError(ValueError):
    """A native Perch input would need zero padding (or is malformed)."""


def native_grid(n_samples: int, sr: int = PERCH_SR) -> list:
    """5-s windows of a recording of n_samples at sr: the rule of windows.make_grid: non-overlapping [5k, 5k+5), plus one last window [D-5, D] when the tail is at
    least 5 - 0.05 s long; nothing ever extends past the file. Empty for audio shorter than ~5 s."""
    from .windows import TAIL_TOLERANCE_S, make_grid

    d = int(n_samples) / float(sr)
    if d < PERCH_INPUT_SECONDS - TAIL_TOLERANCE_S:
        return []
    return make_grid(d, PERCH_INPUT_SECONDS, TAIL_TOLERANCE_S)


def native_perch_batch(mono: np.ndarray, sr: int = PERCH_SR, short_rule: str = NATIVE_SHORT_RULE):
    """1-D waveform at 32 kHz -> (batch [n, 160000] float32, starts [n], ends [n] in s, info).

    Every row is a contiguous 5-s stretch of the real waveform (native_grid). A recording shorter than 5 s
    gets ONE row under `short_rule`: 'tile' = the waveform repeated end to end and cut to 5 s (real audio, no
    zeros; starts 0, ends = its true duration), 'skip' = NativeInputError. Raises NativeInputError for any
    window that would need padding."""
    x = np.ascontiguousarray(np.asarray(mono, dtype=np.float32).reshape(-1))
    if int(sr) != PERCH_SR:
        raise NativeInputError(f"native Perch input must be at {PERCH_SR} Hz, got {sr}")
    n, L = len(x), INPUT_SAMPLES
    if n == 0:
        raise NativeInputError("empty waveform")
    grid = native_grid(n, sr)
    info = {"grid": NATIVE_GRID, "n_samples": int(n), "seconds": n / sr, "tiled": False}
    if not grid:
        if short_rule != "tile":
            raise NativeInputError(f"audio of {n / sr:.3f} s is shorter than the native 5 s (rule {short_rule})")
        w = np.tile(x, -(-L // n))[:L]
        info.update(tiled=True, tile_repeats=float(L / n))
        return w[None, :], np.array([0.0], np.float32), np.array([n / sr], np.float32), info
    rows, starts, ends = [], [], []
    for s, e in grid:
        i = int(round(s * sr))
        if i + L > n:
            if i + L - n <= 2:          # rounding at the very end: move left by <= 2 samples, never pad
                i = n - L
            else:
                raise NativeInputError(f"window [{s}, {e}] does not fit {n} samples")
        rows.append(x[i:i + L])
        starts.append(i / sr)
        ends.append((i + L) / sr)
    batch = np.stack(rows).astype(np.float32, copy=False)
    assert batch.shape == (len(grid), L)
    return batch, np.asarray(starts, np.float32), np.asarray(ends, np.float32), info


def _embed_native(self, batch: np.ndarray) -> np.ndarray:
    """PerchEmbedder.embed_native: [n, 160000] float32 at 32 kHz, used AS IS (no centre padding)."""
    batch = np.ascontiguousarray(batch, dtype=np.float32)
    if batch.ndim != 2 or batch.shape[1] != INPUT_SAMPLES:
        raise NativeInputError(f"native Perch batch must be [n, {INPUT_SAMPLES}] (5 s at 32 kHz), got {batch.shape}")
    parts = []
    for i in range(0, len(batch), self.microbatch):
        part = batch[i:i + self.microbatch]
        valid = len(part)
        if valid < self.microbatch:     # repeat the last REAL row to fill the microbatch; dropped below
            part = np.concatenate([part, np.repeat(part[-1:], self.microbatch - valid, axis=0)], axis=0)
        parts.append(self._run(part)[:valid])
    if not parts:
        raise NativeInputError("Empty Perch batch")
    return np.concatenate(parts, axis=0)


PerchEmbedder.embed_native = _embed_native
PerchEmbedder.native_window_s = PERCH_INPUT_SECONDS
PerchEmbedder.frame_native = staticmethod(lambda mono, sr: native_perch_batch(mono, sr))

