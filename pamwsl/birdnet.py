"""BirdNET V2.4 FP32 TFLite embedding extractor and the NPZ cache format.

Reference extraction (as in the BirdNET-Analyzer model code):
  * audio -> mono -> torchaudio resample to 48 kHz;
  * 3 s windows with 1 s hop (144000 samples), the whole file as ONE batch;
  * tf.lite.Interpreter(num_threads=1, BUILTIN_WITHOUT_DEFAULT_DELEGATES), CPU only;
  * embedding = tensor at (classification output index - 1), 1024-d;
  * cache file <stem>.birdnet_segments.npz with float32 embeddings / starts / ends (np.savez,
    uncompressed).

The extraction helpers below take any embedder with `sample_rate`, `dim` and `embed(batch)`:
BirdNetEmbedder here, or perch.PerchEmbedder (same window grid and NPZ format, 32 kHz, 1536-d).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .audio import nfc

NPZ_SUFFIX = ".birdnet_segments.npz"
EMBED_DIM = 1024
BIRDNET_SR = 48000


def npz_name(key: str) -> str:
    return f"{key}{NPZ_SUFFIX}"


def key_from_npz(path: Path) -> str:
    name = Path(path).name
    if not name.endswith(NPZ_SUFFIX):
        raise ValueError(f"Not a BirdNET segment cache file: {path}")
    return nfc(name[: -len(NPZ_SUFFIX)])


# --------------------------------------------------------------------------------------
# NPZ I/O
# --------------------------------------------------------------------------------------

def save_npz(path: Path, embeddings: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> None:
    """np.savez (uncompressed) to a temp file, then atomic rename."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "wb") as fh:  # a file handle keeps np.savez from appending '.npz'
        np.savez(fh, embeddings=np.asarray(embeddings, dtype=np.float32),
                 starts=np.asarray(starts, dtype=np.float32), ends=np.asarray(ends, dtype=np.float32))
    os.replace(tmp, path)


def load_npz(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path) as data:
        return data["embeddings"], data["starts"], data["ends"]


def validate_segments(embeddings: np.ndarray, starts: np.ndarray, ends: np.ndarray,
                      expected_rows: Optional[int] = None, hop_s: float = 1.0,
                      window_s: float = 3.0, dim: int = EMBED_DIM, where: str = "") -> None:
    """Raise ValueError unless the arrays look like a segment cache."""
    if embeddings.ndim != 2 or embeddings.shape[1] != dim:
        raise ValueError(f"{where}: embeddings shape {embeddings.shape}, expected [n, {dim}]")
    n = embeddings.shape[0]
    if n == 0:
        raise ValueError(f"{where}: no segments")
    if starts.shape != (n,) or ends.shape != (n,):
        raise ValueError(f"{where}: starts/ends shapes {starts.shape}/{ends.shape} for {n} rows")
    if not np.all(np.isfinite(embeddings)):
        raise ValueError(f"{where}: non-finite embedding values")
    if not np.allclose(starts, np.arange(n, dtype=np.float64) * hop_s, atol=1e-4):
        raise ValueError(f"{where}: starts are not 0, {hop_s}, 2*{hop_s}, ...")
    if not np.allclose(ends - starts, window_s, atol=1e-4):
        raise ValueError(f"{where}: ends - starts != {window_s}")
    if expected_rows is not None and n != int(expected_rows):
        raise ValueError(f"{where}: {n} rows, expected {expected_rows}")


def validate_native_segments(embeddings: np.ndarray, starts: np.ndarray, ends: np.ndarray, window_s: float,
                             dim: int, expected_rows: Optional[int] = None, where: str = "") -> None:
    """Native-input caches: windows of `window_s` seconds that never extend past the audio; the
    grid is the encoder's (Perch: windows.make_grid, 5 s non-overlapping + tail window).
    A single row may be shorter (ends < window_s: audio shorter than one window, tiled with real audio)."""
    if embeddings.ndim != 2 or embeddings.shape[1] != dim:
        raise ValueError(f"{where}: embeddings shape {embeddings.shape}, expected [n, {dim}]")
    n = embeddings.shape[0]
    if n == 0 or starts.shape != (n,) or ends.shape != (n,):
        raise ValueError(f"{where}: {n} rows, starts/ends {starts.shape}/{ends.shape}")
    if not np.all(np.isfinite(embeddings)):
        raise ValueError(f"{where}: non-finite embedding values")
    if np.any(starts < -1e-4) or np.any(np.diff(starts) < -1e-6) or np.any(ends <= starts):
        raise ValueError(f"{where}: starts/ends not ordered")
    length = ends - starts
    if not (np.allclose(length, window_s, atol=1e-3) or (n == 1 and length[0] < window_s + 1e-3)):
        raise ValueError(f"{where}: window lengths {length[:3]} != {window_s}")
    if expected_rows is not None and n != int(expected_rows):
        raise ValueError(f"{where}: {n} rows, expected {expected_rows}")


class EmbeddingStore:
    """Read-only lookup of <key>.birdnet_segments.npz over several directories (first hit wins).

    Keys are NFC-normalised file stems, so cache files written on another OS with a different
    Unicode normal form still resolve.
    """

    def __init__(self, dirs: Sequence[Path], name: str = "") -> None:
        self.dirs = [Path(d) for d in dirs]
        self.name = name
        self._index: Dict[str, Path] = {}
        self.refresh()

    def refresh(self) -> None:
        index: Dict[str, Path] = {}
        for d in self.dirs:
            if not d.is_dir():
                continue
            with os.scandir(d) as it:
                for entry in it:
                    if not entry.name.endswith(NPZ_SUFFIX) or not entry.is_file():
                        continue
                    key = key_from_npz(Path(entry.name))
                    index.setdefault(key, Path(entry.path))
        self._index = index

    def __len__(self) -> int:
        return len(self._index)

    def has(self, key: str) -> bool:
        return nfc(key) in self._index

    def path_for(self, key: str) -> Optional[Path]:
        return self._index.get(nfc(key))

    def require(self, key: str) -> Path:
        p = self.path_for(key)
        if p is None:
            raise FileNotFoundError(f"No BirdNET cache entry for '{key}' in store '{self.name}' {self.dirs}")
        return p

    def load(self, key: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return load_npz(self.require(key))

    def keys(self) -> List[str]:
        return sorted(self._index)


# --------------------------------------------------------------------------------------
# TFLite embedder
# --------------------------------------------------------------------------------------

class BirdNetEmbedder:
    """Embedding-layer output of BirdNET_GLOBAL_6K_V2.4_Model_FP32.tflite."""

    sample_rate = BIRDNET_SR
    dim = EMBED_DIM

    def __init__(self, model_path: Path, num_threads: int = 1,
                 expected_sha256: Optional[str] = None, max_batch: Optional[int] = None) -> None:
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"BirdNET model not found: {model_path}")
        if "mdata" in model_path.name.lower():
            raise ValueError("The MData (location) model is not an embedding model")
        if expected_sha256:
            from .provenance import sha256_file

            got = sha256_file(model_path)
            if got != expected_sha256:
                raise ValueError(f"BirdNET model sha256 {got} != expected {expected_sha256}")
        # Same as birdnet_analyzer.model: hide GPUs from TF in this process (TFLite is CPU-only).
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        try:  # birdnet_analyzer prefers tflite_runtime when installed.
            import tflite_runtime.interpreter as tflite  # type: ignore
            self.backend = "tflite_runtime"
        except ModuleNotFoundError:
            from tensorflow import lite as tflite  # type: ignore
            self.backend = "tensorflow.lite"
        self._interp = tflite.Interpreter(
            model_path=str(model_path),
            num_threads=int(num_threads),
            experimental_op_resolver_type=tflite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
        )
        self._interp.allocate_tensors()
        self._input_index = self._interp.get_input_details()[0]["index"]
        self._output_index = self._interp.get_output_details()[0]["index"] - 1  # embedding layer
        self.model_path = model_path
        self.max_batch = int(max_batch) if max_batch else None

    def _run(self, batch: np.ndarray) -> np.ndarray:
        self._interp.resize_tensor_input(self._input_index, [len(batch), *batch[0].shape])
        self._interp.allocate_tensors()
        self._interp.set_tensor(self._input_index, batch)
        self._interp.invoke()
        return np.array(self._interp.get_tensor(self._output_index), dtype=np.float32)

    def embed(self, batch: np.ndarray) -> np.ndarray:
        batch = np.ascontiguousarray(batch, dtype=np.float32)
        if batch.ndim != 2 or batch.shape[1] != int(3 * BIRDNET_SR):
            raise ValueError(f"BirdNET batch must be [n, {int(3 * BIRDNET_SR)}], got {batch.shape}")
        if not self.max_batch or len(batch) <= self.max_batch:
            out = self._run(batch)  # one batch per file
        else:
            out = np.concatenate([self._run(batch[i:i + self.max_batch])
                                  for i in range(0, len(batch), self.max_batch)], axis=0)
        if out.shape != (len(batch), EMBED_DIM):
            raise RuntimeError(f"Unexpected BirdNET output shape {out.shape} for batch {batch.shape}")
        return out


# --------------------------------------------------------------------------------------
# Process-pool helpers (one embedder per worker process)
# --------------------------------------------------------------------------------------

_WORKER_EMBEDDER: Optional[Any] = None


def init_extract_worker(model_path: str, sha256: Optional[str], num_threads: int,
                        max_batch: Optional[int], encoder: str = "birdnet", microbatch: int = 2) -> None:
    """encoder 'birdnet' (TFLite file), 'perch2' or 'perch2_native' (SavedModel directory, perch.PerchEmbedder)."""
    global _WORKER_EMBEDDER
    if encoder == "perch2":
        from .perch import PerchEmbedder

        _WORKER_EMBEDDER = PerchEmbedder(Path(model_path), expected_sha256=sha256, microbatch=microbatch)
    elif encoder == "perch2_native":    # native 5-s Perch input (perch.native_perch_batch)
        from .perch import PerchEmbedder

        _WORKER_EMBEDDER = PerchEmbedder(Path(model_path), expected_sha256=sha256, microbatch=microbatch)
    elif encoder == "birdnet":
        _WORKER_EMBEDDER = BirdNetEmbedder(Path(model_path), num_threads=num_threads,
                                           expected_sha256=sha256, max_batch=max_batch)
    else:
        raise ValueError(f"unknown encoder {encoder}")


def compare_embeddings(a: np.ndarray, b: np.ndarray) -> Dict[str, Any]:
    """Row count equality, max |delta| and mean / min cosine similarity between two caches."""
    out: Dict[str, Any] = {"rows_a": int(a.shape[0]), "rows_b": int(b.shape[0]),
                           "rows_equal": a.shape == b.shape}
    if a.shape != b.shape:
        return out
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    num = np.sum(a64 * b64, axis=1)
    den = np.linalg.norm(a64, axis=1) * np.linalg.norm(b64, axis=1) + 1e-12
    cos = num / den
    out.update({
        "max_abs_diff": float(np.max(np.abs(a64 - b64))),
        "mean_cosine": float(np.mean(cos)),
        "min_cosine": float(np.min(cos)),
    })
    return out

