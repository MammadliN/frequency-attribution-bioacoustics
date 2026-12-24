"""Native-input Perch 2.0 (`perch2n`; design choice: every model gets its native input).

Wraps the native path in pamwsl/perch.py:
  native_perch_batch(mono 1-D float32 @ 32 kHz, sr, short_rule) -> (batch [n, 160000], starts, ends, info)
  PerchEmbedder.embed_native(batch) -> [n, 1536]
Grid: pamwsl.windows.make_grid(D, 5.0, tail tol 0.05) - non-overlapping 5 s windows plus a last [D-5, D] window when
the tail is >= 4.95 s; audio shorter than 5 s gets ONE row under short_rule "tile" (real waveform repeated,
never zeros; the row keeps its true end time).

The pamwsl segment check (`birdnet.validate_segments`) encodes the 3 s / 1 s-hop grid. Native caches are checked
with `validate_native` instead, and `use_native_validation()` swaps the check that `pamwsl.bags.build_bag` uses
- in this process only, without changing any pamwsl file - so that bags can be built from native caches.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

SHORT_RULE = "tile"
WINDOW_S = 5.0


def perch_native(embedder, mono, sr: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """native_fn for devu_work.embed_task: (emb [W, 1536], starts [W], ends [W], info)."""
    from pamwsl.perch import native_perch_batch

    x = mono.reshape(-1).numpy() if hasattr(mono, "numpy") else np.asarray(mono).reshape(-1)
    batch, starts, ends, info = native_perch_batch(np.asarray(x, np.float32), int(sr), short_rule=SHORT_RULE)
    emb = embedder.embed_native(batch)
    return emb, starts, ends, info


def validate_native(embeddings: np.ndarray, starts: np.ndarray, ends: np.ndarray,
                    expected_rows: Optional[int] = None, dim: int = 1536, where: str = "", **_) -> None:
    """Raise ValueError unless the arrays look like a native 5 s Perch cache."""
    if embeddings.ndim != 2 or embeddings.shape[1] != dim:
        raise ValueError(f"{where}: embeddings shape {embeddings.shape}, expected [n, {dim}]")
    n = embeddings.shape[0]
    if n == 0:
        raise ValueError(f"{where}: no segments")
    starts = np.asarray(starts, np.float64)
    ends = np.asarray(ends, np.float64)
    if starts.shape != (n,) or ends.shape != (n,):
        raise ValueError(f"{where}: starts/ends shapes {starts.shape}/{ends.shape} for {n} rows")
    if not np.all(np.isfinite(embeddings)):
        raise ValueError(f"{where}: non-finite embedding values")
    if np.any(starts < -1e-6) or np.any(np.diff(starts) <= 0):
        raise ValueError(f"{where}: starts not increasing from >= 0")
    width = ends - starts
    if n == 1:
        if not (0 < width[0] <= WINDOW_S + 1e-3):
            raise ValueError(f"{where}: single row of width {width[0]}")
    elif not np.allclose(width, WINDOW_S, atol=1e-3):
        raise ValueError(f"{where}: ends - starts != {WINDOW_S}")
    if expected_rows is not None and n != int(expected_rows):
        raise ValueError(f"{where}: {n} rows, expected {expected_rows}")


def use_native_validation() -> None:
    """Make pamwsl.bags.build_bag accept native caches (this process only)."""
    import pamwsl.bags as bags

    bags.validate_segments = validate_native
