"""Small shared helpers of the test run.

  pct(b, lo, hi)        percentile interval of the finite replicates (numpy default 'linear')
  write_once(p, data)   write a file whose content must never change; refuses a different content
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np

def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def finite(b) -> np.ndarray:
    b = np.asarray(b, np.float64).reshape(-1)
    return b[np.isfinite(b)]


def pct(b, lo: float, hi: float):
    v = finite(b)
    if v.size == 0:
        return [float("nan"), float("nan")]
    x = np.percentile(v, [lo, hi])
    return [float(x[0]), float(x[1])]


def write_once(path: Path, data: bytes, what: str) -> str:
    """Write `data` unless the file exists; an existing file must hold exactly `data`. Returns its sha256."""
    path = Path(path)
    if path.exists():
        old = path.read_bytes()
        if old != data:
            raise RuntimeError(f"{what}: {path} exists with a different content (sha256 {sha256_bytes(old)}); "
                               f"it is write-once")
        return sha256_bytes(old)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return sha256_bytes(data)
