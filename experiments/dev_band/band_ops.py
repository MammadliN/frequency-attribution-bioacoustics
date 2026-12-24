"""Band operations and attribution maths for the band-use XAI check. Pure numpy, no model.

Bands are soft (raised-cosine ramps) and the Shapley bands form a partition of unity, so keeping every band returns
the original signal exactly. All operations act on the rFFT of the whole recording at the encoder sample rate.
"""

from __future__ import annotations

import hashlib
import itertools
import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

RAMP_HZ = 100.0


def _up(f: np.ndarray, edge: float, ramp: float = RAMP_HZ) -> np.ndarray:
    """0 below edge - ramp/2, 1 above edge + ramp/2, raised cosine in between (edge <= 0: all ones)."""
    if edge <= 0:
        return np.ones_like(f)
    t = np.clip((f - (edge - ramp / 2)) / ramp, 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * t)


def band_weight(f: np.ndarray, lo: float, hi: float, nyq: float, ramp: float = RAMP_HZ) -> np.ndarray:
    """Soft indicator of [lo, hi); hi >= nyq means 'up to Nyquist' (no upper ramp)."""
    w = _up(f, lo, ramp)
    if hi < nyq:
        w = w * (1.0 - _up(f, hi, ramp))
    return w


def partition_weights(f: np.ndarray, edges: Sequence[float], nyq: float, ramp: float = RAMP_HZ) -> np.ndarray:
    """[K, F] weights of the bands between consecutive edges (edges[0] = 0, last band to Nyquist); sum = 1."""
    inner = list(edges[1:])
    ups = [_up(f, e, ramp) for e in inner]
    K = len(edges)
    W = np.empty((K, f.size))
    for k in range(K):
        lo = ups[k - 1] if k > 0 else np.ones_like(f)
        hi = ups[k] if k < K - 1 else np.zeros_like(f)
        W[k] = lo - hi
    return W


def seed_of(*parts: str) -> int:
    return int.from_bytes(hashlib.sha256("|".join(parts).encode()).digest()[:8], "little")


def random_phase(n: int, seed: int) -> np.ndarray:
    return np.exp(1j * np.random.default_rng(seed).uniform(0, 2 * np.pi, n))


def ref_power(X: np.ndarray, f: np.ndarray, lo: float = 1000.0, hi: float = 10000.0) -> float:
    m = (f >= lo) & (f < hi)
    return float(np.sum(np.abs(X[m]) ** 2))


def fit_length(d: np.ndarray, n: int) -> np.ndarray:
    """Tile or crop a donor to n samples."""
    d = np.asarray(d, np.float64).reshape(-1)
    if d.size == 0:
        raise ValueError("empty donor")
    return np.resize(d, n) if d.size != n else d


def apply_op(X: np.ndarray, w: np.ndarray, op: str, seed: Optional[int] = None,
             D: Optional[np.ndarray] = None, gain: float = 1.0) -> np.ndarray:
    """X, D: rFFT of recipient / length-matched donor; w: soft band weight. Returns the new spectrum.
    zero: remove the band; road: band keeps its magnitude, random phase; tp: band := gain * donor band;
    tp_pr: band := gain * |donor band| with random phase."""
    keep = X * (1.0 - w)
    if op == "zero":
        return keep
    if op == "road":
        return keep + w * np.abs(X) * random_phase(X.size, seed)
    if op == "tp":
        return keep + w * gain * D
    if op == "tp_pr":
        return keep + w * gain * np.abs(D) * random_phase(X.size, seed)
    raise ValueError(op)


# --------------------------------------------------------------------------------------------------------------
# attribution over K players from a full coalition table v[mask] (bit k set = band k kept)
# --------------------------------------------------------------------------------------------------------------

def shapley_from_table(v: np.ndarray) -> np.ndarray:
    """v: [2^K, ...] -> exact Shapley values [K, ...]."""
    n = v.shape[0]
    K = int(round(math.log2(n)))
    if 2 ** K != n:
        raise ValueError("table length must be 2^K")
    phi = np.zeros((K,) + v.shape[1:])
    for k in range(K):
        for m in range(n):
            if m >> k & 1:
                continue
            s = bin(m).count("1")
            wgt = math.factorial(s) * math.factorial(K - s - 1) / math.factorial(K)
            phi[k] += wgt * (v[m | (1 << k)] - v[m])
    return phi


def banzhaf_from_table(v: np.ndarray) -> np.ndarray:
    """Banzhaf value = RISE importance with uniform p = 0.5 masks: E[v | k kept] - E[v | k removed]."""
    n = v.shape[0]
    K = int(round(math.log2(n)))
    out = np.zeros((K,) + v.shape[1:])
    for k in range(K):
        on = [m for m in range(n) if m >> k & 1]
        off = [m for m in range(n) if not m >> k & 1]
        out[k] = v[on].mean(0) - v[off].mean(0)
    return out


def deletion_curve(v: np.ndarray, order: Sequence[int]) -> np.ndarray:
    """Values after removing bands one by one in `order`, starting from all kept: [K+1, ...]."""
    K = len(order)
    m = 2 ** K - 1
    out = [v[m]]
    for k in order:
        m &= ~(1 << k)
        out.append(v[m])
    return np.stack(out)


def insertion_curve(v: np.ndarray, order: Sequence[int]) -> np.ndarray:
    m = 0
    out = [v[0]]
    for k in order:
        m |= 1 << k
        out.append(v[m])
    return np.stack(out)


def curve_auc(c: np.ndarray) -> np.ndarray:
    """Trapezoid area on a unit x axis, curve [K+1, ...]."""
    K = c.shape[0] - 1
    return (c[0] / 2 + c[1:-1].sum(0) + c[-1] / 2) / K


def all_orders(K: int) -> List[Tuple[int, ...]]:
    return list(itertools.permutations(range(K)))


def expand_cfg(obj, paths=None):
    """Resolve ${...} references in the strings of a parsed config (pamwsl.paths.expand_config_path: a paths-profile
    key such as ${data_root}, ${audit_root} = the audit runs root of this host, or an environment variable).
    Strings without ${ are returned unchanged; the same rule as rev_lib.expand_cfg."""
    def has_ref(x) -> bool:
        if isinstance(x, dict):
            return any(has_ref(v) for v in x.values())
        if isinstance(x, list):
            return any(has_ref(v) for v in x)
        return isinstance(x, str) and "${" in x

    if not has_ref(obj):
        return obj
    from pamwsl.paths import expand_config_path, load_paths

    paths = load_paths(None) if paths is None else paths

    def walk(x):
        if isinstance(x, dict):
            return {k: walk(v) for k, v in x.items()}
        if isinstance(x, list):
            return [walk(v) for v in x]
        if isinstance(x, str) and "${" in x:
            return expand_config_path(x, paths).as_posix()
        return x

    return walk(obj)
