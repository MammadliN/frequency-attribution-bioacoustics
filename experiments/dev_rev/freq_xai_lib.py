"""Pure logic of the frequency-domain XAI (FreqRISE-style masking, band-gain IG / gradient x input,
spectrogram IG, LRP-epsilon). No files, no pool, no model weights. Tested by selfcheck_freqxai.py on toy models.

Band layout, masks and estimators are numpy only. The LRP code and the torch / JAX gradient helpers import their
framework lazily, so numpy-only callers (ANALYZE, selfcheck parts) need neither.

Soft bands come from experiments/dev_band/band_ops.py (imported, never modified): raised-cosine ramps of
band_ops.RAMP_HZ (100 Hz) centred on every inner edge, weights that sum to one (partition of unity).
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

import band_ops as B  # dev_band, imported unchanged

H_LO_HZ = 10000.0


# --------------------------------------------------------------------------------------------------------------
# band layout
# --------------------------------------------------------------------------------------------------------------

def make_edges(nyq: float, width_hz: float, common_top_hz: float) -> np.ndarray:
    """Lower band edges [0, w, 2w, ..., common_top]; the last band runs from common_top to Nyquist.

    With w = 500 Hz and common_top = 15.5 kHz this gives K = 32 bands for every model: 31 identical 500 Hz bands
    from 0 to 15.5 kHz and a last band 15.5 kHz - Nyquist (16 kHz for 32 kHz input, 24 kHz for BirdNET)."""
    if not (0 < width_hz and 0 < common_top_hz < nyq):
        raise ValueError(f"bad layout: width {width_hz}, top {common_top_hz}, nyquist {nyq}")
    n = common_top_hz / width_hz
    if abs(n - round(n)) > 1e-9:
        raise ValueError("common_top_hz must be a multiple of width_hz")
    return np.arange(0, int(round(n)) + 1, dtype=np.float64) * float(width_hz)


def band_table(edges: Sequence[float], nyq: float) -> List[Tuple[float, float]]:
    e = list(map(float, edges))
    return [(e[k], e[k + 1] if k + 1 < len(e) else float(nyq)) for k in range(len(e))]


def check_layout(edges: Sequence[float], nyq: float, must_edges: Sequence[float], ramp: float = B.RAMP_HZ,
                 expected_k: Optional[int] = None) -> Dict[str, Any]:
    """Raise unless every must-edge is a band edge (or Nyquist), the ramps do not overlap and nothing exceeds
    Nyquist. Returns the band index sets H (lo >= 10 kHz), plant (inside the planted band) and b10_11."""
    edges = np.asarray(edges, np.float64)
    if edges[0] != 0 or np.any(np.diff(edges) <= 0):
        raise ValueError("edges must start at 0 and increase")
    bands = band_table(edges, nyq)
    if expected_k is not None and len(bands) != int(expected_k):
        raise ValueError(f"{len(bands)} bands, expected {expected_k}")
    widths = np.array([hi - lo for lo, hi in bands])
    if np.any(widths <= ramp):
        raise ValueError(f"a band is not wider than the ramp ({ramp} Hz): {widths.min()}")
    if edges[-1] + ramp / 2 >= nyq:
        raise ValueError("last inner ramp reaches Nyquist")
    allowed = set(np.round(edges, 6).tolist()) | {round(float(nyq), 6)}
    for e in must_edges:
        if round(float(e), 6) not in allowed:
            raise ValueError(f"required edge {e} Hz is not a band edge")
    out = {"K": len(bands), "bands_hz": bands,
           "H": [k for k, (lo, _) in enumerate(bands) if lo >= H_LO_HZ - 1e-9]}
    return out


def index_sets(bands: Sequence[Tuple[float, float]], groups: Mapping[str, Sequence[float]]) -> Dict[str, List[int]]:
    """{name: [lo, hi]} -> band indices whose [lo_k, hi_k) lies inside [lo, hi] (hi = None or >= nyq: to Nyquist)."""
    out = {}
    for name, (lo, hi) in groups.items():
        hi = float("inf") if hi is None else float(hi)
        idx = [k for k, (a, b) in enumerate(bands) if a >= float(lo) - 1e-9 and b <= hi + 1e-9]
        if not idx:
            raise ValueError(f"band group {name} [{lo}, {hi}] holds no band")
        out[name] = idx
    return out


class BandGain:
    """Sparse form of band_ops.partition_weights: gain(m) = sum_k m_k W_k(f) for a mask / gain vector m [K].

    Bins on a plateau take m[band]; bins inside the 100 Hz ramp of inner edge j take m_{j-1}(1-u) + m_j u with
    u = band_ops._up(f, e_j). Exact whenever the ramps do not overlap (check_layout). O(F) memory instead of K x F.
    """

    def __init__(self, f: np.ndarray, edges: Sequence[float], nyq: float, ramp: float = B.RAMP_HZ) -> None:
        self.f = np.asarray(f, np.float64)
        self.edges = np.asarray(edges, np.float64)
        self.nyq = float(nyq)
        self.ramp = float(ramp)
        self.K = len(self.edges)
        inner = self.edges[1:]
        self.idx = np.searchsorted(inner, self.f, side="right").astype(np.int64)
        self.ramps: List[Tuple[np.ndarray, int, np.ndarray]] = []
        for j, e in enumerate(inner, start=1):
            lo = np.searchsorted(self.f, e - ramp / 2, side="right")
            hi = np.searchsorted(self.f, e + ramp / 2, side="left")
            sel = np.arange(lo, hi)
            if sel.size:
                self.ramps.append((sel, j, B._up(self.f[sel], float(e), ramp)))

    def gain(self, m: np.ndarray) -> np.ndarray:
        m = np.asarray(m, np.float64).reshape(-1)
        if m.size != self.K:
            raise ValueError(f"mask of length {m.size}, expected {self.K}")
        g = m[self.idx]
        for sel, j, u in self.ramps:
            g[sel] = m[j - 1] * (1.0 - u) + m[j] * u
        return g

    def weight(self, k: int) -> np.ndarray:
        e = np.zeros(self.K)
        e[int(k)] = 1.0
        return self.gain(e)

    def dense(self) -> np.ndarray:
        """[K, F] the band_ops partition (for checks only)."""
        return B.partition_weights(self.f, list(self.edges), self.nyq, self.ramp)

    def h_weight(self, h_lo: float = H_LO_HZ) -> np.ndarray:
        """Soft weight of [h_lo, Nyquist] built from the same bands (= sum of the H bands)."""
        m = (self.edges >= h_lo - 1e-9).astype(np.float64)
        return self.gain(m)


class Masker:
    """Soft band masks on the whole recording: y = irfft(rfft(x, L) * gain(m), L)[:n], L = scipy next_fast_len(n).

    A-dev recordings are 59.989 s (n = 1,919,648 at 32 kHz = 2^5 x 59,989), whose FFT is ~5x slower than at the
    next fast length (1,920,000); the 352 zero samples only change where the circular filtering wraps (11 ms of
    silence instead of the recording's start). The all-ones mask returns x exactly (to float rounding)."""

    def __init__(self, x: np.ndarray, sr: int, edges: Sequence[float], ramp: float = B.RAMP_HZ) -> None:
        import scipy.fft as sf

        self.sf = sf
        x = np.asarray(x, np.float64).reshape(-1)
        self.n = x.size
        self.L = int(sf.next_fast_len(self.n, real=True))
        self.X = sf.rfft(x, self.L)
        self.bg = BandGain(np.fft.rfftfreq(self.L, 1.0 / sr), edges, sr / 2.0, ramp)

    def apply(self, m: np.ndarray, sl: Optional[slice] = None) -> np.ndarray:
        y = self.sf.irfft(self.X * self.bg.gain(m), self.L)[: self.n]
        return y if sl is None else y[sl]


def band_components(x: np.ndarray, sr: int, edges: Sequence[float], ramp: float = B.RAMP_HZ,
                    base: Optional[np.ndarray] = None) -> np.ndarray:
    """[K, n] band parts of x - base (base default 0): irfft(W_k * (X - X_base)); they sum to x - base."""
    x = np.asarray(x, np.float64).reshape(-1)
    n = x.size
    f = np.fft.rfftfreq(n, 1.0 / sr)
    bg = BandGain(f, edges, sr / 2.0, ramp)
    X = np.fft.rfft(x)
    if base is not None:
        X = X - np.fft.rfft(np.asarray(base, np.float64).reshape(-1))
    return np.stack([np.fft.irfft(X * bg.weight(k), n=n) for k in range(bg.K)])


def pr_h_baseline(x: np.ndarray, sr: int, edges: Sequence[float], seed: int, ramp: float = B.RAMP_HZ,
                  h_lo: float = H_LO_HZ) -> np.ndarray:
    """x with its H band (10 kHz - Nyquist) replaced by a phase-randomised copy of the same magnitude
    (band_ops.apply_op 'road', the ROAD-inspired operator of dev_band). Non-silent IG baseline (b)."""
    x = np.asarray(x, np.float64).reshape(-1)
    f = np.fft.rfftfreq(x.size, 1.0 / sr)
    wH = BandGain(f, edges, sr / 2.0, ramp).h_weight(h_lo)
    return np.fft.irfft(B.apply_op(np.fft.rfft(x), wH, "road", seed=int(seed)), n=x.size)


# --------------------------------------------------------------------------------------------------------------
# masks and FreqRISE estimators
# --------------------------------------------------------------------------------------------------------------

def draw_masks(n: int, K: int, p: float, seed: int, antithetic: bool) -> Tuple[np.ndarray, np.ndarray]:
    """(masks [n, K] in {0, 1} (uint8), pair id [n]). Antithetic: rows j and j + n/2 are complements (p = 0.5),
    so every band is kept in exactly half of the masks; each row is still a Bernoulli(0.5)^K draw."""
    rng = np.random.default_rng(int(seed))
    if antithetic:
        if abs(p - 0.5) > 1e-12 or n % 2:
            raise ValueError("antithetic masks need p = 0.5 and an even n")
        half = rng.random((n // 2, K)) < p
        M = np.concatenate([half, ~half], 0)
        pair = np.concatenate([np.arange(n // 2), np.arange(n // 2)])
    else:
        M = rng.random((n, K)) < p
        pair = np.arange(n)
    return M.astype(np.uint8), pair


def recording_masks(keys: Sequence[str], n: int, K: int, p: float, seed: int, antithetic: bool):
    """Masks drawn per recording ([n_rec, N, K]) from (seed, key): Monte-Carlo noise is independent between
    recordings, so it averages out over recordings and is covered by the bootstrap over recordings. All heads of
    one encoder score the same masked signals, so arm contrasts stay paired within a recording."""
    Ms, pair = [], None
    for k in keys:
        M, pair = draw_masks(n, K, p, B.seed_of(str(seed), "freqxai_mask", str(k)), antithetic)
        Ms.append(M)
    return np.stack(Ms), pair


def mask_regressors(M: np.ndarray) -> np.ndarray:
    M = np.asarray(M, np.float64)
    return np.concatenate([np.ones((M.shape[0], 1)), M - 0.5], 1)


def rise_design(M: np.ndarray, p: float, weights: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """Linear read-outs over the masks of one recording, each [K, N]; importance = A @ f.

    ols       regression-adjusted Monte-Carlo Banzhaf value: coefficients of the least-squares fit
              f ~ c + sum_k beta_k (m_k - 1/2). Under independent Bernoulli(1/2) masks the population coefficient
              is exactly E[f | k kept] - E[f | k removed] (the Banzhaf value), and additive effects of the other
              bands no longer add sampling noise (exact for additive f). PRIMARY.
    dm        the plain difference of means over masks with k kept / removed (same target, noisier).
    saliency  FreqRISE / RISE saliency sum_n f_n m_nk / (N p) [Petsiuk18; Brusch25] (reported; = dm / 2 + E f
              under the antithetic design).
    `weights` [N] (counts) gives the same estimators on a resample of the masks."""
    M = np.asarray(M, np.float64)
    if M.shape[0] < 2 * (M.shape[1] + 1):
        raise ValueError(f"{M.shape[0]} masks for {M.shape[1]} bands: the OLS read-out needs N >= 2 (K + 1)")
    w = np.ones(M.shape[0]) if weights is None else np.asarray(weights, np.float64)
    N1 = (w[:, None] * M).sum(0)
    N0 = (w[:, None] * (1 - M)).sum(0)
    if np.any(N1 <= 0) or np.any(N0 <= 0):
        raise ValueError("a band is always kept or always removed")
    dm = (w[:, None] * M / N1).T - (w[:, None] * (1 - M) / N0).T
    sal = (w[:, None] * M).T / (w.sum() * float(p))
    X = mask_regressors(M)
    Xw = X * w[:, None]
    ols = np.linalg.solve(X.T @ Xw, Xw.T)[1:]
    return {"ols": ols, "dm": dm, "saliency": sal}


def recording_designs(Ms: np.ndarray, p: float) -> Dict[str, np.ndarray]:
    """Ms [n_rec, N, K] -> {name: [n_rec, K, N]}."""
    ds = [rise_design(M, p) for M in Ms]
    return {k: np.stack([d[k] for d in ds]) for k in ds[0]}


def apply_design(A: np.ndarray, F: np.ndarray) -> np.ndarray:
    """A [K, N] (shared) or [n_rec, K, N] (per recording), F [n_rec, N, ...] -> [n_rec, K, ...]."""
    if A.ndim == 2:
        return np.einsum("kn,in...->ik...", A, F)
    return np.einsum("ikn,in...->ik...", A, F)


def ols_group_weights(Ms: np.ndarray, idx: Sequence[int], w: np.ndarray) -> np.ndarray:
    """Weighted-OLS read-out of sum_{k in idx} beta_k for every recording: [n_rec, N] (two-level bootstrap).
    Ms [n_rec, N, K], w [n_rec, N] mask resample counts."""
    X = np.concatenate([np.ones(Ms.shape[:2] + (1,)), np.asarray(Ms, np.float64) - 0.5], 2)   # [n, N, K+1]
    Xw = X * w[..., None]
    G = np.transpose(Xw, (0, 2, 1)) @ X                                                       # [n, K+1, K+1]
    c = np.zeros(X.shape[2])
    c[[i + 1 for i in idx]] = 1.0
    v = np.linalg.pinv(G) @ c                                                                  # [n, K+1]
    return np.einsum("inj,ij->in", Xw, v)


# --------------------------------------------------------------------------------------------------------------
# heads: lin-pooling bag logits and their gradient (= pamwsl LinearMIL, dev_band run_band.bag_logits)
# --------------------------------------------------------------------------------------------------------------

def bag_logits_lin(L: np.ndarray, with_grad: bool = False):
    """Instance logits L [..., W, O] -> bag logits [..., O] (lin pooling: sum p^2 / (sum p + 1e-8), clipped to
    [1e-6, 1 - 1e-6], logit). with_grad: also dz/dL [..., W, O] (0 where the clip is active)."""
    L = np.asarray(L, np.float64)
    p = 1.0 / (1.0 + np.exp(-L))
    S1 = p.sum(-2) + 1e-8
    S2 = (p * p).sum(-2)
    bp = S2 / S1
    bpc = np.clip(bp, 1e-6, 1 - 1e-6)
    z = np.log(bpc / (1 - bpc))
    if not with_grad:
        return z
    inside = (bp > 1e-6) & (bp < 1 - 1e-6)
    dz_dbp = np.where(inside, 1.0 / (bpc * (1 - bpc)), 0.0)
    dbp_dL = p * (1 - p) * (2 * p * S1[..., None, :] - S2[..., None, :]) / (S1[..., None, :] ** 2)
    return z, dbp_dL * dz_dbp[..., None, :]


def heads_bag_logits(E: np.ndarray, Wall: np.ndarray, ball: np.ndarray) -> np.ndarray:
    """E [..., W, D] window embeddings of one bag (or a stack of bags) -> [..., O] for O = rows of Wall."""
    L = np.asarray(E, np.float64) @ np.asarray(Wall, np.float64).T + np.asarray(ball, np.float64)
    return bag_logits_lin(L)


def pool_window_logits(Lw: np.ndarray, pooling: str) -> np.ndarray:
    """Window logits [..., W, C] -> recording logits [..., C]."""
    if pooling == "lin":
        return bag_logits_lin(Lw)
    if pooling == "max":
        return np.max(Lw, -2)
    if pooling == "mean":
        return np.mean(Lw, -2)
    raise ValueError(f"unknown pooling {pooling}")


def window_index(key: str, n_windows: int) -> int:
    """The dev_band IG window rule (run_band.stage_ig / ig_flax): one window per recording, seeded by the key."""
    return int(np.random.default_rng(B.seed_of("igwin", str(key))).integers(int(n_windows)))


# --------------------------------------------------------------------------------------------------------------
# Integrated Gradients along a band-gain path
# --------------------------------------------------------------------------------------------------------------

def ig_nodes(kind: str, n: int, t_min: float = 1e-6) -> Tuple[np.ndarray, np.ndarray]:
    """Quadrature nodes t in (0, 1] and weights for int_0^1 g(t) dt.

    uniform_midpoint     t_j = (j + 1/2) / n, weights 1/n (the dev_band rule).
    geometric_trapezoid  n nodes geometric from t_min to 1, trapezoid weights, plus t_min * g(t_min) for
                         [0, t_min]: dense near silence, where a log front end with a floor makes the integrand
                         ~ 1/t (the hypothesis of dev_band/ig_path_check.py)."""
    if n < 2:
        raise ValueError("need at least 2 nodes")
    if kind == "uniform_midpoint":
        t = (np.arange(n) + 0.5) / n
        return t, np.full(n, 1.0 / n)
    if kind == "geometric_trapezoid":
        t = np.geomspace(float(t_min), 1.0, n)
        w = np.zeros(n)
        d = np.diff(t)
        w[:-1] += d / 2
        w[1:] += d / 2
        w[0] += t[0]
        return t, w
    raise ValueError(f"unknown quadrature {kind}")


def ig_gain_path(grad_at: Callable[[float], Tuple[np.ndarray, np.ndarray]], kind: str, n: int,
                 t_min: float = 1e-6) -> Dict[str, np.ndarray]:
    """grad_at(t) -> (f(x(t)) [O], df/dalpha [O, K]) on the straight gain path alpha = t * 1 (baseline at t = 0).
    Returns ig [O, K] (sum_j w_j grad(t_j); alpha - alpha' = 1 for every band), gxi [O, K] (gradient at t = 1),
    f1 [O] = f(x), and the integrand at the nodes for diagnostics."""
    t, w = ig_nodes(kind, n, t_min)
    ig = None
    f_nodes = []
    for tj, wj in zip(t, w):
        f, g = grad_at(float(tj))
        ig = wj * g if ig is None else ig + wj * g
        f_nodes.append(f)
    f1, g1 = grad_at(1.0)
    return {"ig": ig, "gxi": g1, "f1": f1, "t": t, "w": w, "f_nodes": np.stack(f_nodes)}


def completeness(ig: np.ndarray, f1: np.ndarray, f0: np.ndarray, floor: float = 1e-3) -> Tuple[np.ndarray, np.ndarray]:
    """(relative, absolute) completeness error per output: |sum_k IG_k - (f1 - f0)| (/ max(|f1 - f0|, floor))."""
    gap = np.asarray(f1, np.float64) - np.asarray(f0, np.float64)
    err = np.abs(np.asarray(ig, np.float64).sum(-1) - gap)
    return err / np.maximum(np.abs(gap), floor), err


def ig_spec_torch(net, s, s0, kind: str, n: int, t_min: float = 1e-6, order: Optional[np.ndarray] = None,
                  node_batch: int = 8) -> Dict[str, np.ndarray]:
    """IG and gradient x input in the input space of `net` (e.g. a log-mel spectrogram [1, ...]) on the straight
    path s0 -> s. Returns ig, gxi [C, ...] (attribution per input cell), f1, f0 [C]."""
    import torch

    t, w = ig_nodes(kind, n, t_min)
    diff = (s - s0).detach()
    dev = s.device
    oidx = None if order is None else torch.as_tensor(np.asarray(order), device=dev)

    def grads(points):
        """points [P, ...] -> (y [P, C], dy/ds [P, C, ...])"""
        p = points.detach().clone().requires_grad_(True)
        y = net(p)
        if oidx is not None:
            y = y[:, oidx]
        G = []
        for c in range(y.shape[1]):
            (g,) = torch.autograd.grad(y[:, c].sum(), p, retain_graph=c + 1 < y.shape[1])
            G.append(g)
        return y.detach(), torch.stack(G, 1)

    acc = None
    for i in range(0, len(t), node_batch):
        tt = torch.as_tensor(t[i:i + node_batch], dtype=s.dtype, device=dev)
        ww = torch.as_tensor(w[i:i + node_batch], dtype=s.dtype, device=dev)
        pts = s0 + tt.reshape((-1,) + (1,) * (s.dim() - 1)) * diff
        _, G = grads(pts)
        part = (ww.reshape((-1,) + (1,) * (G.dim() - 1)) * G).sum(0)
        acc = part if acc is None else acc + part
    y1, G1 = grads(s)
    y0, _ = grads(s0)
    ig = (acc * diff[0][None]).double().cpu().numpy()
    gxi = (G1[0] * diff[0][None]).double().cpu().numpy()
    return {"ig": ig, "gxi": gxi, "f1": y1[0].double().cpu().numpy(), "f0": y0[0].double().cpu().numpy()}


def ig_spec_jax(fn, s, s0, kind: str, n: int, t_min: float = 1e-6,
                order: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """ig_spec_torch for a JAX function fn(spec [1, ...]) -> logits [1, C] (reverse mode, one VJP per class)."""
    import jax
    import jax.numpy as jnp

    t, w = ig_nodes(kind, n, t_min)
    s = jnp.asarray(s, jnp.float32)
    s0 = jnp.asarray(s0, jnp.float32)
    diff = s - s0
    oi = None if order is None else jnp.asarray(np.asarray(order))

    def f(p):
        y = fn(p)[0]
        return y if oi is None else y[oi]
    jac = jax.jit(jax.jacrev(f))
    acc = None
    for tj, wj in zip(t, w):
        g = jac(s0 + float(tj) * diff)                     # [C, 1, ...]
        acc = wj * g if acc is None else acc + wj * g
    g1 = jac(s)
    d = diff[0][None]
    return {"ig": np.asarray(acc[:, 0] * d, np.float64), "gxi": np.asarray(g1[:, 0] * d, np.float64),
            "f1": np.asarray(f(s), np.float64), "f0": np.asarray(f(s0), np.float64)}


def mel_centres_hz(n_mels: int, f_min: float, f_max: float) -> np.ndarray:
    """Centre frequencies of an HTK-mel filterbank (torchaudio default mel_scale 'htk'; chirp / TF
    linear_to_mel_weight_matrix use the same 1127 ln(1 + f / 700) scale): n_mels + 2 equally spaced mel points."""
    m = lambda f: 1127.0 * np.log1p(np.asarray(f, np.float64) / 700.0)  # noqa: E731
    pts = np.linspace(m(f_min), m(f_max), int(n_mels) + 2)[1:-1]
    return 700.0 * np.expm1(pts / 1127.0)


def spec_band_sums(A_rows: np.ndarray, attr: np.ndarray, row_axis: int) -> np.ndarray:
    """attr [C, ...] (one input) -> [C, K]: sum over every axis except the class axis, rows grouped by A_rows."""
    a = np.moveaxis(np.asarray(attr, np.float64), row_axis if row_axis < 0 else row_axis + 1, -1)
    a = a.reshape(a.shape[0], -1, a.shape[-1]).sum(1)          # [C, F_rows]
    return a @ A_rows.T


# --------------------------------------------------------------------------------------------------------------
# spectrogram rows -> bands
# --------------------------------------------------------------------------------------------------------------

def rows_to_bands(row_freqs_hz: Sequence[float], edges: Sequence[float], nyq: float) -> np.ndarray:
    """[K, F_rows] 0/1: each spectrogram row (e.g. a mel bin) goes to the band holding its centre frequency."""
    fr = np.asarray(row_freqs_hz, np.float64)
    bands = band_table(edges, nyq)
    A = np.zeros((len(bands), fr.size))
    for k, (lo, hi) in enumerate(bands):
        last = k == len(bands) - 1
        A[k] = (fr >= lo) & ((fr <= hi) if last else (fr < hi))
    if np.any(A.sum(0) != 1):
        raise ValueError("a spectrogram row lies outside [0, Nyquist]")
    return A


# --------------------------------------------------------------------------------------------------------------
# bootstrap and contrasts
# --------------------------------------------------------------------------------------------------------------

def boot_counts(n: int, B_: int, seed: int) -> np.ndarray:
    """[B, n] resample counts over recordings (the construction of dev_band analysis.Data)."""
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(B_), int(n)))
    return np.stack([np.bincount(r, minlength=n) for r in idx]).astype(np.float64)


def boot_mean(q: np.ndarray, bw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """q [n, ...] -> (point mean [...], bootstrap means [B, ...]); NaN rows are not allowed."""
    q = np.asarray(q, np.float64)
    if np.isnan(q).any():
        raise ValueError("NaN in a bootstrapped quantity")
    n = q.shape[0]
    flat = q.reshape(n, -1)
    bt = (bw @ flat) / bw.sum(1, keepdims=True)
    return q.mean(0), bt.reshape((bw.shape[0],) + q.shape[1:])


def ci(bt: np.ndarray) -> Tuple[Any, Any]:
    lo, hi = np.percentile(bt, [2.5, 97.5], axis=0)
    return lo, hi


def planted_contrast(q: np.ndarray, keep: np.ndarray, planted: np.ndarray) -> np.ndarray:
    """q [n, C] -> per recording mean over kept planted species minus mean over kept non-planted species."""
    keep = np.asarray(keep, bool)
    planted = np.asarray(planted, bool)
    a, b = keep & planted, keep & ~planted
    if not a.any() or not b.any():
        raise ValueError("no kept planted or non-planted species")
    return q[:, a].mean(1) - q[:, b].mean(1)


def pick_subset(keys: Sequence[str], n: int, seed: int) -> List[str]:
    """Fixed random subset of n keys (sorted key order first, so the draw does not depend on table order)."""
    ks = sorted(map(str, keys))
    if n > len(ks):
        raise ValueError(f"subset of {n} from {len(ks)} keys")
    sel = np.sort(np.random.default_rng(int(seed)).choice(len(ks), size=int(n), replace=False))
    return [ks[i] for i in sel]


def assert_disjoint(keys, forbidden, what: str) -> None:
    bad = sorted(set(map(str, keys)) & set(map(str, forbidden)))
    if bad:
        raise RuntimeError(f"{what}: {len(bad)} forbidden recordings requested, e.g. {bad[:5]}")


# --------------------------------------------------------------------------------------------------------------
# LRP-epsilon (torch), our own implementation for Sequential conv / linear / pool networks
# --------------------------------------------------------------------------------------------------------------

class LRPNotApplicable(RuntimeError):
    """The network has a layer (or a structure) the epsilon rule here does not cover."""


def _lrp_kinds():
    from torch import nn

    affine = (nn.Conv1d, nn.Conv2d, nn.Linear, nn.BatchNorm1d, nn.BatchNorm2d, nn.AvgPool1d, nn.AvgPool2d,
              nn.AdaptiveAvgPool1d, nn.AdaptiveAvgPool2d)
    pool_max = (nn.MaxPool1d, nn.MaxPool2d, nn.AdaptiveMaxPool1d, nn.AdaptiveMaxPool2d)
    passthrough = (nn.ReLU, nn.Dropout, nn.Dropout2d, nn.Identity)
    return affine, pool_max, passthrough, (nn.Flatten,)


def lrp_layers(net) -> list:
    """Ordered layers: net.lrp_layers() if the model provides it, else a (nested) nn.Sequential flattened.
    Anything else (residual blocks, custom forward) is refused: the order of modules() is not the call order."""
    from torch import nn

    affine, pool_max, passthrough, reshape = _lrp_kinds()
    if hasattr(net, "lrp_layers"):
        layers = list(net.lrp_layers())
    elif isinstance(net, nn.Sequential):
        layers = []
        stack = list(net.children())
        while stack:
            m = stack.pop(0)
            if isinstance(m, nn.Sequential):
                stack = list(m.children()) + stack
            else:
                layers.append(m)
    else:
        leaf = sorted({type(m).__name__ for m in net.modules() if not list(m.children())
                       and not isinstance(m, affine + pool_max + passthrough + reshape)})
        raise LRPNotApplicable(f"{type(net).__name__} is not nn.Sequential and has no lrp_layers() (custom forward, "
                               f"e.g. residual / gating paths); leaf layers outside the conv/linear/pool epsilon "
                               f"rules: {leaf}")
    bad = [type(m).__name__ for m in layers if not isinstance(m, affine + pool_max + passthrough + reshape)]
    if bad:
        raise LRPNotApplicable(f"unsupported layers for LRP-epsilon: {sorted(set(bad))}")
    if any(getattr(m, "training", False) for m in layers):
        raise LRPNotApplicable("network must be in eval mode")
    return layers


def lrp_epsilon(layers: list, x, target: int, eps_rel: float = 0.1, eps_abs: float = 1e-9) -> Dict[str, Any]:
    """LRP-epsilon [Bach15; Montavon19] for input x [B, ...] and output index `target`.

    Linear / conv / batch-norm (eval) / average pooling are affine maps L(a) = L0(a) + b with b = L(0); max pooling
    is positively homogeneous (b = 0). Each layer: z = L(a), eps_l = eps_abs + eps_rel * RMS(z) (per sample),
    s = R / (z + eps_l sign z), R_in = a * dL0^T s (autograd). ReLU / Dropout / Identity pass relevance; Flatten
    reshapes it. Per layer, sum R_in + sum s b + sum s eps_l sign z = sum R exactly (Euler); the last two terms are
    the relevance absorbed by biases and by the stabiliser, returned so that conservation can be checked.
    Returns {'R': input relevance [B, ...], 'f': target logit [B], 'absorbed_bias': [B], 'absorbed_eps': [B],
    'layer_violation': max over layers of |sum R_in + absorbed - sum R| / (|sum R| + 1e-12)}."""
    import torch

    affine, pool_max, passthrough, reshape = _lrp_kinds()
    acts = []
    a = x.detach()
    with torch.no_grad():
        for m in layers:
            acts.append(a)
            a = m(a.clone())
    out = a
    Bn = out.shape[0]
    R = torch.zeros_like(out)
    R[:, int(target)] = out[:, int(target)]
    f = out[:, int(target)].detach().clone()
    ab_bias = torch.zeros(Bn, dtype=out.dtype)
    ab_eps = torch.zeros(Bn, dtype=out.dtype)
    viol = 0.0
    for m, a_in in zip(reversed(layers), reversed(acts)):
        if isinstance(m, passthrough):
            continue
        if isinstance(m, reshape):
            R = R.reshape(a_in.shape)
            continue
        a_ = a_in.detach().clone().requires_grad_(True)
        z = m(a_)
        with torch.no_grad():
            b = m(torch.zeros_like(a_in)) if isinstance(m, affine) else torch.zeros_like(z)
            zf = z.detach().reshape(Bn, -1)
            eps = eps_abs + eps_rel * torch.sqrt((zf * zf).mean(1))
            shape = (Bn,) + (1,) * (z.dim() - 1)
            sgn = torch.where(z.detach() >= 0, torch.ones_like(z), -torch.ones_like(z))
            s = R / (z.detach() + eps.reshape(shape) * sgn)
        (c,) = torch.autograd.grad(((z - b) * s).sum(), a_)
        with torch.no_grad():
            R_in = a_in * c
            lb = (s * b).reshape(Bn, -1).sum(1)
            le = (s * eps.reshape(shape) * sgn).reshape(Bn, -1).sum(1)
            tot = R.reshape(Bn, -1).sum(1)
            v = (R_in.reshape(Bn, -1).sum(1) + lb + le - tot).abs() / (tot.abs() + 1e-12)
            viol = max(viol, float(v.max()))
            ab_bias += lb
            ab_eps += le
        R = R_in
    return {"R": R.detach(), "f": f, "absorbed_bias": ab_bias, "absorbed_eps": ab_eps, "layer_violation": viol}


# --------------------------------------------------------------------------------------------------------------
# score_fn adapter (models from experiments/dev_rev/ft_common.load_model)
# --------------------------------------------------------------------------------------------------------------

def torch_gain_grad(fn: Callable, xb: np.ndarray, D: np.ndarray, order: Optional[np.ndarray] = None,
                    device: Any = "cpu"):
    """grad_at(t) -> (f [C], df/dalpha [C, K]) for x(alpha) = xb + alpha @ D through a torch-differentiable
    fn(x [1, n] tensor) -> [1, C]; one backward pass per class."""
    import torch

    K = D.shape[0]
    xb_t = torch.as_tensor(np.asarray(xb, np.float32), device=device)
    D_t = torch.as_tensor(np.asarray(D, np.float32), device=device)
    oi = None if order is None else torch.as_tensor(np.asarray(order), device=device)

    def grad_at(t: float):
        a = torch.full((1, K), float(t), dtype=torch.float32, device=device, requires_grad=True)
        y = fn(xb_t[None] + a @ D_t)[0]
        if oi is not None:
            y = y[oi]
        G = []
        for c in range(y.shape[0]):
            (g,) = torch.autograd.grad(y[c], a, retain_graph=c + 1 < y.shape[0])
            G.append(g[0].detach().double().cpu().numpy())
        return y.detach().double().cpu().numpy(), np.stack(G)
    return grad_at


class ScoreFnModel:
    """Wraps (score_fn, sr) from ft_common.load_model(ckpt).

    score_fn(waveform_batch [B, n] float32 at sr) -> logits [B, C]. `unit` says what one row is:
      'window'    a model input window of window_s seconds; recordings are cut on the native grid (non-overlapping,
                  plus a last [D - L, D] window; pamwsl/windows.make_grid) and window logits
                  are pooled to a recording logit (`pooling`: lin | max | mean);
      'recording' a whole recording (score_fn pools itself).
    Optional attributes on score_fn override the config: unit, window_s, pooling, species (class order),
    spec_split = {'spec_fn': wave -> net input, 'net': nn.Module, 'row_freqs_hz': [F]} (torch only; enables
    spectrogram IG / gradient x input and LRP), backend ('torch' | 'jax' | 'none').
    """

    def __init__(self, score_fn: Callable, sr: int, spec: Mapping[str, Any], species: Sequence[str],
                 make_grid: Optional[Callable] = None, fn_species: Optional[Sequence[str]] = None) -> None:
        self.fn = score_fn
        self.sr = int(sr)
        self.unit = getattr(score_fn, "unit", None) or spec.get("unit", "window")
        self.window_s = float(getattr(score_fn, "window_s", None) or spec.get("window_s", 5.0))
        self.pooling = getattr(score_fn, "pooling", None) or spec.get("pooling", "lin")
        self.tail_tol = float(spec.get("tail_tolerance_s", 0.05))
        self.batch = int(spec.get("batch", 16))
        self.spec_split = getattr(score_fn, "spec_split", None)
        self.backend_hint = getattr(score_fn, "backend", None) or spec.get("grad_backend", "auto")
        self.make_grid = make_grid
        self.order = None
        fsp = fn_species if fn_species is not None else getattr(score_fn, "species", None)
        if fsp is not None:
            fsp = [str(s) for s in fsp]
            missing = [s for s in species if s not in fsp]
            if missing:
                raise ValueError(f"score_fn species lack {missing}")
            self.order = np.array([fsp.index(s) for s in species])
        if self.unit not in ("window", "recording"):
            raise ValueError(f"unit {self.unit}")

    # ---------------- forward (numpy in, numpy out) ----------------
    def _call(self, X: np.ndarray) -> np.ndarray:
        out = []
        for i in range(0, len(X), self.batch):
            y = self.fn(np.ascontiguousarray(X[i:i + self.batch], dtype=np.float32))
            y = y.detach().cpu().numpy() if hasattr(y, "detach") else np.asarray(y)
            out.append(np.asarray(y, np.float64))
        y = np.concatenate(out, 0)
        return y[:, self.order] if self.order is not None else y

    def grid(self, n: int) -> List[Tuple[int, int]]:
        L = int(round(self.window_s * self.sr))
        if self.make_grid is None:
            raise RuntimeError("no window grid function")
        out = []
        for s, _ in self.make_grid(n / self.sr, self.window_s, self.tail_tol):
            i = int(round(s * self.sr))
            if i + L > n:
                if i + L - n > 2:
                    raise ValueError("window does not fit")
                i = n - L
            out.append((i, i + L))
        if not out:
            raise ValueError(f"recording of {n / self.sr:.2f} s shorter than one window")
        return out

    def windows(self, x: np.ndarray) -> np.ndarray:
        return np.stack([x[a:b] for a, b in self.grid(x.size)])

    def recording_logits(self, waves: np.ndarray, only_window: Optional[int] = None) -> np.ndarray:
        """waves [M, n] -> [M, C]; only_window = w: the logit of window w alone (bag of one) instead."""
        waves = np.asarray(waves)
        if self.unit == "recording":
            if only_window is not None:
                raise ValueError("only_window needs unit 'window'")
            return self._call(waves)
        g = self.grid(waves.shape[1])
        if only_window is not None:
            a, b = g[only_window]
            return self._call(waves[:, a:b])
        Wn = len(g)
        rows = np.stack([w[a:b] for w in waves for a, b in g])
        Lw = self._call(rows).reshape(len(waves), Wn, -1)
        return pool_window_logits(Lw, self.pooling)

    # ---------------- gradients wrt a band-gain vector ----------------
    def probe_backend(self, n: int) -> Dict[str, Any]:
        """Which framework carries gradients through score_fn (tried on a small random input)."""
        hint = self.backend_hint
        x = (np.random.default_rng(0).standard_normal((1, n)) * 1e-2).astype(np.float32)
        tried = {}
        if hint in ("auto", "torch"):
            try:
                import torch

                xt = torch.from_numpy(x).requires_grad_(True)
                y = self.fn(xt)
                if hasattr(y, "grad_fn") and y.grad_fn is not None:
                    (g,) = torch.autograd.grad(y.sum(), xt)
                    if torch.isfinite(g).all() and float(g.abs().sum()) > 0:
                        return {"backend": "torch"}
                tried["torch"] = "no grad_fn / zero gradient"
            except Exception as ex:  # noqa: BLE001
                tried["torch"] = f"{type(ex).__name__}: {str(ex)[:200]}"
        if hint in ("auto", "jax"):
            try:
                import jax
                import jax.numpy as jnp

                g = jax.grad(lambda v: jnp.sum(self.fn(v)))(jnp.asarray(x))
                g = np.asarray(g)
                if np.all(np.isfinite(g)) and np.abs(g).sum() > 0:
                    return {"backend": "jax"}
                tried["jax"] = "zero / non-finite gradient"
            except Exception as ex:  # noqa: BLE001
                tried["jax"] = f"{type(ex).__name__}: {str(ex)[:200]}"
        return {"backend": "none", "tried": tried}

    def gain_grad_fn(self, backend: str, xb: np.ndarray, D: np.ndarray, node_batch: int = 8):
        """Returns grad_at(t) -> (f [C], df/dalpha [C, K]) for x(alpha) = xb + alpha @ D (one model input row,
        i.e. one window for unit 'window' or one recording for unit 'recording'), alpha = t * 1."""
        K = D.shape[0]
        order = self.order
        if backend == "torch":
            return torch_gain_grad(self.fn, xb, D, order)
        if backend == "jax":
            import jax
            import jax.numpy as jnp

            xb_j = jnp.asarray(xb, jnp.float32)
            D_j = jnp.asarray(D, jnp.float32)

            def f(a):
                y = self.fn((xb_j + a @ D_j)[None])[0]
                return y if order is None else y[jnp.asarray(order)]
            jac = jax.jacrev(f) if K > 15 else jax.jacfwd(f)

            def grad_at(t: float):
                a = jnp.full((K,), float(t), jnp.float32)
                return np.asarray(f(a), np.float64), np.asarray(jac(a), np.float64)
            return grad_at
        raise ValueError(f"no gradients for backend {backend}")
