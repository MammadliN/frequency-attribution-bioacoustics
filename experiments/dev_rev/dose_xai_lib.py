"""Pure logic of the dose-response / finite-difference / Blur IG analysis.

No files, no pool, no model weights. Imports experiments/dev_band/band_ops.py and experiments/dev_rev/freq_xai_lib.py
unchanged. Tested by selfcheck_dosexai.py on toy models.

  dose        graded attenuation of a band group: the band-gain vector of freq_xai_lib.BandGain with the group's
              gains set to 10^(dB/20) (0 for -inf), all other bands 1; fills (random phase / median noise, the
              operators of birdnet_sign_check/fill_check_worker.py, same seed tags); exact 5-band Shapley coalitions
  fd          central finite differences of a black-box batch function wrt band gains (BirdNET TFLite)
  blur        frequency-domain Blur IG [Xu20]: (a) waveform: STFT magnitude smoothed across frequency (original
              phase kept), path over decreasing blur width; (b) spectrogram: the model's log-mel blurred along the
              mel axis; attribution = sum over path segments of grad(midpoint) . segment increment, split into bands
  stats       recording bootstrap, Spearman per recording
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

import band_ops as B          # dev_band, unchanged
import freq_xai_lib as F      # dev_rev, unchanged

NEG_INF = float("-inf")


# --------------------------------------------------------------------------------------------------------------
# dose plan
# --------------------------------------------------------------------------------------------------------------

def parse_level(v) -> float:
    if isinstance(v, str):
        if v.strip().lower() in ("-inf", "-infinity", "zero"):
            return NEG_INF
        return float(v)
    return float(v)


def level_gain(db: float) -> float:
    return 0.0 if db == NEG_INF else float(10.0 ** (db / 20.0))


def level_label(db: float) -> str:
    return "-inf" if db == NEG_INF else f"{db:g}"


def shap5_band_index(edges5: Sequence[float], bands_hz: Sequence[Tuple[float, float]]) -> List[List[int]]:
    """For each of the 5 Shapley bands [e_i, e_{i+1}) (last to Nyquist), the 500 Hz bands inside it."""
    e = list(map(float, edges5)) + [float("inf")]
    out = []
    for i in range(len(edges5)):
        idx = [k for k, (lo, hi) in enumerate(bands_hz) if lo >= e[i] - 1e-9 and hi <= e[i + 1] + 1e-9]
        if not idx:
            raise ValueError(f"Shapley band {i} holds no 500 Hz band")
        out.append(idx)
    flat = sorted(k for s in out for k in s)
    if flat != list(range(len(bands_hz))):
        raise ValueError("Shapley bands do not partition the 32 bands")
    return out


def dose_plan(K: int, groups: Mapping[str, Sequence[int]], dose_groups: Sequence[str], levels_db: Sequence[float],
              fills: Sequence[str], fill_seed_names: Mapping[str, str],
              shap5: Optional[List[List[int]]] = None) -> List[Dict[str, Any]]:
    """The fixed list of signals per (recording, condition). Row 0 is the reference (all gains 1)."""
    plan: List[Dict[str, Any]] = [{"name": "ref", "kind": "gain", "group": "-", "level_db": 0.0, "m": np.ones(K)}]
    for g in dose_groups:
        idx = list(groups[g])
        for L in levels_db:
            if L == 0:
                continue
            m = np.ones(K)
            m[idx] = level_gain(L)
            plan.append({"name": f"{g}@{level_label(L)}", "kind": "gain", "group": g, "level_db": L, "m": m})
    for g in dose_groups:
        for fl in fills:
            if fl not in ("fill_pr", "fill_noise"):
                raise ValueError(f"unknown fill {fl}")
            plan.append({"name": f"{fl}:{g}", "kind": fl, "group": g, "bands": list(groups[g]),
                         "seed_name": fill_seed_names[g], "level_db": NEG_INF})
    if shap5 is not None:
        nb = len(shap5)
        for mask in range(2 ** nb - 1):            # mask 2^nb - 1 (all kept) = the reference
            m = np.zeros(K)
            for b in range(nb):
                if mask >> b & 1:
                    m[shap5[b]] = 1.0
            plan.append({"name": f"shap5_{mask:02d}", "kind": "gain", "group": "shap5", "level_db": NEG_INF,
                         "mask": mask, "m": m})
    names = [p["name"] for p in plan]
    if len(set(names)) != len(names):
        raise ValueError("duplicate plan names")
    return plan


def plan_public(plan: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """JSON-able copy of the plan (gain vectors as lists)."""
    out = []
    for p in plan:
        q = {k: v for k, v in p.items() if k != "m"}
        if "m" in p:
            q["m"] = [float(v) for v in p["m"]]
        q["level_db"] = level_label(float(p["level_db"])) if "level_db" in p else None
        out.append(q)
    return out


def render_spectrum(mk: "F.Masker", p: Mapping[str, Any], key: str) -> np.ndarray:
    """The rFFT (padded length mk.L) of one plan signal of recording `key`.

    gain        X * gain(m) (= freq_xai Masker.apply)
    fill_pr     the group's band keeps its magnitude, random phase (band_ops 'road'), seed
                seed_of('signcheck_fill_pr', key, seed_name) - the operator and seed of fill_check_worker.py
    fill_noise  the band replaced by flat complex Gaussian noise at the band's median bin power (core bins, weight
                > 0.5), seed seed_of('signcheck_fill_noise', key, seed_name) - as fill_check_worker.py"""
    X = mk.X
    if p["kind"] == "gain":
        return X * mk.bg.gain(np.asarray(p["m"], np.float64))
    w = np.sum([mk.bg.weight(k) for k in p["bands"]], 0)
    if p["kind"] == "fill_pr":
        return B.apply_op(X, w, "road", seed=B.seed_of("signcheck_fill_pr", key, p["seed_name"]))
    if p["kind"] == "fill_noise":
        core = w > 0.5
        pmed = float(np.median(np.abs(X[core]) ** 2))
        g = np.random.default_rng(B.seed_of("signcheck_fill_noise", key, p["seed_name"]))
        N = np.sqrt(pmed / 2.0) * (g.standard_normal(X.size) + 1j * g.standard_normal(X.size))
        return X * (1.0 - w) + w * N
    raise ValueError(p["kind"])


def render(mk: "F.Masker", p: Mapping[str, Any], key: str, sl: Optional[slice] = None) -> np.ndarray:
    y = mk.sf.irfft(render_spectrum(mk, p, key), mk.L)[: mk.n]
    return y if sl is None else y[sl]


# --------------------------------------------------------------------------------------------------------------
# dose read-outs
# --------------------------------------------------------------------------------------------------------------

def dose_index(plan: Sequence[Mapping[str, Any]], group: str, levels_db: Sequence[float]) -> List[int]:
    """Plan rows of one group in level order (level 0 = the reference row 0)."""
    names = [p["name"] for p in plan]
    out = []
    for L in levels_db:
        out.append(0 if L == 0 else names.index(f"{group}@{level_label(L)}"))
    return out


def spearman_rows(x: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Spearman rho of each row of Y [..., L] against x [L] (average ranks for ties; NaN for constant rows)."""
    from scipy.stats import rankdata

    rx = rankdata(x)
    rx = (rx - rx.mean()) / np.sqrt(((rx - rx.mean()) ** 2).sum())
    Yr = np.apply_along_axis(rankdata, -1, np.asarray(Y, np.float64))
    Yc = Yr - Yr.mean(-1, keepdims=True)
    nrm = np.sqrt((Yc ** 2).sum(-1))
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = (Yc * rx).sum(-1) / nrm
    return np.where(nrm > 0, rho, np.nan)


def shapley5(v: np.ndarray) -> np.ndarray:
    """v [32, ...] coalition values (bit b = Shapley band b kept) -> exact Shapley values [5, ...]."""
    return B.shapley_from_table(np.asarray(v, np.float64))


# --------------------------------------------------------------------------------------------------------------
# finite differences wrt band gains
# --------------------------------------------------------------------------------------------------------------

def fd_points(a: np.ndarray, h: float) -> np.ndarray:
    """[2 Ka + 1, Ka]: a, a + h e_k (k = 1..Ka), a - h e_k."""
    a = np.asarray(a, np.float64)
    Ka = a.size
    E = np.eye(Ka) * float(h)
    return np.concatenate([a[None], a[None] + E, a[None] - E], 0)


def fd_jacobian(Y: np.ndarray, h: float) -> Tuple[np.ndarray, np.ndarray]:
    """Y [2 Ka + 1, O] outputs at fd_points -> (f(a) [O], J [O, Ka]) by central differences."""
    Y = np.asarray(Y, np.float64)
    Ka = (Y.shape[0] - 1) // 2
    if Y.shape[0] != 2 * Ka + 1:
        raise ValueError("need 2 Ka + 1 rows")
    J = (Y[1:Ka + 1] - Y[Ka + 1:]) / (2.0 * float(h))
    return Y[0], J.T


def fd_step(t: float, rule: Mapping[str, Any]) -> float:
    """Step for a point on the straight gain path alpha = t * 1: h = h_rel * t (relative; the path from silence
    reaches t = 1e-6, where an absolute step would cross the baseline), or a fixed `h_abs`."""
    if rule.get("h_abs") is not None:
        return float(rule["h_abs"])
    return float(rule["h_rel"]) * float(t)


def fd_grad_fn(batch_fn: Callable[[np.ndarray], np.ndarray], xb: np.ndarray, D: np.ndarray,
               rule: Mapping[str, Any]) -> Callable[[float], Tuple[np.ndarray, np.ndarray, Dict[str, Any]]]:
    """grad_at(t) -> (y(a) [O], dy/dalpha [O, Ka], info) for x(alpha) = xb + alpha @ D, alpha = t * 1, through a
    batch function batch_fn(float32 waveforms [P, n]) -> [P, O] (e.g. TFLite embeddings). 2 Ka + 1 evaluations."""
    xb = np.asarray(xb, np.float64)
    D = np.asarray(D, np.float64)
    Ka = D.shape[0]

    def grad_at(t: float):
        h = fd_step(t, rule)
        P = fd_points(np.full(Ka, float(t)), h)
        W = (xb[None] + P @ D).astype(np.float32)
        Y = np.asarray(batch_fn(W), np.float64)
        y, J = fd_jacobian(Y, h)
        return y, J, {"h": h}
    return grad_at


# ---- FD scheme v2: selected only by `dose_xai.py --fd-scheme FILE`. Without that
# flag nothing below is used and fd_points / fd_jacobian / fd_step / fd_grad_fn above run unchanged.

FD_PRECISIONS = ("default", "highest")
FD_COMPONENTS = ("silence", "pr_h", "blur")


def fd_scheme_check(s: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate and normalise an FD scheme (the YAML of --fd-scheme):
        name, precision (default | highest: precision of the FD forward passes),
        silence {kind: relative, h, order}, pr_h {kind: relative | absolute, h, order}, blur {h, order},
        fdval_dir (FDVAL output folder, never fdval_gpu / fdval_cpu), validation_file {profile: path}.
    order 2 = central difference, 4 = Richardson (f(+-h), f(+-2h)). relative: step h * t on alpha = t * 1."""
    if not isinstance(s, Mapping):
        raise ValueError("FD scheme must be a mapping")
    out: Dict[str, Any] = {"name": str(s["name"]), "precision": str(s.get("precision", "default"))}
    if out["precision"] not in FD_PRECISIONS:
        raise ValueError(f"precision {out['precision']} not in {FD_PRECISIONS}")
    # ad_precision: precision of the AD reference in FDVAL; default = the default AD route
    ad_p = str(s.get("ad_precision", "default"))
    if ad_p not in FD_PRECISIONS:
        raise ValueError(f"ad_precision {ad_p} not in {FD_PRECISIONS}")
    if ad_p != "default":
        if ad_p != out["precision"]:
            raise ValueError("ad_precision must equal precision (FD and AD are validated at the same precision)")
        out["ad_precision"] = ad_p
    for comp in FD_COMPONENTS:
        r = dict(s[comp])
        kind = str(r.get("kind", "absolute" if comp == "blur" else "relative"))
        h, order = float(r["h"]), int(r.get("order", 2))
        if not (h > 0 and math.isfinite(h)):
            raise ValueError(f"{comp}: step must be > 0")
        if order not in (2, 4):
            raise ValueError(f"{comp}: order must be 2 or 4")
        if comp == "silence" and kind != "relative":
            raise ValueError("silence: relative step only (an absolute step crosses the baseline near t_min)")
        if comp == "blur" and (kind != "absolute" or h > 0.5):
            raise ValueError("blur: absolute step <= 1/2 around the segment midpoint")
        if kind not in ("relative", "absolute"):
            raise ValueError(f"{comp}: kind {kind}")
        out[comp] = {"kind": kind, "h": h, "order": order}
    d = str(s["fdval_dir"])
    if d in ("fdval_gpu", "fdval_cpu") or "/" in d or "\\" in d or d.startswith("."):
        raise ValueError(f"fdval_dir {d}: a new folder name next to fdval_gpu is required")
    out["fdval_dir"] = d
    out["validation_file"] = {str(k): str(v) for k, v in dict(s.get("validation_file") or {}).items()}
    for k in ("selected_by", "note"):
        if k in s:
            out[k] = s[k]
    return out


def fd_scheme_approx_sha(s: Mapping[str, Any]) -> str:
    """sha256 of the parts that define the FD approximation (precision and the three step rules) and, when it is not
    the default, the precision of the AD reference it was validated against (entry 5; absent = unchanged sha)."""
    import hashlib
    import json

    core = {k: s[k] for k in ("precision",) + FD_COMPONENTS}
    if s.get("ad_precision", "default") != "default":
        core["ad_precision"] = s["ad_precision"]
    return hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()


def fd_rule_step(t: float, rule: Mapping[str, Any]) -> float:
    """Step of a v2 rule at path parameter t: relative h * t, absolute h."""
    return float(rule["h"]) * float(t) if rule["kind"] == "relative" else float(rule["h"])


def fd_points_order(a: np.ndarray, h: float, order: int) -> np.ndarray:
    """order 2: fd_points (2 Ka + 1 rows); order 4: fd_points + rows a + 2h e_k, a - 2h e_k (4 Ka + 1 rows)."""
    P = fd_points(a, h)
    if int(order) == 2:
        return P
    a = np.asarray(a, np.float64)
    E = np.eye(a.size) * (2.0 * float(h))
    return np.concatenate([P, a[None] + E, a[None] - E], 0)


def fd_jacobian_order(Y: np.ndarray, h: float, order: int) -> Tuple[np.ndarray, np.ndarray]:
    """Outputs at fd_points_order -> (f(a), J [O, Ka]). Order 4: (8 (f(a+h) - f(a-h)) - (f(a+2h) - f(a-2h))) / 12h
    = (4 D(h) - D(2h)) / 3 with D the central difference (Richardson)."""
    Y = np.asarray(Y, np.float64)
    if int(order) == 2:
        return fd_jacobian(Y, h)
    Ka = (Y.shape[0] - 1) // 4
    if Y.shape[0] != 4 * Ka + 1:
        raise ValueError("need 4 Ka + 1 rows")
    d1 = Y[1:Ka + 1] - Y[Ka + 1:2 * Ka + 1]
    d2 = Y[2 * Ka + 1:3 * Ka + 1] - Y[3 * Ka + 1:]
    return Y[0], ((8.0 * d1 - d2) / (12.0 * float(h))).T


def fd_grad_fn_rule(batch_fn: Callable[[np.ndarray], np.ndarray], xb: np.ndarray, D: np.ndarray,
                    rule: Mapping[str, Any]) -> Callable[[float], Tuple[np.ndarray, np.ndarray, Dict[str, Any]]]:
    """fd_grad_fn with a v2 rule {kind, h, order}. Rows are built as in fd_grad_fn (xb + P @ D in float64, then
    float32), so the rule {relative, h_rel, 2} gives the same numbers as fd_grad_fn({'h_rel': h_rel})."""
    xb = np.asarray(xb, np.float64)
    D = np.asarray(D, np.float64)
    Ka = D.shape[0]
    order = int(rule.get("order", 2))

    def grad_at(t: float):
        h = fd_rule_step(t, rule)
        P = fd_points_order(np.full(Ka, float(t)), h, order)
        W = (xb[None] + P @ D).astype(np.float32)
        Y = np.asarray(batch_fn(W), np.float64)
        y, J = fd_jacobian_order(Y, h, order)
        return y, J, {"h": h, "order": order}
    return grad_at


def chain_heads(e: np.ndarray, J: np.ndarray, Wall: np.ndarray, ball: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Bag-of-one-window logits of every head and their gradient: e [D] embedding, J [D, Ka] = de/dalpha
    -> (z [O], dz/dalpha [O, Ka]); the same chain rule as freq_xai.grad_perch_flax."""
    L = Wall @ e + ball
    z, g = F.bag_logits_lin(L[None, :], with_grad=True)
    return z, g[0][:, None] * (Wall @ J)


# --------------------------------------------------------------------------------------------------------------
# Blur IG
# --------------------------------------------------------------------------------------------------------------

def blur_sigmas(sigma_max: float, segments: int) -> np.ndarray:
    """Path nodes from the baseline (sigma_max) to the input (0), uniform in sigma (as Xu et al.): [segments + 1]."""
    return float(sigma_max) * (1.0 - np.arange(int(segments) + 1) / float(segments))


class STFTBlur:
    """x_sigma = istft( G_sigma * |S| , phase(S) ): the STFT magnitude smoothed across frequency with a Gaussian of
    std sigma Hz (reflect at 0 and Nyquist), original phase kept. sigma = 0 returns x itself (not its STFT round
    trip; the round-trip error is stored in `recon_err`)."""

    def __init__(self, x: np.ndarray, sr: int, nperseg: int, overlap: float) -> None:
        from scipy.signal import istft, stft

        self.x = np.asarray(x, np.float64).reshape(-1)
        self.sr, self.nperseg = int(sr), int(nperseg)
        self.noverlap = int(round(float(overlap) * self.nperseg))
        self._istft = istft
        f, _, S = stft(self.x, fs=self.sr, window="hann", nperseg=self.nperseg, noverlap=self.noverlap)
        self.df = float(f[1] - f[0])
        self.mag, self.ph = np.abs(S), np.exp(1j * np.angle(S))
        self.recon_err = float(np.max(np.abs(self._inv(S) - self.x)) / (np.max(np.abs(self.x)) + 1e-30))

    def _inv(self, S: np.ndarray) -> np.ndarray:
        _, y = self._istft(S, fs=self.sr, window="hann", nperseg=self.nperseg, noverlap=self.noverlap)
        y = np.asarray(y, np.float64)
        if y.size < self.x.size:
            y = np.pad(y, (0, self.x.size - y.size))
        return y[: self.x.size]

    def at(self, sigma_hz: float) -> np.ndarray:
        from scipy.ndimage import gaussian_filter1d

        if sigma_hz <= 0:
            return self.x.copy()
        m = gaussian_filter1d(self.mag, float(sigma_hz) / self.df, axis=0, mode="reflect")
        return self._inv(m * self.ph)


def blur_segments_wave(sb: STFTBlur, sigmas: np.ndarray, edges: Sequence[float], ramp: float = B.RAMP_HZ):
    """Path points x_j (j = 0: baseline, last = x) and per segment the band split of x_{j+1} - x_j:
    yields (x_j [n], D_j [K, n]); sum over bands of D_j = x_{j+1} - x_j (partition of unity)."""
    pts = [sb.at(float(s)) for s in sigmas]
    segs = []
    for j in range(len(pts) - 1):
        segs.append((pts[j], F.band_components(pts[j + 1], sb.sr, edges, ramp, base=pts[j])))
    return pts, segs


def blur_ig_wave(grad_at_segment: Callable[[np.ndarray, np.ndarray], np.ndarray], segs) -> np.ndarray:
    """Band attribution [O, K] = sum_j dF/dalpha at the segment midpoint (alpha = 1/2) of x_j + alpha @ D_j.
    grad_at_segment(x_j, D_j) -> [O, K] (autograd at t = 0.5, or finite differences across the segment)."""
    acc = None
    for xj, Dj in segs:
        g = np.asarray(grad_at_segment(xj, Dj), np.float64)
        acc = g if acc is None else acc + g
    return acc


def mel_blur_points(S: np.ndarray, row_axis: int, sigmas_rows: np.ndarray) -> List[np.ndarray]:
    """Log-mel spectrogram S [1, ...] blurred along the mel-row axis (Gaussian std sigma rows, reflect), one array
    per path node (sigma = 0: S itself)."""
    from scipy.ndimage import gaussian_filter1d

    S = np.asarray(S, np.float64)
    ax = row_axis if row_axis < 0 else row_axis + 1          # row_axis counts the axes of one sample
    return [S.copy() if s <= 0 else gaussian_filter1d(S, float(s), axis=ax, mode="reflect") for s in sigmas_rows]


def path_ig_torch(net, points: Sequence[np.ndarray], order: Optional[np.ndarray] = None, device: Any = "cpu"):
    """Riemann (segment-midpoint) path integral in the input space of a torch net: points [P] arrays [1, ...] from the
    baseline to the input. Returns ig [C, ...] per cell, f_end [C] (at the input), f_start [C] (at the baseline)."""
    import torch

    oi = None if order is None else torch.as_tensor(np.asarray(order), device=device)

    def grads(p_np):
        p = torch.as_tensor(np.asarray(p_np, np.float32), device=device).requires_grad_(True)
        y = net(p)
        if oi is not None:
            y = y[:, oi]
        G = []
        for c in range(y.shape[1]):
            (g,) = torch.autograd.grad(y[0, c], p, retain_graph=c + 1 < y.shape[1])
            G.append(g[0].detach().double().cpu().numpy())
        return y[0].detach().double().cpu().numpy(), np.stack(G)

    acc = None
    for j in range(len(points) - 1):
        mid = 0.5 * (points[j] + points[j + 1])
        _, G = grads(mid)
        part = G * (points[j + 1] - points[j])[0][None]
        acc = part if acc is None else acc + part
    f_end, _ = grads(points[-1])
    f_start, _ = grads(points[0])
    return {"ig": acc, "f1": f_end, "f0": f_start}


def path_ig_jax(fn, points: Sequence[np.ndarray], order: Optional[np.ndarray] = None):
    """path_ig_torch for a JAX function fn(spec [1, ...]) -> logits [1, C] (jacrev)."""
    import jax
    import jax.numpy as jnp

    oi = None if order is None else jnp.asarray(np.asarray(order))

    def f(p):
        y = fn(p)[0]
        return y if oi is None else y[oi]
    jac = jax.jit(jax.jacrev(f))
    fj = jax.jit(f)
    acc = None
    for j in range(len(points) - 1):
        mid = jnp.asarray(0.5 * (points[j] + points[j + 1]), jnp.float32)
        G = np.asarray(jac(mid), np.float64)[:, 0]                    # [C, ...]
        part = G * (points[j + 1] - points[j])[0][None]
        acc = part if acc is None else acc + part
    return {"ig": acc, "f1": np.asarray(fj(jnp.asarray(points[-1], jnp.float32)), np.float64),
            "f0": np.asarray(fj(jnp.asarray(points[0], jnp.float32)), np.float64)}


# --------------------------------------------------------------------------------------------------------------
# FD vs autograd agreement
# --------------------------------------------------------------------------------------------------------------

def agreement(ad: np.ndarray, fd: np.ndarray) -> Dict[str, Any]:
    """ad, fd [N, K] (N = units x outputs). Per band k: Pearson r over N, max |fd - ad| / max |ad| (normalised max
    error) and median elementwise relative error |fd - ad| / max(|ad|, 1e-3 max|ad|)."""
    ad = np.asarray(ad, np.float64)
    fd = np.asarray(fd, np.float64)
    out = {"corr": [], "nmax_err": [], "med_rel_err": [], "max_abs_ad": []}
    for k in range(ad.shape[1]):
        a, b = ad[:, k], fd[:, k]
        sa = np.max(np.abs(a))
        if sa == 0 and np.max(np.abs(b)) == 0:
            out["corr"].append(1.0)
            out["nmax_err"].append(0.0)
            out["med_rel_err"].append(0.0)
            out["max_abs_ad"].append(0.0)
            continue
        c = float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else float("nan")
        out["corr"].append(c)
        out["nmax_err"].append(float(np.max(np.abs(b - a)) / max(sa, 1e-30)))
        out["med_rel_err"].append(float(np.median(np.abs(b - a) / np.maximum(np.abs(a), 1e-3 * sa))))
        out["max_abs_ad"].append(float(sa))
    allc = float(np.corrcoef(ad.ravel(), fd.ravel())[0, 1])
    return {**{k: np.asarray(v) for k, v in out.items()}, "corr_all": allc}
