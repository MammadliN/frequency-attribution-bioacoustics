"""Shared helpers of the transplant and attribution scripts in paper/: folders, donor tables, the band-H
transplant, encoders, pooled scores and the recipient bootstrap. Outputs of the audit are only read; everything new
is written below locations.OUT."""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import locations as L  # noqa: E402

CODE = L.CODE
for _p in (CODE, CODE / "experiments" / "dev_used", CODE / "experiments" / "dev_band", CODE / "experiments" / "dev_rev"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

RUNS = L.RUNS                                                # outputs of the audit, read only
OUT = L.OUT
SMOKE_MASKS = int(os.environ.get("AUDIT_SMOKE_MASKS", "0"))   # > 0 only in smoke tests (first masks only)
SR = {"birdnet": 48000, "perch2n": 32000}
EDGES5 = [0, 2000, 4000, 7000, 10000]                       # dev_band layout: last band = H (10 kHz - Nyquist)
SPECIES = ["DENMIN", "BOARAN", "DENNAN", "LEPFUS", "PHYALB", "PHYCUV", "PHYNAT", "BOAFAB", "BOABIS", "LEPPOD",
           "LEPLAT", "SPHSUR", "SCIPER", "PITAZU"]          # the fixed 14-species list of L / T


def anura15() -> List[str]:
    from pamwsl.species import get_species_set

    return list(get_species_set("anura15").species)


def ucfg() -> Dict[str, Any]:
    return yaml.safe_load(open(CODE / "experiments" / "dev_used" / "config.yaml", encoding="utf-8"))


def log(path: Path, msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] [{os.environ.get('SLURM_JOB_ID', 'local')}] {msg}"
    print(line, flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def gpu_record() -> Dict[str, Any]:
    """GPU type of this process (nvidia-smi), host and Slurm ids: written next to every output."""
    rec = {"host": socket.gethostname(), "job": os.environ.get("SLURM_JOB_ID"),
           "partition": os.environ.get("SLURM_JOB_PARTITION"), "cuda_visible": os.environ.get("CUDA_VISIBLE_DEVICES"),
           "NVIDIA_TF32_OVERRIDE": os.environ.get("NVIDIA_TF32_OVERRIDE"),
           "JAX_DEFAULT_MATMUL_PRECISION": os.environ.get("JAX_DEFAULT_MATMUL_PRECISION"),
           "PAMWSL_PERCH_FP32": os.environ.get("PAMWSL_PERCH_FP32"), "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,uuid", "--format=csv,noheader"], capture_output=True,
                           text=True, timeout=30)
        rec["gpus"] = [x.strip() for x in r.stdout.strip().splitlines() if x.strip()]
    except Exception as ex:  # noqa: BLE001
        rec["gpus"] = [f"none ({type(ex).__name__})"]
    return rec


def write_json(p: Path, obj: Any) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"_tmp_{os.getpid()}_{p.name}")
    tmp.write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")
    os.replace(tmp, p)


def atomic_npz(p: Path, **arrays) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"_tmp_{os.getpid()}_{p.name}")
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrays)
    os.replace(tmp, p)


def heldout_access() -> None:
    """Declare this process a held-out stage (audit/splits.py refuses the audio of the 510 recordings otherwise). Worker
    processes inherit the setting."""
    os.environ["PAMWSL_TEST_RUN"] = "1"


def audio_path(key: str) -> str:
    p = str(L.anuraset_audio(key))
    if not os.path.exists(p):
        raise FileNotFoundError(p)
    return p


def mono(path: str, key: str, sr: int) -> np.ndarray:
    """dev_band run_band._mono with the 'direct' arm (the same loader as every transplant of the audit)."""
    from run_band import _mono

    return _mono(path, key, sr, {"kind": "direct"})


HELDOUT = RUNS / "heldout"          # the held-out run (510 pooled recipients, 5 FNJV donor rounds)
def donors(set_name: str, rounds: Sequence[int]) -> pd.DataFrame:
    if set_name == "heldout":
        p = HELDOUT / "plan" / "donors.csv"
    else:
        p = RUNS / ("dev_band" if set_name == "adev" else "dev_band_confirm") / "birdnet" / "donors.csv"
    d = pd.read_csv(p, keep_default_na=False, dtype={"key": str, "donor_key": str})
    d = d[(d["src"] == "fnjv") & (d["round"].astype(int).isin(list(rounds)))].copy()
    d["round"] = d["round"].astype(int)
    return d


def plan_keys(set_name: str) -> List[str]:
    if set_name == "heldout":
        return [str(x["key"]) for x in json.loads((HELDOUT / "plan" / "recipients.json").read_text())["pooled"]]
    root = RUNS / ("dev_band" if set_name == "adev" else "dev_band_confirm") / "birdnet"
    return [str(k) for k in json.loads((root / "plan.json").read_text(encoding="utf-8"))["keys"]]


def transplant(x: np.ndarray, d: np.ndarray, sr: int, rho_c: float = None) -> Dict[str, Any]:
    """The dev_band transplant (run_band.build_signals, op 'tp'): band H of the recipient x is replaced by band H of the
    length-matched donor d, gain G = sqrt(P_1-10k(recipient) / P_1-10k(donor)) so that the added band keeps the
    donor's own band-H-to-1-10-kHz ratio rho_d relative to the recipient.
    Energy-equalised variant (rho_c given): gain g_eq = sqrt(rho_c * P_1-10k(recipient) / P_H(donor)), so that the
    added band-H power equals rho_c times the recipient's 1-10 kHz power for EVERY donor (one common relative level).
    Returns the waveforms (float32) and the level bookkeeping."""
    import band_ops as B

    n = x.size
    f = np.fft.rfftfreq(n, 1.0 / sr)
    wH = B.partition_weights(f, EDGES5, sr / 2.0)[-1]
    X = np.fft.rfft(x)
    D = np.fft.rfft(B.fit_length(d, n))
    pref = B.ref_power(X, f)
    prd = max(B.ref_power(D, f), 1e-30)
    ph = max(float(np.sum(np.abs(wH * D) ** 2)), 1e-30)
    G = float(np.sqrt(pref / prd))
    out = {"pref_recipient": pref, "pref_donor": prd, "ph_donor": ph, "rho_d": ph / prd, "gain": G,
           "tp": np.fft.irfft(B.apply_op(X, wH, "tp", D=D, gain=G), n=n).astype(np.float32)}
    if rho_c is not None:
        g = float(np.sqrt(rho_c * pref / ph))
        out["gain_eq"] = g
        out["gain_change_db"] = float(20 * np.log10(g / G))
        out["tp_eq"] = np.fft.irfft(B.apply_op(X, wH, "tp", D=D, gain=g), n=n).astype(np.float32)
    return out


# ---------------------------------------------------------------------------------------------- encoders
def init_args(enc: str):
    from pamwsl.paths import load_paths

    paths = load_paths(None)
    e = ucfg()["encoders"][enc]
    if e.get("perch"):
        return (str(paths[e["model_key"]]), e.get("model_sha256"), 1, None, "perch2", int(e["microbatch"]))
    return (str(paths[e["model_key"]]), e["model_sha256"], int(e["num_threads"]), e["max_batch"])


def init_encoder(enc: str) -> None:
    """Load the encoder into this process (pamwsl.birdnet.init_extract_worker, as every embedding stage of the audit)."""
    from pamwsl.birdnet import init_extract_worker

    if enc == "perch2n":
        from devu_native import use_native_validation

        use_native_validation()
    init_extract_worker(*init_args(enc))


def embed(y: np.ndarray, enc: str, where: str = ""):
    """(emb [W, dim] float32, starts, ends) of one waveform at the encoder rate (dev_band run_band.emb_task)."""
    import torch

    import pamwsl.birdnet as bn

    emb = bn._WORKER_EMBEDDER
    if emb is None:
        raise RuntimeError("encoder not initialised")
    t = torch.from_numpy(np.ascontiguousarray(y, np.float32)).reshape(1, -1)
    if enc == "perch2n":
        from devu_native import perch_native, validate_native

        e, s, nd, _ = perch_native(emb, t, SR[enc])
        e = np.asarray(e, np.float32)
        validate_native(e, s, nd, dim=emb.dim, where=where)
    else:
        from pamwsl.audio import birdnet_batch

        batch, s, nd = birdnet_batch(t, SR[enc])
        e = np.asarray(emb.embed(batch), np.float32)
        bn.validate_segments(e, s, nd, dim=emb.dim, where=where)
    return e, np.asarray(s), np.asarray(nd)


def bag24(E, W, b):
    """The same pooled score without clipping (log space, as groupfold_clip.bag): logit = log sum p^2 - log(sum p(1-p)
    + eps). Returns (K2: eps = 1e-8, K4: eps = 0)."""
    from scipy.special import logsumexp
    L = E.astype(np.float64) @ W.T + b
    lp, lq = -np.logaddexp(0, -L), -np.logaddexp(0, L)
    a, c = logsumexp(2 * lp, 0), logsumexp(lp + lq, 0)
    return a - np.logaddexp(c, np.log(1e-8)), a - c


def boot_weights(n: int, B_: int, seed: int) -> np.ndarray:
    """[B, n] recipient multiplicities: default_rng(seed).integers(0, n, (B, n)) (cluster_boot_dev.rec_weights
    'recording' / freq_xai_lib.boot_counts construction)."""
    idx = np.random.default_rng(int(seed)).integers(0, n, size=(int(B_), int(n)))
    return np.stack([np.bincount(r, minlength=n) for r in idx]).astype(np.float64)


def ci(b) -> List[float]:
    b = np.asarray(b, np.float64)
    b = b[np.isfinite(b)]
    return [float(x) for x in np.percentile(b, [2.5, 97.5])]


def p_two_sided(b) -> float:
    """Two-sided bootstrap p (+1 rule): 2 * min(share <= 0, share >= 0)."""
    b = np.asarray(b, np.float64)
    b = b[np.isfinite(b)]
    lo = (1 + np.sum(b <= 0)) / (1 + b.size)
    hi = (1 + np.sum(b >= 0)) / (1 + b.size)
    return float(min(1.0, 2 * min(lo, hi)))
