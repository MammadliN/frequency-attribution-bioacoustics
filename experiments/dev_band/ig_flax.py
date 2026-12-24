#!/usr/bin/env python
"""Integrated Gradients over band gains for Perch 2.0 through the official Flax code (dev_band).

The TF SavedModel refuses gradients (jax2tf export without `with_gradient`). The Flax reconstruction
used by experiments/native_input/anat_ft_perch.py (official google-research/perch code @268825b95907 + official
encoder weights exported from the SavedModel, both read only) is differentiable; its embeddings are close to, not
identical with, the SavedModel ones (native_input README: median cosine > 0.99). Parity is measured here per window
against our own SavedModel embeddings (dev_band emb/clean_shap_31) and written next to the result.

IG: x(alpha) = sum_k alpha_k * band_k(window) (5 soft bands, partition of unity, baseline alpha = 0 = silence),
target z_t = U_t . e(x) + b_t for seed-averaged bce/best_micro heads of `full` and the positive-control arm
(a single 5-s window is a bag of one; lin pooling then returns the instance logit). Midpoint rule, M steps.
One window per A-dev recording (same draw as run_band.stage_ig), clean and planted-cue audio.
Env: anat_jax. Output: <runs>/dev_band/perch2n/analysis/ig.npz (+ ig_flax.json).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parents[1]
for _p in (str(CODE_ROOT), str(HERE), str(CODE_ROOT / "experiments" / "dev_used")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
# TF32 off: JAX precision 'highest' before jax is imported;
# trunk() refuses without the f32 environment; every part json records the precision, merge refuses a mix.
from audit import precision as _P32  # noqa: E402
_P32.jax_env_at_import("ig_flax")

import numpy as np  # noqa: E402

import band_ops as B  # noqa: E402
from pamwsl.paths import path_of  # noqa: E402  (paths from configs/paths.yaml)

PERCH_SRC = path_of("perch_flax_root", "google_perch_official_268825b95907")     # read only
WEIGHTS = path_of("perch_flax_root", "perch2_official_encoder_weights.npz")
WEIGHTS_SHA256 = "c2bbeb6bdd5fcaa8711e25049abfcfec6ffbee3f3151aaa84dd0f17d4d0b8858"
N_IN = 160000
# The official SimpleMelspec takes jnp.sqrt(re^2 + im^2); where a bin of one
# frame is exactly 0 (float32), d sqrt/dm = inf and the gradient of the whole window becomes NaN (first IG run:
# 435 of 500 windows). The safe frontend floors the squared magnitude at MAG2_FLOOR before the sqrt (|X| >= 1e-12).
# Forward change <= 1e-12 per bin, far below the log floor 1e-5; measured per run (frontend_parity in ig_flax.json).
MAG2_FLOOR = 1e-24
# Geometric grid (ig_path_check.py, 6 windows): uniform midpoint steps miss completeness
# because of the log floor near silence (median rel. error 0.71 at 64 steps); a geometric grid from GEOM_T0 to 1 with
# the trapezoid rule brings it to 0.16 (32 nodes) and 0.036 (64 nodes); f(GEOM_T0) = f(0) exactly on those windows.
GEOM_T0 = 1e-6


def geom_trapezoid(K: int):
    """Nodes t_k = geomspace(GEOM_T0, 1, K) and trapezoid weights (same as ig_path_check.geom_trapezoid)."""
    t = np.geomspace(GEOM_T0, 1.0, K)
    w = np.zeros(K)
    d = np.diff(t)
    w[:-1] += d / 2
    w[1:] += d / 2
    return t, w


def trunk(safe_sqrt: bool = True, return_both: bool = False):
    """Same construction as native_input/anat_ft_perch.trunk (copied, not imported: that folder is not in this copy).

    safe_sqrt=True uses SafeSimpleMelspec (see MAG2_FLOOR). return_both=True also returns the original-frontend
    embed function, for the forward parity check."""
    h = hashlib.sha256()
    with open(WEIGHTS, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    if h.hexdigest() != WEIGHTS_SHA256:
        raise SystemExit("Perch Flax weights sha256 mismatch")
    sys.path.insert(0, str(PERCH_SRC))
    import jax
    _P32.jax_highest(jax, "ig_flax.trunk")      # float32 matmul / conv before the first jit (fail closed)
    import jax.numpy as jnp
    from chirp.models import efficientnet, frontend
    from flax import linen as nn
    from flax.traverse_util import unflatten_dict

    if jax.default_backend() != "gpu":
        raise RuntimeError("JAX GPU backend required")
    from chirp import signal as chirp_signal

    class SafeSimpleMelspec(frontend.SimpleMelspec):
        """chirp SimpleMelspec.__call__ (@268825b95907, read only) copied line by line; the only change is the floor
        on the squared magnitude before jnp.sqrt (power = 1.0 only)."""

        @nn.compact
        def __call__(self, inputs, train: bool = True):
            assert self.power == 1.0
            flat_inputs = jnp.reshape(inputs, (-1,) + inputs.shape[-1:] + (1,))
            framed = jax.lax.conv_general_dilated_patches(flat_inputs, (self.kernel_size,), (self.stride,), "SAME",
                                                          dimension_numbers=("NTC", "OIT", "NTC"))
            window = jnp.hanning(self.kernel_size)
            window *= 1.0 / window.sum()
            windowed = window[jnp.newaxis, jnp.newaxis, :] * framed
            stfts = jnp.fft.rfft(windowed, n=self.nfft, axis=-1)
            mags = stfts.real ** 2 + stfts.imag ** 2
            mags = jnp.sqrt(jnp.maximum(mags, MAG2_FLOOR))
            n_bins = mags.shape[-1]
            mel_matrix = chirp_signal.linear_to_mel_weight_matrix(
                num_mel_bins=self.features, num_spectrogram_bins=n_bins, sample_rate=self.sample_rate,
                lower_edge_hertz=self.freq_range[0], upper_edge_hertz=self.freq_range[1])
            output = mags @ mel_matrix
            output = jnp.reshape(output, inputs.shape[:-1] + output.shape[-2:])
            return self._magnitude_scale(output)

    fkw = dict(features=128, stride=320, kernel_size=640, sample_rate=32000, freq_range=(60, 16000),
               power=1.0, scaling_config=frontend.LogScalingConfig(floor=1e-5, offset=0.0, scalar=0.1), nfft=1024)
    front_orig = frontend.SimpleMelspec(**fkw)
    front = SafeSimpleMelspec(**fkw) if safe_sqrt else front_orig
    efficientnet.op_sets["anat_swish"] = dataclasses.replace(efficientnet.op_sets["default"], activation=nn.swish)
    net = efficientnet.EfficientNet(efficientnet.EfficientNetModel.B3, include_top=False, op_set="anat_swish")
    flat = {}
    with np.load(WEIGHTS, allow_pickle=False) as src:
        assert len(src.files) == 494
        for name in src.files:
            t = name.split(".")
            assert t[0] in ("params", "batch_stats") and t[1:3] == ["embedding_model", "backbone"], name
            flat[(t[0], *t[3:])] = jnp.asarray(np.asarray(src[name]))
    assert Counter(k[0] for k in flat) == {"params": 338, "batch_stats": 156}
    v = unflatten_dict(flat)
    fvars = front.init(jax.random.PRNGKey(0), jnp.zeros((1, N_IN), jnp.float32), train=False)
    fvars_orig = front_orig.init(jax.random.PRNGKey(0), jnp.zeros((1, N_IN), jnp.float32), train=False)

    def _embed(fr, fv, x):
        spec = fr.apply(fv, x, train=False)
        z = net.apply({"params": v["params"], "batch_stats": v["batch_stats"]}, spec[..., None], train=False)
        return jnp.mean(z, axis=(1, 2))

    def embed(x):
        return _embed(front, fvars, x)

    if return_both:
        return jax, jnp, embed, (lambda x: _embed(front_orig, fvars_orig, x))
    return jax, jnp, embed


def main() -> int:
    import argparse

    import torch
    import yaml

    import pamwsl.birdnet as bn
    from devu_audio import add_plant, arm_audio
    from pamwsl.paths import load_paths
    from pamwsl.perch import native_perch_batch

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1, help="split the keys round-robin over N array tasks")
    ap.add_argument("--shard", type=int, default=-1, help="this task's shard (default: SLURM_ARRAY_TASK_ID, else 0)")
    ap.add_argument("--merge", action="store_true", help="merge the shard files into analysis/ig.npz + ig_flax.json")
    ap.add_argument("--unsafe-sqrt", action="store_true", help="original frontend (reproduces the NaN of the first IG run)")
    ap.add_argument("--steps", type=int, default=0, help="IG steps M (default: config ig.steps); 32 in the rerun")
    ap.add_argument("--out", default="analysis", help="output folder under <runs>/dev_band/perch2n (default analysis)")
    ap.add_argument("--grid", choices=["midpoint", "geom"], default="midpoint",
                    help="quadrature: uniform midpoint (default) or geometric trapezoid from 1e-6")
    a = ap.parse_args()
    cfg = B.expand_cfg(yaml.safe_load(open(a.config)))
    ucfg = yaml.safe_load(open(CODE_ROOT / cfg["devu_config"]))
    paths = load_paths(None)
    root = Path(paths["runs_root"]) / cfg["experiment"] / "perch2n"
    plan = json.loads((root / "plan.json").read_text())
    keys = plan["keys"][: a.limit] if a.limit else plan["keys"]
    an = root / a.out
    if a.grid == "geom" and an.resolve() == (root / "analysis").resolve():
        raise SystemExit("refusing to write a geometric-grid run into analysis/ (use a new analysis_ig* folder)")
    an.mkdir(parents=True, exist_ok=True)
    parts_dir = an / "ig_parts"
    if a.merge:
        return merge(an, parts_dir, a.nshards, len(keys))
    shard = a.shard if a.shard >= 0 else int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
    if a.nshards > 1:
        keys = keys[shard::a.nshards]
    import devu_work as work
    from pamwsl.species import get_species_set

    _, val, _ = work.load_tables(paths, get_species_set(cfg["species_set"]), check_audio=False)
    apath = dict(zip(val["key"].astype(str), val["audio_path"].astype(str)))
    p = ucfg["plant"]
    plant = {"band_hz": list(p["band_hz"]), "ref_band_hz": list(p["ref_band_hz"]), "order": int(p["order"]),
             "seed": int(p["seed"]), "level_db": float(cfg["pc_level_db"])}
    hdir = Path(cfg["u_runs"]["perch2n"]) / "heads"
    arms = ["full", cfg["pc_heads"]]
    U, bvec = [], []
    for arm in arms:
        Ws, bs = [], []
        for sd in cfg["seeds"]:
            st = torch.load(hdir / f"{arm}__bce__s{sd}" / "best_micro.pt", map_location="cpu", weights_only=True)
            Ws.append(st["linear.weight"].numpy())
            bs.append(st["linear.bias"].numpy())
        U.append(np.mean(Ws, 0))
        bvec.append(np.mean(bs, 0))
    U = np.concatenate(U).astype(np.float32)
    bvec = np.concatenate(bvec).astype(np.float32)
    T = U.shape[0]
    jax, jnp, embed, embed_orig = trunk(safe_sqrt=not a.unsafe_sqrt, return_both=True)
    emb_orig_fn = jax.jit(embed_orig)
    Uj = jnp.asarray(U)

    def total(alpha, bands):
        e = embed(alpha @ bands)
        return jnp.sum(e * Uj)

    grad_fn = jax.jit(jax.grad(total))
    emb_fn = jax.jit(embed)
    M = int(a.steps) if a.steps else int(cfg["ig"]["steps"])
    if a.grid == "geom":
        ts, wts = geom_trapezoid(M)
    else:
        ts, wts = (np.arange(M) + 0.5) / M, np.full(M, 1.0 / M)
    sr = 32000
    out = {"keys": [], "recip": [], "ig": [], "z1": [], "z0": [], "cos_flax_tf": [], "dz_flax_tf": [], "dz_safe_orig": []}
    t0 = time.perf_counter()
    for i, k in enumerate(keys):
        m, _ = arm_audio(Path(apath[k]), k, sr, {"kind": "direct"})
        x = m.reshape(-1).numpy().astype(np.float64)
        widx = None
        for recip in ("clean", "cue"):
            y = x if recip == "clean" else add_plant(x, sr, k, plant)[0]
            batch, _, _, _ = native_perch_batch(y.astype(np.float32), sr, short_rule="tile")
            if widx is None:
                widx = int(np.random.default_rng(B.seed_of("igwin", k)).integers(len(batch)))
            w = batch[widx].astype(np.float64)
            f = np.fft.rfftfreq(w.size, 1.0 / sr)
            Wp = B.partition_weights(f, cfg["edges_hz"], sr / 2.0)
            Xw = np.fft.rfft(w)
            bands = jnp.asarray(np.stack([np.fft.irfft(Xw * Wp[j], n=w.size) for j in range(Wp.shape[0])]).astype(np.float32))
            Kb = bands.shape[0]
            g = np.zeros((T, Kb))
            for tt, ww in zip(ts, wts):
                g += ww * np.asarray(grad_fn(jnp.full((T, Kb), tt, jnp.float32), bands))
            e1 = np.asarray(emb_fn(jnp.sum(bands, 0, keepdims=True)))[0]
            e0 = np.asarray(emb_fn(jnp.zeros((1, N_IN), jnp.float32)))[0]
            out["keys"].append(k)
            out["recip"].append(recip)
            out["ig"].append(g.astype(np.float32))
            out["z1"].append((U @ e1 + bvec).astype(np.float32))
            out["z0"].append((U @ e0 + bvec).astype(np.float32))
            # forward parity of the safe frontend vs the official one on the full window (head logits)
            eo = np.asarray(emb_orig_fn(jnp.sum(bands, 0, keepdims=True)))[0]
            out["dz_safe_orig"].append(float(np.max(np.abs(U @ e1 - U @ eo))))
            pf = root / "emb" / "clean_shap_31" / f"{k}.npz"
            if recip == "clean" and pf.exists():   # parity with the TF SavedModel embedding of the same window
                etf = bn.load_npz(pf)[0][widx]
                out["cos_flax_tf"].append(float(e1 @ etf / (np.linalg.norm(e1) * np.linalg.norm(etf))))
                out["dz_flax_tf"].append(float(np.max(np.abs(U @ e1 - U @ etf))))
        if i % 50 == 0:
            print(f"[{time.strftime('%H:%M:%S')}] IG {i}/{len(keys)} {time.perf_counter() - t0:.0f}s", flush=True)
    igs = np.stack(out["ig"])
    info = {"route": "Flax reconstruction (official perch code @268825b95907 + exported weights)", "steps": M,
            "grid": a.grid,
            "frontend": "official SimpleMelspec" if a.unsafe_sqrt else f"SafeSimpleMelspec (squared magnitude floored at {MAG2_FLOOR:g})",
            "n_windows": len(out["keys"]), "n_windows_with_nan": int(np.isnan(igs).reshape(len(igs), -1).any(1).sum()),
            "n_parity": len(out["cos_flax_tf"]), "cos_flax_tf": out["cos_flax_tf"], "dz_flax_tf": out["dz_flax_tf"],
            "dz_safe_vs_official_frontend": out["dz_safe_orig"], "seconds": time.perf_counter() - t0,
            "shard": shard, "nshards": a.nshards, "job": os.environ.get("SLURM_JOB_ID", ""),
            "precision": _P32.provenance()}
    if a.nshards > 1:
        parts_dir.mkdir(parents=True, exist_ok=True)
        stem = parts_dir / f"ig_part_{shard:02d}_of_{a.nshards:02d}"
        np.savez_compressed(f"{stem}.npz", keys=np.array(out["keys"]), recip=np.array(out["recip"]), ig=igs,
                            z1=np.stack(out["z1"]), z0=np.stack(out["z0"]), arms=np.array(arms))
        Path(f"{stem}.json").write_text(json.dumps(info))
        print(json.dumps({k: v for k, v in info.items() if not isinstance(v, list)}), flush=True)
        return 0
    np.savez_compressed(an / "ig.npz", keys=np.array(out["keys"]), recip=np.array(out["recip"]), ig=igs,
                        z1=np.stack(out["z1"]), z0=np.stack(out["z0"]), arms=np.array(arms))
    (an / "ig_flax.json").write_text(json.dumps(summarise([info]), indent=1))
    print(json.dumps(summarise([info])), flush=True)
    return 0


def summarise(infos):
    cos = [c for i in infos for c in i["cos_flax_tf"]]
    dz = [d for i in infos for d in i["dz_flax_tf"]]
    dso = [d for i in infos for d in i["dz_safe_vs_official_frontend"]]
    return {"route": infos[0]["route"], "steps": infos[0]["steps"], "grid": infos[0].get("grid", "midpoint"),
            "frontend": infos[0]["frontend"],
            "n_windows": sum(i["n_windows"] for i in infos), "n_windows_with_nan": sum(i["n_windows_with_nan"] for i in infos),
            "n_parity": len(cos), "cos_flax_tf_median": float(np.median(cos)), "cos_flax_tf_min": float(np.min(cos)),
            "max_abs_dlogit_flax_tf_median": float(np.median(dz)), "max_abs_dlogit_flax_tf_max": float(np.max(dz)),
            "max_abs_dlogit_safe_vs_official_frontend_max": float(np.nanmax(dso)),
            "max_abs_dlogit_safe_vs_official_frontend_median": float(np.nanmedian(dso)),
            "seconds": float(sum(i["seconds"] for i in infos)), "jobs": sorted({i["job"] for i in infos}),
            "nshards": infos[0]["nshards"],
            "precision": sorted({json.dumps(i.get("precision"), sort_keys=True) for i in infos})}


def merge(an: Path, parts_dir: Path, nshards: int, n_keys: int) -> int:
    """Concatenate ig_part_XX_of_NN.npz into <an>/ig.npz (refuses if a part is missing or a key is duplicated)."""
    import numpy as np
    files = [parts_dir / f"ig_part_{s:02d}_of_{nshards:02d}" for s in range(nshards)]
    missing = [str(f) for f in files if not Path(f"{f}.npz").exists()]
    if missing:
        raise SystemExit(f"missing shard files: {missing}")
    zs = [np.load(f"{f}.npz", allow_pickle=True) for f in files]
    infos = [json.loads(Path(f"{f}.json").read_text()) for f in files]
    bad = [str(f) for f, i in zip(files, infos)
           if (i.get("precision") or {}).get("jax_default_matmul_precision") != "highest"]
    if bad:   # never merge a part computed at another JAX precision (or without the record)
        raise SystemExit(f"parts without jax_default_matmul_precision=highest: {bad}")
    keys = np.concatenate([z["keys"] for z in zs])
    recip = np.concatenate([z["recip"] for z in zs])
    pairs = list(zip(keys.tolist(), recip.tolist()))
    if len(set(pairs)) != len(pairs) or len(set(keys.tolist())) != n_keys:
        raise SystemExit(f"bad merge: {len(set(keys.tolist()))} keys vs plan {n_keys}, {len(pairs) - len(set(pairs))} duplicates")
    arms = zs[0]["arms"]
    np.savez_compressed(an / "ig.npz", keys=keys, recip=recip, ig=np.concatenate([z["ig"] for z in zs]),
                        z1=np.concatenate([z["z1"] for z in zs]), z0=np.concatenate([z["z0"] for z in zs]), arms=arms)
    info = summarise(infos)
    (an / "ig_flax.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
