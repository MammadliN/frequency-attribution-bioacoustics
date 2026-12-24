#!/usr/bin/env python
"""Gradient attributions of band H on the 500 modified held-out inputs of masking.py.

Same inputs, heads / checkpoints and read-outs as masking.py and band_combinations.py. With one gain per band the attribution
of band H is the sum over the H bands, i.e. ONE directional derivative along x_H = x - x without H:
  igS   Integrated Gradients from silence: x(t) = t x, integral of <grad f(t x), x_H> dt; the same integral along x is
        the completeness check
  gxi   gradient x input at the intact recording: <grad f(x), x_H>
  igR   Integrated Gradients whose reference is the recording without H: x(h) = x - x_H + h x_H (implementation check:
        by completeness this equals the removal effect f(x) - f(x - x_H))
64 geometric nodes from 1e-6 with trapezoid weights (ig_flax). Frozen Perch: Flax trunk of ig_flax.py; fine-tuned Perch:
the stored checkpoints behind the same front end with the floored magnitude. No training, no new donors.
"""
from __future__ import annotations
import argparse, sys, time
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "common")]
import tp_common as X
import masking as T
import band_combinations as S5
import numpy as np

OUT = X.OUT / "gradients"
NODES = 64
TOL = 0.05


def nodes():
    import ig_flax
    return ig_flax.geom_trapezoid(NODES)


def front_of(embed):
    c = dict(zip(embed.__code__.co_freevars, [q.cell_contents for q in embed.__closure__]))
    return lambda x: c["front"].apply(c["fvars"], x, train=False)


def signals(k, r, pre, drow, windows):
    """intact and band-H parts, cut into model windows [W, 160000] (float32)."""
    from pamwsl.perch import native_perch_batch
    mk, _, _ = T.unit_signals(k, r, 32000, pre["edges_hz"], drow[(k, r)])
    on = np.ones(int(pre["K"])); off = on.copy(); off[pre["groups"]["H"]] = 0.0
    x, lo = mk.apply(on), mk.apply(off)
    if windows == "all":
        cut = lambda y: native_perch_batch(y.astype(np.float32), 32000, short_rule="tile")[0]
        return cut(x), cut(lo), cut(x - lo)
    s, e = windows(k, mk.n)
    return tuple(y[s:e][None].astype(np.float32) for y in (x, lo, x - lo))


def frozen(a, pre, drow, us):
    import json
    import ig_flax, freq_xai_lib as F
    jax, jnp, embed = ig_flax.trunk(safe_sqrt=True)
    t, w = nodes()
    meta = json.loads((T.FX / a.model / "heads.json").read_text())
    j = {arm: [i for i, h in enumerate(meta) if (h["arm"], h["loss"], h["ck"]) == (arm, "bce", "best_micro")] for arm in ("full", "bm10")}
    rows = np.concatenate([np.arange(15) + 15 * i for i in j["full"] + j["bm10"]])
    hz = np.load(T.FX / a.model / "heads.npz"); W, b = hz["W"][rows].astype(np.float64), hz["b"][rows].astype(np.float64)
    jv = jax.jit(lambda x, v: jax.vmap(lambda u: jax.jvp(embed, (x,), (u,)), out_axes=(None, 0))(v))
    em = jax.jit(embed)
    out = OUT / a.model / "units"; lg = OUT / a.model / f"log_{a.shard}.log"
    todo = [u for u in us if not (out / f"{u[0]}__r{u[1]}.npz").exists()]
    X.log(lg, f"FROZEN shard {a.shard}/{a.nshards}: {len(todo)} inputs; {X.gpu_record()['gpus']}")

    def path(base, d, dirs, widx):
        """nodes of base + t d; dirs [D, W, n] -> f(t), directional derivatives, for the bag and for window widx."""
        nw = len(d); E, dE = [], []
        xs = lambda q: (base[None] + t[q, None, None].astype(np.float32) * d[None]).reshape(-1, d.shape[1])
        step = a.batch // nw
        for i in range(0, NODES, step):
            q = np.arange(i, min(i + step, NODES)); pad = step - len(q); q_ = np.r_[q, np.repeat(q[-1:], pad)]
            v = np.repeat(dirs[:, None], step, 1).reshape(len(dirs), -1, d.shape[1])
            e, g = jv(jnp.asarray(xs(q_)), jnp.asarray(v))
            E.append(np.asarray(e, np.float64).reshape(step, nw, -1)[:len(q)])
            dE.append(np.asarray(g, np.float64).reshape(len(dirs), step, nw, -1)[:, :len(q)])
        E, dE = np.concatenate(E), np.concatenate(dE, 1)                    # [T, W, D], [Q, T, W, D]
        L, dL = E @ W.T + b, dE @ W.T                                        # [T, W, O], [Q, T, W, O]
        z, g = F.bag_logits_lin(L, with_grad=True)
        zw, gw = F.bag_logits_lin(L[:, widx:widx + 1], with_grad=True)
        return (z, (g[None] * dL).sum(2)), (zw, (gw[None] * dL[:, :, widx:widx + 1]).sum(2))

    t0 = time.perf_counter()
    for n, (k, r) in enumerate(todo):
        x, lo, xh = signals(k, r, pre, drow, "all")
        ref = np.load(T.OUTA / a.model / "units" / f"{k}__r{r}" / "ref.npz"); widx = int(ref["widx"])
        pS = path(np.zeros_like(x), x, np.stack([xh, x]), widx)
        pR = path(lo, xh, np.stack([xh]), widx)
        e0, eh = np.asarray(em(jnp.zeros_like(jnp.asarray(x))), np.float64), np.asarray(em(jnp.asarray(lo)), np.float64)
        res = {}
        for u, sl, iS, iR in (("bag", slice(None), pS[0], pR[0]), ("win", slice(widx, widx + 1), pS[1], pR[1])):
            res.update({f"{u}_igS": w @ iS[1][0], f"{u}_igS_total": w @ iS[1][1], f"{u}_gxi": iS[1][0][-1], f"{u}_igR": w @ iR[1][0],
                        f"{u}_f1": iS[0][-1], f"{u}_f0": F.heads_bag_logits(e0[sl], W, b), f"{u}_fh": F.heads_bag_logits(eh[sl], W, b)})
        par = [float(np.abs(res[f"{u}_{q}"] - ref[f"{nm}_{u}"][rows]).max()) for u in ("bag", "win") for q, nm in (("f1", "tp"), ("fh", "hoff"))]
        if not (max(par) <= TOL and all(np.isfinite(v).all() for v in res.values())):
            X.log(lg, f"CHECK FAILED {k} r{r}: parity {par}"); raise RuntimeError("parity / finite")
        X.atomic_npz(out / f"{k}__r{r}.npz", parity=np.array(par), **{q: v.astype(np.float32) for q, v in res.items()})
        if n % 10 == 0 or n < 3:
            X.log(lg, f"  {n + 1}/{len(todo)} {time.perf_counter() - t0:.0f}s parity {max(par):.1e}")
    X.log(lg, f"done {time.perf_counter() - t0:.0f}s")


def finetuned(a, pre, drow, us):
    import ig_flax, ft_common, ft_rev, freq_xai_lib as F
    from pamwsl.windows import make_grid
    jax, jnp, embed = ig_flax.trunk(safe_sqrt=True); front = front_of(embed)
    spec, ft_root = T.fn_spec(a.model); sp = X.anura15(); t, w = nodes()
    P = ft_rev.perch_parts()
    f_ = lambda tr, fr, y: P["embed_spec"](ft_rev._merge(tr["enc"], fr), front(y)) @ tr["head"]["W"] + tr["head"]["b"]
    jv = jax.jit(lambda tr, fr, x, v: jax.vmap(lambda u: jax.jvp(lambda y: f_(tr, fr, y), (x,), (u,)), out_axes=(None, 0))(v))
    fw = jax.jit(f_)
    out = OUT / a.model / "fn"; lg = OUT / a.model / f"log_{a.shard}.log"; t0 = time.perf_counter()
    ck = [(arm, sd) for arm in ("full", "bm10") for sd in spec["seeds"]]
    if a.ckpts: ck = ck[:a.ckpts]
    need = lambda u: any(not (out / f"{m}__s{s}" / f"{u[0]}__r{u[1]}.npz").exists() for m, s in ck)
    us = [u for u in us if need(u)]
    X.log(lg, f"FT shard {a.shard}/{a.nshards}: {len(us)} inputs x {len(ck)} checkpoints; {X.gpu_record()['gpus']}")
    G = {}

    def win(k, n):
        if n not in G:
            G[n] = F.ScoreFnModel(lambda z: z, 32000, spec, sp, make_grid=make_grid).grid(n)
        return G[n][F.window_index(k, len(G[n]))]
    sig = [signals(k, r, pre, drow, win) for k, r in us]
    X.log(lg, f"  inputs prepared ({time.perf_counter() - t0:.0f}s)")
    tt = t[:, None].astype(np.float32)
    for arm, sd in ck:
        lab = f"{arm}__s{sd}"; h = ft_common.load_handle(str(Path(str(spec["ckpt"]).format(ft_root=ft_root, arm=arm, seed=sd))))
        tr, fr = h["params"]["tr"], h["params"]["frozen"]; worst = 0.0
        o = [list(map(str, h["species"])).index(s) for s in sp]
        for (k, r), (x, lo, xh) in zip(us, sig):
            p = out / lab / f"{k}__r{r}.npz"
            if p.exists():
                continue
            xs = np.concatenate([tt * x, lo + tt * xh])                                              # both paths, 2 x 64 nodes
            v = np.stack([np.repeat(xh, 2 * NODES, 0), np.repeat(x, 2 * NODES, 0)])
            z, g = jv(tr, fr, jnp.asarray(xs), jnp.asarray(v)); z, g = np.asarray(z, np.float64)[:, o], np.asarray(g, np.float64)[:, :, o]
            f0, fh = np.asarray(fw(tr, fr, jnp.asarray(np.concatenate([0 * x, lo]))), np.float64)[:, o]
            q = np.load(T.OUTA / a.model / "fn" / lab / p.name)
            par = [float(np.abs(z[NODES - 1] - q["tp"]).max()), float(np.abs(fh - q["hoff"]).max())]; worst = max(worst, *par)
            res = {"igS": w @ g[0, :NODES], "igS_total": w @ g[1, :NODES], "gxi": g[0, NODES - 1], "igR": w @ g[0, NODES:], "f1": z[NODES - 1], "f0": f0, "fh": fh}
            if not (max(par) <= TOL and all(np.isfinite(u).all() for u in res.values())):
                X.log(lg, f"CHECK FAILED {lab} {k} r{r}: parity {par}"); raise RuntimeError("parity / finite")
            X.atomic_npz(p, parity=np.array(par), **{n: u.astype(np.float32) for n, u in res.items()})
        X.log(lg, f"  {lab}: parity max {worst:.1e} ({time.perf_counter() - t0:.0f}s)")
    X.log(lg, "done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--ckpts", type=int, default=0)
    ap.add_argument("--batch", type=int, default=96)
    a = ap.parse_args()
    (finetuned if a.model in T.FT else frozen)(a, *S5.common(a))
