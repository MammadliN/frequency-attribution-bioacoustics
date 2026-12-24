#!/usr/bin/env python
"""Development study: Perch 2.0 fine-tuned on FNJV training audio (partial / full).

    python experiments/dev_rev/ft_rev.py --stages PREP,VARIANTS            (CPU; any env with torchaudio: anat_jax)
    python experiments/dev_rev/ft_rev.py --stages PARITY --embedder flax   (GPU, anat_jax)
    python experiments/dev_rev/ft_rev.py --stages TRAIN,SCORE --family perch_partial   (GPU, anat_jax)
    python experiments/dev_rev/ft_rev.py --stages ANALYZE --family perch_partial       (CPU)

Model: the official Flax reconstruction of Perch 2.0 used by native_input/anat_ft_perch.py (google-research/perch
@268825b95907 + the exported SavedModel encoder weights, sha256 checked; constants imported from anat_ft_perch,
whose module import also sets the deterministic XLA flags before JAX is imported). Embedding = spatial mean of the
EfficientNet-B3 output (1536-d), BatchNorm statistics fixed (train=False) in every mode, as in native_input.
Head: one linear layer 1536 -> 15 (Glorot-uniform, zero bias) = the frozen study's LinearMIL head, lin pooling over
the recording's native 5-s windows. partial = MBConv_24, MBConv_25, Head_0 trainable (29 tensors; native_input A2
"partial" = "last two blocks"); full = all 338 encoder tensors. Gradients are taken only w.r.t. the trainable
tensors (frozen tensors enter the jitted step as a separate argument). Recipe: config_ft.yaml `recipe.perch`.
Everything else (tables, guards, bags, loop, variants, read-out): ft_common.py.
"""

from __future__ import annotations

import dataclasses
import os
import pickle
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ft_common as F  # noqa: E402

PERCH_FAMILIES = ("perch_partial", "perch_full")
_P: Dict[str, Any] = {}
_F: Dict[str, Any] = {}


def _hide_tf_gpus() -> None:
    """TensorFlow (imported by the chirp code) must not take the GPU from JAX (GPU server: TF has no kernels for its GPUs)."""
    if os.environ.get("REFFT_HIDE_TF_GPU", "1") != "1":
        return
    try:
        import tensorflow as tf  # type: ignore

        tf.config.set_visible_devices([], "GPU")
    except Exception:  # noqa: BLE001  (TF absent or already initialised: nothing to hide)
        pass


def perch_parts() -> Dict[str, Any]:
    """Front end, network and pretrained variables of the Perch 2.0 Flax reconstruction (built once per process).
    Same construction and assertions as native_input/anat_ft_perch.trunk; front end and network are kept separate so
    that the spectrogram can be an input (XAI)."""
    if _P:
        return _P
    import anat_ft_perch as AP          # sets XLA_FLAGS (deterministic ops) before jax is imported

    _hide_tf_gpus()
    if F.sha256_file(AP.WEIGHTS) != AP.WEIGHTS_SHA256:
        raise SystemExit("Perch Flax weights sha256 mismatch")
    if str(AP.PERCH_SRC) not in sys.path:
        sys.path.insert(0, str(AP.PERCH_SRC))
    import jax
    from audit import precision as P32      # float32 before the first jit, checked
    prec = P32.jax_highest(jax, "ft_rev.perch_parts")
    import jax.numpy as jnp
    from chirp.models import efficientnet, frontend
    from flax import linen as nn
    from flax.traverse_util import flatten_dict, unflatten_dict

    if jax.default_backend() != "gpu" and os.environ.get("REFFT_ALLOW_CPU") != "1":
        raise RuntimeError("JAX GPU backend required (set REFFT_ALLOW_CPU=1 to score on CPU)")
    front = frontend.SimpleMelspec(features=128, stride=320, kernel_size=640, sample_rate=32000, freq_range=(60, 16000),
                                   power=1.0, scaling_config=frontend.LogScalingConfig(floor=1e-5, offset=0.0, scalar=0.1),
                                   nfft=1024)
    efficientnet.op_sets["anat_swish"] = dataclasses.replace(efficientnet.op_sets["default"], activation=nn.swish)
    net = efficientnet.EfficientNet(efficientnet.EfficientNetModel.B3, include_top=False, op_set="anat_swish")
    flat = {}
    with np.load(AP.WEIGHTS, allow_pickle=False) as src:
        assert len(src.files) == 494
        for name in src.files:
            t = name.split(".")
            assert t[0] in ("params", "batch_stats") and t[1:3] == ["embedding_model", "backbone"], name
            a = np.asarray(src[name])
            assert a.dtype == np.float32 and np.isfinite(a).all(), name
            flat[(t[0], *t[3:])] = jnp.asarray(a)
    assert Counter(k[0] for k in flat) == {"params": 338, "batch_stats": 156}
    v = unflatten_dict(flat)
    bstats = v["batch_stats"]
    fvars = front.init(jax.random.PRNGKey(0), jnp.zeros((1, F.WIN), jnp.float32), train=False)

    def spec_fn(x):
        return front.apply(fvars, x, train=False)

    def embed_spec(params, spec):
        z = net.apply({"params": params, "batch_stats": bstats}, spec[..., None], train=False)
        return jnp.mean(z, axis=(1, 2))

    def embed(params, x):
        return embed_spec(params, spec_fn(x))

    _P.update(jax=jax, jnp=jnp, flatten_dict=flatten_dict, unflatten_dict=unflatten_dict, params=v["params"],
              spec_fn=spec_fn, embed_spec=embed_spec, embed=embed, AP=AP, weights_sha256=AP.WEIGHTS_SHA256,
              precision=prec)
    return _P


def split_params(mode: str):
    """(trainable encoder tree, frozen encoder tree, names of trainable tensors)."""
    P = perch_parts()
    AP = P["AP"]
    flat = P["flatten_dict"](P["params"])
    sel = {p: (mode == "full" or p[0] in AP.PARTIAL_BLOCKS) for p in flat}
    if sum(sel.values()) != AP.EXPECTED[mode]:
        raise ValueError(f"{sum(sel.values())} trainable tensors, expected {AP.EXPECTED[mode]}")
    tr = P["unflatten_dict"]({p: a for p, a in flat.items() if sel[p]})
    fr = P["unflatten_dict"]({p: a for p, a in flat.items() if not sel[p]}) if mode == "partial" else {}
    return tr, fr, sorted("/".join(p) for p, on in sel.items() if on)


def _merge(enc_tr, frozen):
    P = perch_parts()
    if not frozen:
        return enc_tr
    f = P["flatten_dict"](frozen)
    f.update(P["flatten_dict"](enc_tr))
    return P["unflatten_dict"](f)


def _inst_logits(tr, frozen, x):
    P = perch_parts()
    return P["embed"](_merge(tr["enc"], frozen), x) @ tr["head"]["W"] + tr["head"]["b"]


def logits_fn():
    """One jitted function for every Perch model of the process (params are arguments -> compiled once per shape)."""
    if "logits" not in _F:
        P = perch_parts()
        _F["logits"] = P["jax"].jit(_inst_logits)
    return _F["logits"]


def padded_call(fn, x: np.ndarray, bs: int) -> np.ndarray:
    """fn on fixed-size chunks (last chunk padded with copies of its last row; padding rows dropped)."""
    out = []
    for i in range(0, len(x), bs):
        part = np.ascontiguousarray(x[i:i + bs], np.float32)
        n = len(part)
        if n < bs:
            part = np.concatenate([part, np.repeat(part[-1:], bs - n, axis=0)])
        out.append(np.asarray(fn(part), np.float32)[:n])
    return np.concatenate(out) if out else np.zeros((0, 0), np.float32)


class PerchEngine:
    framework = "jax"

    def __init__(self, mode: str, seed: int, recipe: Mapping[str, Any], n_classes: int, seed_base: int, family: str):
        import optax

        P = perch_parts()
        jax, jnp = P["jax"], P["jnp"]
        self.jax, self.jnp, self.mode, self.family = jax, jnp, mode, family
        self.recipe = dict(recipe)
        self.B, self.M, self.C = int(recipe["bags_per_batch"]), int(recipe["windows_per_bag"]), int(n_classes)
        self.bs = int(recipe["score_batch"])
        enc_tr, self.frozen, self.trainable_names = split_params(mode)
        key = jax.random.PRNGKey(F.derive_seed(seed_base, "init", seed))
        W = jax.nn.initializers.glorot_uniform()(key, (1536, self.C), jnp.float32)
        tr = {"enc": enc_tr, "head": {"W": W, "b": jnp.zeros((self.C,), jnp.float32)}}
        labels = {"enc": jax.tree_util.tree_map(lambda _: "enc", enc_tr),
                  "head": jax.tree_util.tree_map(lambda _: "head", tr["head"])}
        eps, wd = float(recipe["adam_eps"]), float(recipe["weight_decay"])
        self.opt = optax.multi_transform({"enc": optax.adamw(float(recipe["encoder_lr"]), eps=eps, weight_decay=wd),
                                          "head": optax.adamw(float(recipe["head_lr"]), eps=eps, weight_decay=wd)},
                                         labels)
        self.tr, self.opt_state = tr, self.opt.init(tr)
        self.factor = 1.0
        B, M, C, clip, opt = self.B, self.M, self.C, float(recipe["grad_clip"]), self.opt

        def loss_fn(tr, frozen, x, mask, y, w):
            z = _inst_logits(tr, frozen, x).reshape(B, M, C)
            bag = F.masked_lin_pool_logit(jnp, jax.nn.sigmoid, z, mask)
            lb = optax.sigmoid_binary_cross_entropy(bag, y).mean(1)
            return (lb * w).sum() / w.sum()

        def step(tr, opt_state, frozen, x, mask, y, w, factor):
            loss, g = jax.value_and_grad(loss_fn)(tr, frozen, x, mask, y, w)
            g, _ = optax.clip_by_global_norm(clip).update(g, None)
            upd, opt_state = opt.update(g, opt_state, tr)
            upd = jax.tree_util.tree_map(lambda u: u * factor, upd)
            return optax.apply_updates(tr, upd), opt_state, loss

        self._step = jax.jit(step)
        self.n_trainable_encoder = int(sum(int(a.size) for a in jax.tree_util.tree_leaves(enc_tr)))

    def set_factor(self, f: float) -> None:
        self.factor = float(f)

    def train_step(self, x, mask, y, w, step) -> float:  # noqa: ARG002
        jnp = self.jnp
        self.tr, self.opt_state, loss = self._step(self.tr, self.opt_state, self.frozen, jnp.asarray(x),
                                                   jnp.asarray(mask, jnp.float32), jnp.asarray(y), jnp.asarray(w),
                                                   jnp.asarray(self.factor, jnp.float32))
        v = float(loss)
        if not np.isfinite(v):
            raise FloatingPointError("non-finite training loss")
        return v

    def score(self, x: np.ndarray) -> np.ndarray:
        fn = logits_fn()
        return padded_call(lambda b: fn(self.tr, self.frozen, b), x, self.bs)

    def write_weights(self, d: Path, meta: Dict[str, Any]) -> None:
        d = Path(d)
        d.mkdir(parents=True, exist_ok=True)
        payload = {"enc_trainable": self.jax.device_get(self.tr["enc"]), "head": self.jax.device_get(self.tr["head"]),
                   "mode": self.mode, "trainable_names": self.trainable_names}
        tmp = d / f"weights.pkl.tmp{os.getpid()}"
        tmp.write_bytes(pickle.dumps(payload, protocol=5))
        os.replace(tmp, d / "weights.pkl")
        F.write_json(d / "model.json", dict(meta, weights="weights.pkl", weights_sha256=F.sha256_file(d / "weights.pkl"),
                                            framework="jax", sr=F.SR, window_samples=F.WIN,
                                            pretrained_sha256=perch_parts()["weights_sha256"],
                                            n_trainable_encoder=self.n_trainable_encoder,
                                            precision=perch_parts()["precision"]))

    def save_state(self, path: Path, st: Dict[str, Any]) -> None:
        tmp = Path(str(path) + f".tmp{os.getpid()}")
        tmp.write_bytes(pickle.dumps({"tr": self.jax.device_get(self.tr), "opt": self.jax.device_get(self.opt_state),
                                      "st": st}, protocol=5))
        os.replace(tmp, path)

    def load_state(self, path: Path) -> Dict[str, Any]:
        obj = pickle.loads(Path(path).read_bytes())                      # our own file
        self.tr, self.opt_state = self.jax.device_put(obj["tr"]), self.jax.device_put(obj["opt"])
        return obj["st"]


def perch_handle(ckpt: Path, meta: Mapping[str, Any]) -> Dict[str, Any]:
    """The load_handle() of a Perch checkpoint (see ft_common.load_handle)."""
    P = perch_parts()
    if meta.get("pretrained_sha256") != P["weights_sha256"]:
        raise ValueError("checkpoint was trained from other pretrained weights")
    payload = pickle.loads((Path(ckpt) / meta["weights"]).read_bytes())    # our own file (sha256 checked)
    _, frozen, names = split_params(payload["mode"])
    if names != payload["trainable_names"]:
        raise ValueError("trainable tensor set differs")
    jax, jnp = P["jax"], P["jnp"]
    tr = jax.device_put({"enc": payload["enc_trainable"], "head": payload["head"]})
    fn = logits_fn()
    bs = int(meta.get("recipe", {}).get("score_batch", 64))
    params = _merge(tr["enc"], frozen)
    spec_jit = jax.jit(P["spec_fn"])

    def score_from_frontend(spec):
        return P["embed_spec"](params, spec) @ tr["head"]["W"] + tr["head"]["b"]

    return {"score_fn": lambda x: padded_call(lambda b: fn(tr, frozen, b), np.asarray(x, np.float32), bs),
            "sr": F.SR, "window_samples": F.WIN, "species": meta.get("species"), "meta": dict(meta), "framework": "jax",
            "frontend": lambda x: np.asarray(spec_jit(jnp.asarray(x, jnp.float32))),
            "score_from_frontend": score_from_frontend, "params": {"tr": tr, "frozen": frozen}}


def pretrained_embed_fn(check_against_anat: bool = True) -> Tuple[Callable[[np.ndarray], np.ndarray], Dict[str, Any]]:
    """Embedding of the pretrained Flax trunk (parity with the stored SavedModel embeddings). With
    check_against_anat, our construction is compared with anat_ft_perch.trunk() on random windows (must match)."""
    P = perch_parts()
    jax = P["jax"]
    f0 = jax.jit(P["embed"])
    params = P["params"]

    def f(x):
        return f0(params, x)
    extra: Dict[str, Any] = {}
    if check_against_anat:
        T = P["AP"].trunk()
        g0 = jax.jit(T["embed"])
        x = np.random.default_rng(0).standard_normal((4, F.WIN)).astype(np.float32) * 0.05
        a, b = np.asarray(f(x)), np.asarray(g0(T["params"], x))
        extra["flax_vs_anat_trunk_max_abs"] = float(np.abs(a - b).max())
        if extra["flax_vs_anat_trunk_max_abs"] > 1e-4:
            raise RuntimeError(f"our Flax construction differs from anat_ft_perch.trunk: {extra}")
    return (lambda x: padded_call(f, x, 32)), extra


def make_engine(ctx: "F.FTContext", family: str, fam: Mapping[str, Any], seed: int):
    if family not in PERCH_FAMILIES:
        raise SystemExit(f"ft_rev.py trains {PERCH_FAMILIES}, not {family}")
    return PerchEngine(fam["mode"], seed, fam["recipe"], ctx.C, int(ctx.cfg["seed_base"]), family)


def main(argv=None) -> int:
    return F.driver(argv, PERCH_FAMILIES, make_engine, lambda d: F.load_model(d)[0], __doc__)


if __name__ == "__main__":
    sys.exit(main())
