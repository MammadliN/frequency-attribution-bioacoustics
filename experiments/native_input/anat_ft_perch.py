"""Flax reconstruction of the Perch 2.0 encoder (native 5-s input at 32 kHz), used by ft_rev.py.

The TensorFlow SavedModel cannot be fine-tuned, so the encoder is the official Flax code of
google-research/perch at commit 268825b95907 (upstream library, put on sys.path, not modified) with the
official Perch 2.0 encoder weights exported from the SavedModel (perch2_official_encoder_weights.npz, 494
arrays, sha256 c2bbeb6b..., read only). Architecture: SimpleMelspec front end (128 mel,
stride 320, kernel 640, 32 kHz, 60-16000 Hz, power 1, nfft 1024, log scaling floor 1e-5 / offset 0 / scalar 0.1),
EfficientNet-B3 with swish, BatchNorm statistics fixed (train=False) in every mode, spatial mean -> 1536-d.
Partial = MBConv_24, MBConv_25, Head_0 (29 tensors); full = all 338 encoder tensors.
Deterministic XLA flags are set before JAX is imported.
"""

from __future__ import annotations

import dataclasses
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Dict

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))
from pamwsl.paths import path_of  # noqa: E402  (paths from configs/paths.yaml)
from pamwsl.provenance import sha256_file  # noqa: E402

_flags = os.environ.get("XLA_FLAGS", "")
for _f in ("--xla_gpu_deterministic_ops=true", "--xla_gpu_enable_triton_gemm=false"):
    if _f not in _flags:
        _flags += " " + _f
os.environ["XLA_FLAGS"] = _flags.strip()
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
# With PAMWSL_PERCH_FP32=1 the JAX default precision is
# 'highest' before jax is imported anywhere in the process; trunk() refuses without the f32 environment.
from audit import precision as _P32  # noqa: E402
_P32.jax_env_at_import("anat_ft_perch")

PERCH_SRC = path_of("perch_flax_root", "google_perch_official_268825b95907")
WEIGHTS = path_of("perch_flax_root", "perch2_official_encoder_weights.npz")
WEIGHTS_SHA256 = "c2bbeb6bdd5fcaa8711e25049abfcfec6ffbee3f3151aaa84dd0f17d4d0b8858"
PARTIAL_BLOCKS = ("MBConv_24", "MBConv_25", "Head_0")
EXPECTED = {"partial": 29, "full": 338}
N_IN = 160000
_T: Dict = {}


def trunk():
    if _T:
        return _T
    if sha256_file(WEIGHTS) != WEIGHTS_SHA256:
        raise SystemExit("Perch Flax weights sha256 mismatch")
    if str(PERCH_SRC) not in sys.path:
        sys.path.insert(0, str(PERCH_SRC))
    import jax
    prec = _P32.jax_highest(jax, "anat_ft_perch.trunk")   # float32 matmul / conv, before the first jit (fail closed)
    import jax.numpy as jnp
    from flax import linen as nn
    from flax.traverse_util import unflatten_dict
    from chirp.models import efficientnet, frontend

    if jax.default_backend() != "gpu":
        raise RuntimeError("JAX GPU backend required")
    front = frontend.SimpleMelspec(features=128, stride=320, kernel_size=640, sample_rate=32000, freq_range=(60, 16000),
                                   power=1.0, scaling_config=frontend.LogScalingConfig(floor=1e-5, offset=0.0, scalar=0.1),
                                   nfft=1024)
    efficientnet.op_sets["anat_swish"] = dataclasses.replace(efficientnet.op_sets["default"], activation=nn.swish)
    net = efficientnet.EfficientNet(efficientnet.EfficientNetModel.B3, include_top=False, op_set="anat_swish")
    flat = {}
    with np.load(WEIGHTS, allow_pickle=False) as src:
        assert len(src.files) == 494
        for name in src.files:
            t = name.split(".")
            assert t[0] in ("params", "batch_stats") and t[1:3] == ["embedding_model", "backbone"], name
            a = np.asarray(src[name])
            assert a.dtype == np.float32 and np.isfinite(a).all(), name
            flat[(t[0], *t[3:])] = jnp.asarray(a)
    assert Counter(k[0] for k in flat) == {"params": 338, "batch_stats": 156}
    v = unflatten_dict(flat)
    fvars = front.init(jax.random.PRNGKey(0), jnp.zeros((1, N_IN), jnp.float32), train=False)

    def embed(params, x):
        spec = front.apply(fvars, x, train=False)
        z = net.apply({"params": params, "batch_stats": v["batch_stats"]}, spec[..., None], train=False)
        return jnp.mean(z, axis=(1, 2))

    _T.update(jax=jax, jnp=jnp, nn=nn, params=v["params"], embed=embed, precision=prec)
    return _T
