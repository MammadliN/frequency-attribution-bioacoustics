"""Float32 for every Perch 2.0 computation of this repository.

Why: on Ampere / Hopper / Blackwell GPUs TensorFlow and JAX run float32 matmuls / convolutions in TensorFloat-32 by
default (10-bit mantissa). An embedding precision check measured ~0.5 % median relative
L2 between the TF32-default and the TF32-off Perch 2.0 embeddings; everything Perch is
recomputed with TF32 off.

Three switches, all required (fail closed):
  1. job environment: PAMWSL_PERCH_FP32=1 (set in the job environment) makes slurm/inside.sh and
     toaster/run_toaster.sh export NVIDIA_TF32_OVERRIDE=0 (cuBLAS / cuDNN never use TF32, whatever the framework asks)
     and JAX_DEFAULT_MATMUL_PRECISION=highest (read by JAX at import);
  2. TensorFlow SavedModel (pamwsl/perch.py PerchEmbedder): tf_fp32(tf) right after `import tensorflow`;
  3. JAX / Flax (experiments/native_input/anat_ft_perch.py trunk(), experiments/dev_band/ig_flax.py): jax_highest(jax)
     right after `import jax`, before the first jit.
Each refuses (PrecisionError) unless the environment of step 1 is complete, so no Perch number of this code root can
be computed at the TF32 default by accident. One provenance line per process is printed.

Smoke checks on a GPU node: `python -m audit.precision tf-smoke|jax-smoke --out FILE.json` compares a float32
matmul and a 3x3 convolution on the GPU with a float64 reference on the CPU (TF32 gives ~1e-3 relative error,
float32 ~1e-6); exit 0 only if both are float32-accurate.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

FLAG = "PAMWSL_PERCH_FP32"
ENV = {"NVIDIA_TF32_OVERRIDE": "0", "JAX_DEFAULT_MATMUL_PRECISION": "highest"}
FP32_MAX_REL_ERR = 1e-5        # float32 accumulation of K <= 4096 terms: ~1e-6; TF32: ~1e-3
_PRINTED: Dict[str, bool] = {}


class PrecisionError(RuntimeError):
    pass


def env_problems(env=None) -> list:
    env = os.environ if env is None else env
    errs = []
    if env.get(FLAG) != "1":
        errs.append(f"{FLAG}={env.get(FLAG)!r} (must be 1: Perch 2.0 runs only with TF32 off in this code root)")
    for k, v in ENV.items():
        if env.get(k) != v:
            errs.append(f"{k}={env.get(k)!r} (must be {v})")
    return errs


def require_env(what: str, env=None) -> None:
    errs = env_problems(env)
    if errs:
        raise PrecisionError(f"{what} refused (audit/precision.py): " + "; ".join(errs)
                             + ". Set PAMWSL_PERCH_FP32=1 in the job environment (the launchers export the rest).")


def jax_env_at_import(what: str) -> None:
    """Module top, BEFORE `import jax`: with the flag on, JAX_DEFAULT_MATMUL_PRECISION must be 'highest' (set when
    absent). Without the flag nothing is changed here (the GPU entry points refuse later: jax_highest)."""
    if os.environ.get(FLAG) == "1":
        cur = os.environ.get("JAX_DEFAULT_MATMUL_PRECISION")
        if cur in (None, ""):
            os.environ["JAX_DEFAULT_MATMUL_PRECISION"] = "highest"
        elif cur != "highest":
            raise PrecisionError(f"{what}: JAX_DEFAULT_MATMUL_PRECISION={cur!r} with {FLAG}=1 (must be highest)")


def _once(key: str, line: str) -> None:
    if not _PRINTED.get(key):
        _PRINTED[key] = True
        print(line, flush=True)


def tf_gpu_names(tf) -> list:
    out = []
    for g in tf.config.list_physical_devices("GPU"):
        try:
            out.append(str(tf.config.experimental.get_device_details(g).get("device_name", g.name)))
        except Exception:  # noqa: BLE001
            out.append(str(getattr(g, "name", g)))
    return out


def tf_fp32(tf, what: str = "Perch 2.0 SavedModel") -> Dict[str, Any]:
    """Right after `import tensorflow as tf`, before any device query or model load: TF32 off, checked."""
    require_env(what)
    tf.config.experimental.enable_tensor_float_32_execution(False)
    on = tf.config.experimental.tensor_float_32_execution_enabled()
    if on is not False:
        raise PrecisionError(f"{what}: tensor_float_32_execution_enabled() is {on!r} after disabling it")
    info = {"framework": "tensorflow", "version": str(getattr(tf, "__version__", "?")),
            "tf32_execution_enabled": False, "NVIDIA_TF32_OVERRIDE": os.environ.get("NVIDIA_TF32_OVERRIDE"),
            FLAG: os.environ.get(FLAG), "pid": os.getpid()}
    return info


def tf_provenance_line(info: Dict[str, Any], gpus) -> str:
    line = (f"perch: tf {info['version']} tf32_execution_enabled={info['tf32_execution_enabled']} "
            f"NVIDIA_TF32_OVERRIDE={info['NVIDIA_TF32_OVERRIDE']} gpu={','.join(gpus) if gpus else 'none'} "
            f"pid={info['pid']}")
    _once("tf", line)
    return line


def _jax_precision(jax) -> Optional[str]:
    """Current jax_default_matmul_precision as a string (attribute access, else config.read; None if unknown)."""
    v = getattr(jax.config, "jax_default_matmul_precision", None)
    if v is None and hasattr(jax.config, "read"):
        try:
            v = jax.config.read("jax_default_matmul_precision")
        except Exception:  # noqa: BLE001
            v = None
    return None if v is None else str(v)


def jax_highest(jax, what: str = "Perch 2.0 Flax") -> Dict[str, Any]:
    """Right after `import jax`, before the first jit: default matmul / conv precision 'highest' (float32), checked."""
    require_env(what)
    jax.config.update("jax_default_matmul_precision", "highest")
    got = _jax_precision(jax)
    if got != "highest":
        raise PrecisionError(f"{what}: jax_default_matmul_precision is {got!r} after the update")
    try:
        backend = str(jax.default_backend())
        devs = [str(getattr(d, "device_kind", d)) for d in jax.devices()]
    except Exception as e:  # noqa: BLE001
        backend, devs = f"unavailable ({e})", []
    info = {"framework": "jax", "version": str(getattr(jax, "__version__", "?")),
            "jax_default_matmul_precision": got, "NVIDIA_TF32_OVERRIDE": os.environ.get("NVIDIA_TF32_OVERRIDE"),
            "JAX_DEFAULT_MATMUL_PRECISION": os.environ.get("JAX_DEFAULT_MATMUL_PRECISION"), FLAG: os.environ.get(FLAG),
            "backend": backend, "devices": devs, "pid": os.getpid()}
    _once("jax", f"jax: {info['version']} jax_default_matmul_precision={got} NVIDIA_TF32_OVERRIDE="
                 f"{info['NVIDIA_TF32_OVERRIDE']} backend={backend} devices={','.join(devs) or 'none'} pid={info['pid']}")
    return info


def provenance() -> Dict[str, Any]:
    """Precision fields for provenance / part json files (no framework import)."""
    out = {FLAG: os.environ.get(FLAG), **{k: os.environ.get(k) for k in ENV}}
    jx = sys.modules.get("jax")
    if jx is not None:
        out["jax_default_matmul_precision"] = _jax_precision(jx)
    tfm = sys.modules.get("tensorflow")
    if tfm is not None:
        try:
            out["tf32_execution_enabled"] = bool(tfm.config.experimental.tensor_float_32_execution_enabled())
        except Exception:  # noqa: BLE001
            out["tf32_execution_enabled"] = None
    out["float32"] = bool(not env_problems() and out.get("jax_default_matmul_precision", "highest") == "highest"
                          and out.get("tf32_execution_enabled", False) is False)
    return out


# ---------------------------------------------------------------------------------------------- smoke checks
def _ref_problem(seed: int = 20261129):
    import numpy as np

    rng = np.random.default_rng(seed)
    a = rng.standard_normal((1024, 4096), dtype=np.float32)
    b = rng.standard_normal((4096, 1024), dtype=np.float32)
    x = rng.standard_normal((2, 32, 32, 64), dtype=np.float32)          # NHWC
    k = rng.standard_normal((3, 3, 64, 64), dtype=np.float32)           # HWIO
    return a, b, x, k


def _conv_ref(x, k):
    """float64 'VALID' 3x3 cross-correlation (NHWC, HWIO), the TF / XLA convolution."""
    import numpy as np

    n, h, w, c = x.shape
    kh, kw, _, o = k.shape
    xd, kd = x.astype(np.float64), k.astype(np.float64)
    out = np.zeros((n, h - kh + 1, w - kw + 1, o))
    for i in range(kh):
        for j in range(kw):
            out += np.einsum("nhwc,co->nhwo", xd[:, i:i + h - kh + 1, j:j + w - kw + 1, :], kd[i, j])
    return out


def _rel(y, ref) -> float:
    import numpy as np

    y = np.asarray(y, dtype=np.float64)
    return float(np.linalg.norm(y - ref) / max(np.linalg.norm(ref), 1e-300))


def smoke_tf() -> Dict[str, Any]:
    import numpy as np

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf  # type: ignore

    info = tf_fp32(tf, "tf-smoke")
    gpus = tf_gpu_names(tf)
    tf_provenance_line(info, gpus)
    if not gpus:
        raise PrecisionError("tf-smoke: no GPU visible")
    a, b, x, k = _ref_problem()
    mref, cref = a.astype(np.float64) @ b.astype(np.float64), _conv_ref(x, k)
    with tf.device("/GPU:0"):
        m = tf.linalg.matmul(tf.constant(a), tf.constant(b)).numpy()
        c = tf.nn.conv2d(tf.constant(x), tf.constant(k), strides=1, padding="VALID").numpy()
    res = {"check": "tf-smoke", **info, "gpus": gpus, "matmul_rel_err": _rel(m, mref), "conv_rel_err": _rel(c, cref)}
    # belt and braces: ask TF for TF32 again; NVIDIA_TF32_OVERRIDE=0 must keep the libraries at float32
    tf.config.experimental.enable_tensor_float_32_execution(True)
    with tf.device("/GPU:0"):
        m2 = tf.linalg.matmul(tf.constant(a), tf.constant(b)).numpy()
    tf.config.experimental.enable_tensor_float_32_execution(False)
    res["matmul_rel_err_tf32_requested_override_on"] = _rel(m2, mref)
    return res


def smoke_jax() -> Dict[str, Any]:
    import numpy as np

    jax_env_at_import("jax-smoke")
    import jax  # type: ignore
    import jax.numpy as jnp  # type: ignore

    info = jax_highest(jax, "jax-smoke")
    if info["backend"] != "gpu":
        raise PrecisionError(f"jax-smoke: backend {info['backend']} (GPU required)")
    a, b, x, k = _ref_problem()
    mref, cref = a.astype(np.float64) @ b.astype(np.float64), _conv_ref(x, k)
    m = np.asarray(jax.jit(jnp.dot)(a, b))
    conv = jax.jit(lambda u, w: jax.lax.conv_general_dilated(u, w, (1, 1), "VALID",
                                                           dimension_numbers=("NHWC", "HWIO", "NHWC")))
    c = np.asarray(conv(x, k))
    res = {"check": "jax-smoke", **info, "matmul_rel_err": _rel(m, mref), "conv_rel_err": _rel(c, cref)}
    with jax.default_matmul_precision("default"):     # what TF32 would give; the env override must keep float32
        m2 = np.asarray(jax.jit(lambda u, v: jnp.dot(u, v) + 0.0)(a, b))
    res["matmul_rel_err_default_context_override_on"] = _rel(m2, mref)
    return res


def _main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["tf-smoke", "jax-smoke", "env"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "env":
        errs = env_problems()
        print(json.dumps({"problems": errs, **provenance()}))
        return 1 if errs else 0
    t0 = time.time()
    try:
        res = smoke_tf() if a.cmd == "tf-smoke" else smoke_jax()
        res["passed"] = bool(res["matmul_rel_err"] < FP32_MAX_REL_ERR and res["conv_rel_err"] < FP32_MAX_REL_ERR)
    except PrecisionError as e:
        res = {"check": a.cmd, "passed": False, "error": str(e)}
    res.update(threshold=FP32_MAX_REL_ERR, seconds=time.time() - t0, host=os.uname().nodename if hasattr(os, "uname")
               else "?", job=os.environ.get("SLURM_JOB_ID"))
    txt = json.dumps(res, indent=1, default=str)
    print(txt)
    if a.out:
        p = Path(a.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + f".tmp{os.getpid()}")
        tmp.write_text(txt + "\n", encoding="utf-8")
        os.replace(tmp, p)
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    sys.exit(_main())
