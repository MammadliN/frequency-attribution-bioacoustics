"""Folders of the runs: the single place that says where every output of the code lives.

One runs root holds one sub-folder per experiment. It is $AUDIT_ROOT if set, else `runs_root` of the active profile in
configs/paths.yaml ($PAMWSL_RUNS_ROOT). Embedding caches are below <data_root>/cache.

Layout of the runs root:
    dev_used/full/<enc>          embeddings and linear classifiers (experiments/dev_used)
    dev_band/<enc>               exchanges on the 446 development recordings, 8 donor rounds (experiments/dev_band)
    dev_band_confirm/<enc>       the same on the 437 target-free recordings
    dev_rev/freq_xai, dev_rev/dose_xai   attributions (experiments/dev_rev)
    ft/<family>/...              fine-tuned Perch 2.0 and the CNN (experiments/dev_rev)
    heldout/                     held-out recordings (audit/heldout_run.py)

`python -m audit.roots show` prints the folders of this machine. `python -m audit.roots check-env` (called by the
launchers slurm/inside.sh and toaster/run_toaster.sh before every job) refuses a job with an inconsistent float32
environment for Perch 2.0 (PAMWSL_PERCH_FP32, NVIDIA_TF32_OVERRIDE, JAX_DEFAULT_MATMUL_PRECISION; audit/precision.py).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

CACHE_PREFIX = "audit"         # every embedding cache folder is <CACHE_PREFIX>_<stem>
CACHE_STEMS = ("used",)


def host() -> str:
    """Active profile of configs/paths.yaml: 'pegasus' (Slurm cluster), 'toaster' (GPU server) or 'local'."""
    from pamwsl.paths import default_profile

    return default_profile()


def base(h: str | None = None) -> Path:
    """Runs root of the profile `h` (default: the active one); $AUDIT_ROOT overrides."""
    if os.environ.get("AUDIT_ROOT"):
        return Path(os.environ["AUDIT_ROOT"])
    from pamwsl.paths import load_paths

    return Path(load_paths(h)["runs_root"])


def cache_folder(stem: str) -> str:
    if stem not in CACHE_STEMS:
        raise ValueError(f"unknown cache stem {stem!r} (known: {CACHE_STEMS})")
    return f"{CACHE_PREFIX}_{stem}"


def cache_dir(stem: str, h: str | None = None) -> Path:
    """<data_root>/cache/<CACHE_PREFIX>_<stem> of the profile."""
    from pamwsl.paths import load_paths

    return Path(load_paths(h)["data_root"]) / "cache" / cache_folder(stem)


def sub(*parts: str, h: str | None = None) -> Path:
    return base(h).joinpath(*parts)


def u_run(enc: str, h: str | None = None) -> Path:
    """Frozen linear classifiers and the truth of the development recordings (experiments/dev_used)."""
    return sub("dev_used", "full", enc, h=h)


# ---------------------------------------------------------------------------------------------- job environment
FP32_ENV = {"NVIDIA_TF32_OVERRIDE": "0", "JAX_DEFAULT_MATMUL_PRECISION": "highest"}


def check_env(env=None) -> list:
    """Problems of a job environment (empty = fine). Called by the launchers before every job."""
    env = dict(os.environ if env is None else env)
    errs = []
    flag = env.get("PAMWSL_PERCH_FP32", "")
    if flag not in ("", "0", "1"):
        errs.append(f"PAMWSL_PERCH_FP32 must be 0 or 1, got {flag!r}")
    if flag == "1":
        for k, v in FP32_ENV.items():
            if env.get(k) != v:
                errs.append(f"PAMWSL_PERCH_FP32=1 needs {k}={v} (got {env.get(k)!r})")
    elif env.get("JAX_DEFAULT_MATMUL_PRECISION") not in (None, "", "highest"):
        errs.append(f"JAX_DEFAULT_MATMUL_PRECISION={env.get('JAX_DEFAULT_MATMUL_PRECISION')!r}: only 'highest' or unset")
    return errs


def _main(argv) -> int:
    import json

    cmd = argv[0] if argv else "show"
    if cmd == "show":
        print(json.dumps({"profile": host(), "runs_root": base().as_posix(),
                          "caches": {s: cache_dir(s).as_posix() for s in CACHE_STEMS}}, indent=1))
        return 0
    if cmd == "check-env":
        errs = check_env()
        flag = os.environ.get("PAMWSL_PERCH_FP32", "")
        print(f"audit.roots: runs_root={os.environ.get('PAMWSL_RUNS_ROOT', '')} "
              f"PAMWSL_PERCH_FP32={flag or 'unset'} NVIDIA_TF32_OVERRIDE={os.environ.get('NVIDIA_TF32_OVERRIDE', 'unset')} "
              f"JAX_DEFAULT_MATMUL_PRECISION={os.environ.get('JAX_DEFAULT_MATMUL_PRECISION', 'unset')} "
              f"-> {'OK' if not errs else 'REFUSED'}")
        for e in errs:
            print(f"audit.roots: REFUSED: {e}", file=sys.stderr)
        return 2 if errs else 0
    print("usage: python -m audit.roots [show | check-env]", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
