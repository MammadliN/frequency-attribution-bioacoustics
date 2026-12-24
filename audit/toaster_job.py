"""Audit job wrapper for the GPU server: runs one experiment script unchanged, with three additions.

  1. The split state is made explicit: AUDIT_SPLIT_DIR = $AUDIT_SPLIT_DIR or audit.splits.state_dir() of
     $PAMWSL_RUNS_ROOT (toaster/run_toaster.sh forwards only PAMWSL_* variables into the tmux job). The folder must
     exist and hold the built key lists (heldout_keys.json, dev_keys.json). Development jobs never get test-run
     access: PAMWSL_TEST_RUN is removed from the environment.
  2. RLIMIT_NOFILE soft limit raised to min(hard, 65536) (= experiments/dev_rev/run_nofile.py; the CNN ANALYZE of
     freq_xai / dose_xai failed with "Too many open files" at a soft limit of 1024).
  3. --torch-mem-gb G: torch.cuda.set_per_process_memory_fraction(G GiB / card memory) before the script runs, so a
     torch job on a shared card can never take more than G GiB (an allocation beyond it raises a CUDA out-of-memory
     error in this process only). At exit the peak allocated memory is printed.

    python -m audit.toaster_job [--torch-mem-gb G] -- <script.py relative to the code root> [script args...]

The script runs in this process via runpy (run_name "__main__"), exactly as `python <script> <args>` would.
"""
from __future__ import annotations

import argparse
import atexit
import os
import runpy
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]


def split_env() -> Path:
    runs = os.environ.get("PAMWSL_RUNS_ROOT", "")
    if not runs and not os.environ.get("AUDIT_SPLIT_DIR"):
        raise SystemExit("toaster_job: neither PAMWSL_RUNS_ROOT nor AUDIT_SPLIT_DIR is set")
    sys.path.insert(0, str(CODE_ROOT))
    from audit import splits

    want = splits.state_dir().resolve()
    if not (want / "heldout_keys.json").is_file() or not (want / "dev_keys.json").is_file():
        raise SystemExit(f"toaster_job: split state {want} missing (heldout_keys.json / dev_keys.json; "
                         f"python -m audit.splits build)")
    os.environ["AUDIT_SPLIT_DIR"] = str(want)
    os.environ.pop(splits.TEST_RUN_ENV, None)
    return want


def raise_nofile() -> str:
    import resource          # POSIX only; imported here so the tests also run on Windows

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    want = 65536 if hard == resource.RLIM_INFINITY else min(hard, 65536)
    if soft < want:
        resource.setrlimit(resource.RLIMIT_NOFILE, (want, hard))
    return f"{soft}->{resource.getrlimit(resource.RLIMIT_NOFILE)[0]}"


def cap_torch(gb: float) -> str:
    import torch

    if not torch.cuda.is_available():
        return "no cuda device (cap not applied)"
    total = torch.cuda.get_device_properties(0).total_memory
    frac = min(1.0, gb * 2 ** 30 / total)
    torch.cuda.set_per_process_memory_fraction(frac, 0)

    def peak():
        try:
            print(f"toaster_job: torch peak allocated {torch.cuda.max_memory_allocated(0) / 2 ** 30:.2f} GiB, "
                  f"peak reserved {torch.cuda.max_memory_reserved(0) / 2 ** 30:.2f} GiB (cap {gb} GiB)", flush=True)
        except Exception:  # noqa: BLE001
            pass
    atexit.register(peak)
    return f"fraction {frac:.4f} of {total / 2 ** 30:.1f} GiB = {gb} GiB"


def main(argv=None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv:
        raise SystemExit("usage: python -m audit.toaster_job [--torch-mem-gb G] -- <script.py> [args...]")
    i = argv.index("--")
    ap = argparse.ArgumentParser()
    ap.add_argument("--torch-mem-gb", type=float, default=None)
    a = ap.parse_args(argv[:i])
    rest = argv[i + 1:]
    if not rest:
        raise SystemExit("toaster_job: no script given")
    script = (CODE_ROOT / rest[0]).resolve()
    if not script.is_file() or CODE_ROOT not in script.parents:
        raise SystemExit(f"toaster_job: script {rest[0]} not found inside the code root {CODE_ROOT}")
    g = split_env()
    nf = raise_nofile()
    cap = cap_torch(a.torch_mem_gb) if a.torch_mem_gb else "none"
    print(f"toaster_job: split state {g}; nofile {nf}; torch cap {cap}; "
          f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '')}; script {script.relative_to(CODE_ROOT)}",
          flush=True)
    sys.argv = [str(script)] + rest[1:]
    here = str(Path(__file__).resolve().parent)          # started as `python audit/toaster_job.py`: drop audit/ itself
    sys.path[:] = [p for p in sys.path if not p or str(Path(p).resolve()) != here]
    sys.path.insert(0, str(script.parent))
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
