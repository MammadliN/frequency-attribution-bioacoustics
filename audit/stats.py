"""Run parameters, write-once files and the resampling matrix of the test-run stages (audit/heldout_run.py).

One resampling matrix. Rows = the pooled recipients in the fixed order of plan/recipients.json (A-rep, then the
official test recordings with target events; sorted keys inside each set). For stratum s (sorted set names) the
generator default_rng(boot_seed) draws integers(0, n_s, size=(B, n_s)) once, mapped to the rows of s. With a single
stratum this is exactly default_rng(seed).integers(0, n, (B, n)) of the development code. Every model, head and arm
uses the same matrix (paired).

Run parameters. The parameter file (configs/test_run_params.md) carries one fenced block whose info string is
`audit-params` and whose body is a JSON object (schema: REQUIRED below, `python -m audit.stats template` prints it
with nulls). Nothing that can change a number has a default here: a missing key stops the run.

  python -m audit.stats template
  python -m audit.stats check-params --params configs/test_run_params.md
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
_DEV_DIRS = ("experiments/dev_used", "experiments/dev_band", "experiments/dev_rev")


def ref_paths() -> None:
    """Make the development snapshot modules of this code root importable (only sys.path; no module reads a root here)."""
    for d in [str(CODE_ROOT)] + [str(CODE_ROOT / x) for x in _DEV_DIRS]:
        if d not in sys.path:
            sys.path.append(d)


def _ac():
    ref_paths()
    import atest_common as AC
    return AC


# ============================================================================================ run parameters
PARAMS_FENCE = "audit-params"
# key path -> (type, meaning). Every key is required and must not be null.
REQUIRED: Dict[str, Tuple[type, str]] = {
    "R": (int, "FNJV donor rounds of every transplant variant"),
    "B": (int, "bootstrap replicates of the shared resampling matrix"),
    "boot_seed": (int, "seed of the shared resampling matrix"),
    "donor_seed": (str, "seed string of the test-run donor plan (band_ops.seed_of(seed, src, key, round))"),
    "encoders": (list, "frozen encoders, e.g. [birdnet, perch2n]"),
    "sets": (list, "strata of the pooled recipients, e.g. [arep, test]"),
    "n_expected": (dict, "{arep: 190, test: 320, test_tf: 218}"),
    "heads.u_arms": (list, "training arms of the linear heads scored by H06"),
    "heads.losses": (list, "losses of the linear heads"),
    "heads.seeds": (list, "seeds of the linear heads"),
    "heads.checkpoints": (list, "checkpoints scored"),
}
N_EXPECTED_SETS = ("arep", "test", "test_tf")


class ParamsError(RuntimeError):
    pass


class WriteOnceError(RuntimeError):
    """A write-once output exists already (never overwritten)."""


def write_new_file(path: Path, data: bytes, what: str = "") -> str:
    """Write `data` to a NEW file: refuses if it exists (write-once); the content appears atomically (temporary file
    in the same folder + hard link, which fails if the target exists; exclusive create where hard links are not
    supported). Returns the sha256."""
    path = Path(path)
    label = what or path.name
    if path.exists():
        raise WriteOnceError(f"{label}: {path} exists; write-once outputs are never overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp_{socket.gethostname()}_{os.getpid()}")
    tmp.write_bytes(data)
    try:
        try:
            os.link(tmp, path)
        except FileExistsError as exc:
            raise WriteOnceError(f"{label}: {path} appeared while writing; never overwritten") from exc
        except OSError:                                    # no hard links on this file system: exclusive create
            try:
                fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            except FileExistsError as exc:
                raise WriteOnceError(f"{label}: {path} exists; never overwritten") from exc
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
    finally:
        if tmp.exists():
            tmp.unlink()
    return hashlib.sha256(data).hexdigest()


def refuse_existing(paths: Sequence[Path], what: str) -> None:
    """Fail early (before hours of computation) when a write-once output of a stage exists."""
    have = [str(p) for p in paths if Path(p).exists()]
    if have:
        raise WriteOnceError(f"{what}: write-once outputs exist ({have[:4]}); never overwritten (write-once outputs)")


def _get(d: Mapping[str, Any], path: str):
    cur: Any = d
    for p in path.split("."):
        if not isinstance(cur, Mapping) or p not in cur:
            raise KeyError(path)
        cur = cur[p]
    return cur


def params_template() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for path in REQUIRED:
        cur = out
        parts = path.split(".")
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = None
    return out


def parse_params_text(text: str) -> Dict[str, Any]:
    blocks = re.findall(r"^```[ \t]*" + re.escape(PARAMS_FENCE) + r"[ \t]*\n(.*?)^```", text, re.S | re.M)
    if len(blocks) != 1:
        raise ParamsError(f"the parameter file must hold exactly one ```{PARAMS_FENCE} block, found {len(blocks)}")
    try:
        params = json.loads(blocks[0])
    except json.JSONDecodeError as exc:
        raise ParamsError(f"{PARAMS_FENCE} block is not valid JSON: {exc}") from exc
    validate_params(params)
    return params


def validate_params(params: Mapping[str, Any]) -> None:
    bad = []
    for path, (typ, _) in REQUIRED.items():
        try:
            v = _get(params, path)
        except KeyError:
            bad.append(f"{path}: missing")
            continue
        if v is None:
            bad.append(f"{path}: null")
        elif typ is float and not isinstance(v, (int, float)) or typ is not float and not isinstance(v, typ) \
                or isinstance(v, bool) and typ is not bool:
            bad.append(f"{path}: {type(v).__name__}, want {typ.__name__}")
    if not bad:
        if int(params["B"]) <= 0:
            bad.append(f"B {params['B']} must be > 0")
        ne = params["n_expected"]
        for s in N_EXPECTED_SETS:
            v = ne.get(s)
            if not (isinstance(v, int) and not isinstance(v, bool) and v > 0):
                bad.append(f"n_expected.{s}: {v!r}, want a positive integer")
    if bad:
        raise ParamsError("run parameters incomplete: " + "; ".join(bad))


def read_params(path: Path) -> Dict[str, Any]:
    """Run parameters from the ```audit-params block of a parameter file (configs/test_run_params.md)."""
    return parse_params_text(Path(path).read_text(encoding="utf-8"))


# ============================================================================================ resampling matrix
class Resampler:
    """Stratified bootstrap over recordings. idx [B, n] row indices; counts [B, n] float64 (= bincount rows)."""

    def __init__(self, strata: Sequence[str], B: int, seed: int) -> None:
        self.strata = np.asarray([str(s) for s in strata])
        self.n = len(self.strata)
        self.B = int(B)
        self.seed = int(seed)
        rng = np.random.default_rng(self.seed)
        self.idx = np.empty((self.B, self.n), dtype=np.int64)
        self.rows: Dict[str, np.ndarray] = {}
        for s in sorted(set(self.strata.tolist())):
            members = np.flatnonzero(self.strata == s)
            self.rows[s] = members
            self.idx[:, members] = members[rng.integers(0, members.size, size=(self.B, members.size))]
        self.counts = np.stack([np.bincount(r, minlength=self.n) for r in self.idx]).astype(np.float64)

    def block(self, s: str) -> np.ndarray:
        """[B, n_s] resampled row indices (pooled numbering) of stratum s."""
        return self.idx[:, self.rows[s]]

    def sha256(self) -> str:
        import hashlib
        return hashlib.sha256(np.ascontiguousarray(self.idx).tobytes()).hexdigest()


# ============================================================================================ small helpers
def interval(b, lo=2.5, hi=97.5) -> List[float]:
    return _ac().pct(b, lo, hi)


# ============================================================================================ inputs from disk
def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("template")
    c = sub.add_parser("check-params")
    c.add_argument("--params", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "template":
        print("```" + PARAMS_FENCE)
        print(json.dumps(params_template(), indent=1))
        print("```")
        return 0
    params = read_params(Path(a.params))
    from audit.heldout_run import param_checks          # checks of the stages beyond REQUIRED
    param_checks(params)
    print("run parameters complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
