"""Split membership of the AnuraSet recordings: development data versus test-run data.

The development phase uses only FNJV, A-dev and the 437 target-free recordings. A-rep and the official AnuraSet
test split are test-run data: code of the development phase refuses them, and only the test-run stages
(audit/heldout_run.py and the held-out scripts in paper/analysis) switch test-run access on, by setting
PAMWSL_TEST_RUN=1 in their own process.

State folder: $AUDIT_SPLIT_DIR (default: <runs root>/split_state when $PAMWSL_RUNS_ROOT is set, else
<code root>/audit/split_state). It holds
    heldout_keys.json   keys of every AnuraSet recording that is NOT development data (A-rep, the one unused train
                        recording, the official test split), with its sha256; written by `build` from the label CSV
                        with the same split code as the development pipeline (pamwsl.data.split_anuraset).
    dev_keys.json       A-dev and target-free keys (for checks and reports).
Without heldout_keys.json every AnuraSet-like recording (stem starting with "INCT") counts as test-run data.
Hooks: pamwsl.audio (audio), pamwsl.data.split_anuraset (test-run rows lose their labels, paths and events; only keys
stay), experiments.dev_used.devu_work.load_arep_table.

CLI:  python -m audit.splits build [--profile P] [--species-set anura15]
      python -m audit.splits status
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import unicodedata
from pathlib import Path
from typing import FrozenSet, Optional

CODE_ROOT = Path(__file__).resolve().parents[1]
TEST_RUN_ENV = "PAMWSL_TEST_RUN"
_CACHE: dict = {}


class SplitError(RuntimeError):
    pass


def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", str(s))


def state_dir() -> Path:
    if os.environ.get("AUDIT_SPLIT_DIR"):
        return Path(os.environ["AUDIT_SPLIT_DIR"])
    if os.environ.get("PAMWSL_RUNS_ROOT"):
        return Path(os.environ["PAMWSL_RUNS_ROOT"]) / "split_state"
    return CODE_ROOT / "audit" / "split_state"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def heldout_keys() -> Optional[FrozenSet[str]]:
    p = state_dir() / "heldout_keys.json"
    if not p.exists():
        return None
    key = (str(p), p.stat().st_mtime_ns)
    if _CACHE.get("hk_id") != key:
        d = json.loads(p.read_text(encoding="utf-8"))
        keys = sorted(map(_nfc, d["keys"]))
        if hashlib.sha256("\n".join(keys).encode()).hexdigest() != d["sha256"]:
            raise SplitError("heldout_keys.json does not match its own sha256")
        _CACHE["hk_id"], _CACHE["hk"] = key, frozenset(keys)
    return _CACHE["hk"]


def test_run_enabled() -> bool:
    """True inside the test-run stages (PAMWSL_TEST_RUN=1)."""
    return os.environ.get(TEST_RUN_ENV, "") == "1"


def require_test_run(what: str) -> None:
    if not test_run_enabled():
        raise SplitError(f"'{what}' reads test-run data; only the test-run stages do that ({TEST_RUN_ENV}=1)")


def is_heldout_key(key: str) -> bool:
    k = _nfc(Path(str(key)).stem)
    hk = heldout_keys()
    if hk is None:                      # no split state: every AnuraSet-like recording counts as test-run data
        return k.startswith("INCT")
    # snippet files of a recording (<key>_<start>_<end>) belong to it: compare the first three key fields too
    return k in hk or "_".join(k.split("_")[:3]) in hk


def check_audio_path(path) -> None:
    if is_heldout_key(Path(str(path)).name):
        require_test_run(f"audio {Path(str(path)).name}")


def strip_heldout_rows(df):
    """Keep only the key (and subset) of test-run rows: no label, event, path or site information leaves."""
    if df is None or len(df) == 0 or "key" not in df.columns or test_run_enabled():
        return df
    mask = df["key"].astype(str).map(is_heldout_key)
    if not mask.any():
        return df
    out = df.copy()
    for c in out.columns:
        if c not in ("key", "subset"):
            out[c] = out[c].astype(object)
            out.loc[mask, c] = None
    return out


def build(profile: Optional[str] = None, species_set: str = "anura15") -> dict:
    """Derive A-dev (pamwsl validation split), target-free (rule of dev_band/confirm_transplant.py) and test-run
    keys. Test-run keys = every AnuraSet recording of the label CSV or the snippet metadata that is neither."""
    import pandas as pd
    from pamwsl.data import load_anuraset_table, _split_anuraset_raw  # raw = without the split post-processing
    from pamwsl.paths import load_paths
    from pamwsl.species import get_species_set
    paths = load_paths(profile)
    sset = get_species_set(species_set)
    label_csv = Path(paths[sset.anuraset_labels_key])
    anura = load_anuraset_table(sset.species, label_csv, paths[sset.eval_audio_root_key], check_audio=False)
    pool, val, test = _split_anuraset_raw(anura, sset.validation.test_size, sset.validation.split_seed,
                                          sset.validation.protocol)
    used = set(pool["key"].astype(str).map(_nfc))
    with_target = set(anura["key"].astype(str).map(_nfc))
    test_keys = set(test["key"].astype(str).map(_nfc))
    meta = pd.read_csv(paths["anuraset_snippet_metadata"])
    tcols = [c for c in sset.species if c in meta.columns]
    all_keys = set(with_target) | {_nfc(Path(str(f)).stem) for f in pd.read_csv(label_csv)["file_name"]}
    tf = set()
    for fname, g in meta.groupby("fname"):
        key = _nfc(Path(str(fname)).stem)
        all_keys.add(key)
        subs = set(g["subset"].astype(str).str.strip().str.lower())
        if subs != {"train"} or key in used or key in with_target or key in test_keys:
            continue
        if tcols and int(g[tcols].to_numpy().sum()) > 0:
            continue
        tf.add(key)
    adev = set(val["key"].astype(str).map(_nfc))
    if tf & adev:
        raise SplitError("target-free set overlaps A-dev")
    held = sorted(all_keys - adev - tf)
    d = state_dir()
    d.mkdir(parents=True, exist_ok=True)
    (d / "heldout_keys.json").write_text(json.dumps(
        {"keys": held, "sha256": hashlib.sha256("\n".join(held).encode()).hexdigest(),
         "source": str(label_csv), "source_sha256": sha256_file(label_csv)}, indent=0), encoding="utf-8")
    _CACHE.clear()
    (d / "dev_keys.json").write_text(json.dumps({"adev": sorted(adev), "target_free": sorted(tf)}, indent=0),
                                     encoding="utf-8")
    return {"n_all": len(all_keys), "n_adev": len(adev), "n_target_free": len(tf), "n_heldout": len(held),
            "n_test_with_target": int(len(test))}


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("--profile", default=None); b.add_argument("--species-set", default="anura15")
    sub.add_parser("status")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        print(json.dumps(build(a.profile, a.species_set)))
    else:
        hk = heldout_keys()
        print(json.dumps({"state": str(state_dir()), "heldout_keys": None if hk is None else len(hk),
                          "test_run": test_run_enabled()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
