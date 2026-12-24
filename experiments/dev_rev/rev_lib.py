"""Numpy scorers of stored classifiers, config expansion, the guard key set, the recordist group table and the folds."""

from __future__ import annotations

import hashlib
import os
import unicodedata
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------------------------------------------
# guards
# --------------------------------------------------------------------------------------------------------------


def heldout_guard_keys(test_keys) -> frozenset:
    """the guard set that replaces the A-rep key set (devu_work.load_arep_table refuses test-run data in
    the development phase). = the held-out key list of audit.splits (keys only, no labels) minus the test-split keys
    of the label table: A-rep 190 + 1 unused train-pool recording + 218 target-free test recordings = 409 keys.
    Fails closed when the split state is missing ($AUDIT_SPLIT_DIR or $PAMWSL_RUNS_ROOT/split_state)."""
    from audit.splits import heldout_keys

    hk = heldout_keys()
    if hk is None:
        raise RuntimeError("split state missing: no held-out key list (run `python -m audit.splits build`; "
                           "AUDIT_SPLIT_DIR / PAMWSL_RUNS_ROOT)")
    tk = frozenset(unicodedata.normalize("NFC", str(k)) for k in test_keys)
    if not tk <= hk:
        raise RuntimeError(f"{len(tk - hk)} test-split keys are not in the held-out key list of audit.splits")
    return frozenset(hk - tk)


def expand_cfg(obj: Any, paths: Any = None) -> Any:
    """Resolve ${...} references in the strings of a parsed config (pamwsl.paths.expand_config_path: a paths-profile
    key such as ${data_root}, ${audit_root} = the audit runs root of this host, or an environment variable).
    Strings without ${ are returned unchanged."""
    if paths is None:
        if not _has_ref(obj):
            return obj
        from pamwsl.paths import load_paths

        paths = load_paths(None)
    if isinstance(obj, dict):
        return {k: expand_cfg(v, paths) for k, v in obj.items()}
    if isinstance(obj, list):
        return [expand_cfg(v, paths) for v in obj]
    if isinstance(obj, str) and "${" in obj:
        from pamwsl.paths import expand_config_path

        return expand_config_path(obj, paths).as_posix()
    return obj


def _has_ref(obj: Any) -> bool:
    if isinstance(obj, dict):
        return any(_has_ref(v) for v in obj.values())
    if isinstance(obj, list):
        return any(_has_ref(v) for v in obj)
    return isinstance(obj, str) and "${" in obj


# --------------------------------------------------------------------------------------------------------------
# recordist folds
# --------------------------------------------------------------------------------------------------------------


def fold_text(s: str) -> str:
    """Case- and accent-folding of a name string."""
    s = unicodedata.normalize("NFKD", str(s))
    return " ".join("".join(c for c in s if not unicodedata.combining(c)).casefold().split())


def recordist_of(key: str) -> str:
    """Recordist group of an FNJV file = last `_` field of the stem, folded."""
    return fold_text(str(key).split("_")[-1])


def name_sha256(raw: str) -> str:
    """Code of a recordist name string (recordist_of) in the group table."""
    return hashlib.sha256(str(raw).encode("utf-8")).hexdigest()


class GroupTable:
    """Recordist name string (recordist_of) -> recordist_group_id; the names themselves are not stored, only their
    sha256."""

    def __init__(self, by_code: Mapping[str, str]) -> None:
        self._by_code = dict(by_code)

    def __contains__(self, raw: str) -> bool:
        return name_sha256(raw) in self._by_code

    def __getitem__(self, raw: str) -> str:
        return self._by_code[name_sha256(raw)]

    def __len__(self) -> int:
        return len(self._by_code)


def load_group_table(path) -> GroupTable:
    """Group table of the archive recordists (CSV: name_sha256, n_files, recordist_group_id). A group is a connected
    component of shared persons (name variants of one person merged; joint recordings join the groups of their
    persons); the empty field and 'unknown' form one uncertain group. Fails closed on duplicate names or empty group
    ids. The table is not part of the repository (docs/REPRODUCE.md, step 1)."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{path}: the recordist group table is not part of the repository and is available on "
                                f"request (docs/REPRODUCE.md, step 1)")
    t = pd.read_csv(path, keep_default_na=False, dtype=str)
    need = {"name_sha256", "recordist_group_id"}
    if not need <= set(t.columns):
        raise ValueError(f"{path}: columns {sorted(need - set(t.columns))} missing")
    if t["name_sha256"].duplicated().any() or (t["recordist_group_id"] == "").any():
        raise ValueError(f"{path}: duplicate recordist names or empty group ids")
    return GroupTable(dict(zip(t["name_sha256"], t["recordist_group_id"])))


# --------------------------------------------------------------------------------------------------------------
# stored classifiers
# --------------------------------------------------------------------------------------------------------------


def head_arrays(path) -> Dict[str, np.ndarray]:
    """float64 weights of a linear checkpoint for the numpy scorers."""
    import torch

    st = torch.load(path, map_location="cpu", weights_only=True)
    return {"W": st["linear.weight"].numpy().astype(np.float64), "b": st["linear.bias"].numpy().astype(np.float64)}


# --------------------------------------------------------------------------------------------------------------
# numpy scorers (lin pooling, = pamwsl LinearMIL / dev_band run_band.bag_logits)
# --------------------------------------------------------------------------------------------------------------


def lin_pool_logit(L: np.ndarray) -> np.ndarray:
    """Instance logits [n, K] -> bag logits [K] with lin pooling and the LinearMIL clamp."""
    p = 1.0 / (1.0 + np.exp(-L))
    bp = (p * p).sum(0) / (p.sum(0) + 1e-8)
    bp = np.clip(bp, 1e-6, 1 - 1e-6)
    return np.log(bp / (1 - bp))


def linear_bag_logits(E: np.ndarray, Wall: np.ndarray, ball: np.ndarray, H: int, C: int) -> np.ndarray:
    """H linear heads stacked as Wall [H*C, dim] -> [H, C] (the dev_band formula)."""
    return lin_pool_logit(E.astype(np.float64) @ Wall.T + ball).reshape(H, C)


# --------------------------------------------------------------------------------------------------------------
# recordist folds and their training tables (heads_rev.py)
# --------------------------------------------------------------------------------------------------------------

def assert_disjoint(keys, forbidden, what: str) -> None:
    """Stop if any of `keys` is in `forbidden` (A-rep or AnuraSet test keys)."""
    bad = sorted(set(map(str, keys)) & set(map(str, forbidden)))
    if bad:
        raise RuntimeError(f"{what}: {len(bad)} forbidden recordings requested, e.g. {bad[:5]}")


def assert_no_arep_dir(dirs) -> None:
    """No store directory of the A-rep embeddings (dev_used cache `arep_full`) may ever be opened here."""
    bad = [str(d) for d in dirs if "arep" in str(d).replace("\\", "/").lower().split("/")[-1]]
    if bad:
        raise RuntimeError(f"A-rep store requested: {bad}")


def exposure_matched_keys(train_keys: Sequence[str], species_of: Mapping[str, str], fold_of: Mapping[str, int],
                          k: int, seed: int) -> List[str]:
    """Exposure-matched sensitivity analysis: training keys of one fold head subsampled per species to
    n_s = min over folds g of the number of species-s files outside g, so every fold head sees the same number of
    files of each species. numpy default_rng(seed), draw without replacement from the sorted keys of each species;
    the order of train_keys is kept."""
    allk = list(species_of)
    sp = sorted(set(species_of.values()))
    nmin = {s: min(sum(1 for x in allk if species_of[x] == s and fold_of[x] != g) for g in range(int(k))) for s in sp}
    rng = np.random.default_rng(int(seed))
    keep = set()
    for s in sp:
        pool = sorted(x for x in train_keys if species_of[x] == s)
        if len(pool) < nmin[s]:
            raise ValueError(f"species {s}: {len(pool)} training files < n_min {nmin[s]}")
        keep.update(pool[i] for i in sorted(rng.choice(len(pool), size=nmin[s], replace=False).tolist()))
    return [x for x in train_keys if x in keep]


def make_folds(keys: Sequence[str], species: Sequence[str], k: int, seed: int,
               groups: Optional[Any] = None) -> pd.DataFrame:
    """Group k-fold of FNJV files by recordist, species-stratified as far as the groups allow.

    Groups are taken largest first (ties in a seeded random order). Each group goes to the fold where it least
    increases  sum_s ((n_fs + g_s) / N_s - 1/k)^2 + ((n_f + g) / N - 1/k)^2  (species shares plus fold size),
    ties to the smaller fold, then the lower fold index. A group never spans two folds.
    groups: optional recordist name -> recordist_group_id (load_group_table or a dict); None groups by the name strings.
    Returns columns key, species, recordist, fold (input order), plus recordist_raw when groups is given."""
    keys = [str(x) for x in keys]
    sp = np.asarray([str(s) for s in species])
    raw = [recordist_of(x) for x in keys]
    if groups is None:                     # group = recordist name string
        grp = np.asarray(raw)
    else:                                  # group = recordist_group_id of the group table
        miss = sorted({r for r in raw if r not in groups})
        if miss:
            raise KeyError(f"recordist names without a group: {miss[:5]}")
        grp = np.asarray([str(groups[r]) for r in raw])
    uniq, inv = np.unique(grp, return_inverse=True)
    sp_u, sp_inv = np.unique(sp, return_inverse=True)
    G = np.zeros((len(uniq), len(sp_u)))
    np.add.at(G, (inv, sp_inv), 1.0)
    size = G.sum(1)
    tot = G.sum(0)
    N = float(len(keys))
    tie = np.random.default_rng(int(seed)).permutation(len(uniq))
    order = np.lexsort((tie, -size))
    cnt = np.zeros((k, len(sp_u)))
    load = np.zeros(k)
    fold_of = np.empty(len(uniq), dtype=int)

    def cost(c_sp, c_n):
        return float(np.sum((c_sp / tot - 1.0 / k) ** 2) + (c_n / N - 1.0 / k) ** 2)

    for gi in order:
        best = None
        for f in range(k):
            inc = cost(cnt[f] + G[gi], load[f] + size[gi]) - cost(cnt[f], load[f])
            cand = (round(inc, 12), load[f], f)
            if best is None or cand < best:
                best = cand
        f = best[2]
        fold_of[gi] = f
        cnt[f] += G[gi]
        load[f] += size[gi]
    out = pd.DataFrame({"key": keys, "species": sp, "recordist": grp, "fold": fold_of[inv]})
    if groups is not None:
        out["recordist_raw"] = raw
    return out


def fold_summary(folds: pd.DataFrame, k: int) -> Dict[str, Any]:
    """Per fold: files, groups, files per species; per species: groups and the folds that hold it."""
    out: Dict[str, Any] = {"k": int(k), "n_files": int(len(folds)), "n_groups": int(folds["recordist"].nunique())}
    out["folds"] = []
    for f in range(k):
        g = folds[folds["fold"] == f]
        out["folds"].append({"fold": f, "n_files": int(len(g)), "n_groups": int(g["recordist"].nunique()),
                             "per_species": {s: int(n) for s, n in g["species"].value_counts().sort_index().items()}})
    sp = {}
    for s, g in folds.groupby("species"):
        sp[str(s)] = {"n_files": int(len(g)), "n_groups": int(g["recordist"].nunique()),
                      "folds": sorted(int(x) for x in g["fold"].unique()),
                      # a species held entirely in one fold is absent from that fold's training set
                      "single_fold": bool(g["fold"].nunique() == 1)}
    out["species"] = sp
    return out


def part_tables(train: pd.DataFrame, parts: Sequence[Mapping[str, Any]]) -> List[pd.DataFrame]:
    """One copy of `train` per part, in table order, with `source` naming the part's store. Rows whose key is in
    part['override_keys'] get the source of the part's override store (read only from there, no fall-back)."""
    out = []
    for p in parts:
        t = train.copy()
        t["source"] = f"FNJV_{p['tag']}"
        ov = p.get("override_keys")
        if ov:
            m = t["key"].astype(str).isin(set(map(str, ov)))
            t.loc[m, "source"] = f"FNJV_{p['tag']}_OVR"
        out.append(t.reset_index(drop=True))
    return out
