"""Synthetic tests of the recordist-group folds (run from the code root: python experiments/dev_rev/test_group_folds.py).
No real data: rev_lib.load_group_table, rev_lib.make_folds(groups=...), rev_lib.exposure_matched_keys and
devu_work.canon_store_paths / head_fingerprint on small made-up tables."""
import os
import sys
import tempfile
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parents[1]
for _p in (str(CODE_ROOT), str(CODE_ROOT / "experiments" / "dev_used"), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ.pop("AUDIT_STORE_ALIASES", None)

import devu_work as W  # noqa: E402
import rev_lib as L  # noqa: E402

COLS = ["name_sha256", "n_files", "recordist_group_id"]


def _fold_text(s):
    s = unicodedata.normalize("NFKD", str(s))
    return " ".join("".join(c for c in s if not unicodedata.combining(c)).casefold().split())


def make_folds_by_name(keys, species, k, seed):
    """make_folds as it groups without a group table (recordist name strings), kept here as the reference."""
    keys = [str(x) for x in keys]
    sp = np.asarray([str(s) for s in species])
    grp = np.asarray([_fold_text(str(x).split("_")[-1]) for x in keys])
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
    return pd.DataFrame({"key": keys, "species": sp, "recordist": grp, "fold": fold_of[inv]})


def synthetic(seed=3, n=240, n_names=24, n_species=4):
    rng = np.random.default_rng(seed)
    names = [f"person {i}" for i in range(n_names)]
    keys, species = [], []
    for i in range(n):
        nm = names[int(rng.integers(0, n_names))]
        keys.append(f"FNJV_{i:07d}_{nm}")
        species.append(f"SP{int(rng.integers(0, n_species))}")
    return keys, species, names


def write_table(rows, path):
    pd.DataFrame([[L.name_sha256(name), n, g] for name, n, g in rows], columns=COLS).to_csv(path, index=False)


def test_load_group_table_fails_closed():
    with tempfile.TemporaryDirectory() as d:
        ok = Path(d) / "ok.csv"
        write_table([["a b", 3, "g_a"], ["a. b", 1, "g_a"], ["", 2, "g_uncertain"]], ok)
        t = L.load_group_table(ok)
        assert len(t) == 3 and {r: t[r] for r in ("a b", "a. b", "")} == {"a b": "g_a", "a. b": "g_a", "": "g_uncertain"}
        assert "a b" in t and "c d" not in t
        dup = Path(d) / "dup.csv"
        write_table([["a b", 3, "g_a"], ["a b", 1, "g_b"]], dup)
        try:
            L.load_group_table(dup)
        except ValueError:
            pass
        else:
            raise AssertionError("duplicate recordist name accepted")
        empty = Path(d) / "empty.csv"
        write_table([["a b", 3, ""]], empty)
        try:
            L.load_group_table(empty)
        except ValueError:
            pass
        else:
            raise AssertionError("empty group id accepted")
    print("ok load_group_table fails closed on duplicate names / empty group ids")


def test_groups_none_unchanged():
    for seed in (1, 7, 20261121):
        keys, species, _ = synthetic(seed)
        for k in (3, 5):
            new = L.make_folds(keys, species, k, seed)
            ref = make_folds_by_name(keys, species, k, seed)
            assert list(new.columns) == list(ref.columns), new.columns
            pd.testing.assert_frame_equal(new, ref)
    print("ok make_folds(groups=None) equals the name-string rule")


def test_groups_one_fold_per_group():
    keys, species, names = synthetic(5)
    groups = {nm: f"g{i // 3}" for i, nm in enumerate(names)}        # three name strings per group
    f = L.make_folds(keys, species, 5, 20261121, groups=groups)
    assert "recordist_raw" in f.columns
    assert list(f["key"]) == keys
    assert f.groupby("recordist")["fold"].nunique().max() == 1
    for g in set(groups.values()):
        raws = [nm for nm, gg in groups.items() if gg == g]
        assert f[f["recordist_raw"].isin(raws)]["fold"].nunique() <= 1, g
    with tempfile.TemporaryDirectory() as d:                         # same folds from a stored table
        write_table([[nm, 1, g] for nm, g in groups.items()], Path(d) / "t.csv")
        pd.testing.assert_frame_equal(f, L.make_folds(keys, species, 5, 20261121,
                                                      groups=L.load_group_table(Path(d) / "t.csv")))
    try:
        L.make_folds(keys, species, 5, 1, groups={names[0]: "g0"})
    except KeyError:
        pass
    else:
        raise AssertionError("recordist name without a group accepted")
    print("ok make_folds(groups=...) keeps every group in one fold")


def test_exposure_matched_equal_counts():
    keys, species, names = synthetic(9, n=400, n_names=40)
    groups = {nm: f"g{i // 2}" for i, nm in enumerate(names)}
    k = 5
    f = L.make_folds(keys, species, k, 11, groups=groups)
    fold_of = dict(zip(f["key"], f["fold"].astype(int)))
    species_of = dict(zip(keys, species))
    counts = []
    for g in range(k):
        train = [x for x in keys if fold_of[x] != g]
        sel = L.exposure_matched_keys(train, species_of, fold_of, k, 100 + g)
        assert sel == [x for x in train if x in set(sel)], "order of train_keys not kept"
        assert len(set(sel)) == len(sel)
        counts.append(pd.Series([species_of[x] for x in sel]).value_counts().sort_index().to_dict())
    assert all(c == counts[0] for c in counts), counts
    sel2 = L.exposure_matched_keys([x for x in keys if fold_of[x] != 0], species_of, fold_of, k, 100)
    sel1 = L.exposure_matched_keys([x for x in keys if fold_of[x] != 0], species_of, fold_of, k, 100)
    assert sel1 == sel2, "same seed gave a different draw"
    print("ok exposure_matched_keys gives equal per-species counts across folds")


def test_canon_identity_without_aliases():
    assert W._STORE_ALIASES == ()
    objs = ["/a/b/c", ["/x", "/y"], ("/x", 1), {"k": ["/p", {"q": "/r"}]}, None, 3.5, {"t": ("/u",)}]
    for o in objs:
        assert W.canon_store_paths(o) is o, o
    spec = {"label": "l", "unit_dir": "/u", "fnjv_dirs": ["/s/a", "/s/b"], "seed": 0, "parts": [{"dirs": ("/s/a",)}]}
    try:
        from pamwsl.provenance import canonical_json, sha256_text
    except ImportError as exc:                       # pamwsl needs pyyaml; the identity above is the core check
        print(f"head_fingerprint comparison skipped ({exc})")
    else:
        ref = sha256_text(canonical_json({k: v for k, v in spec.items() if k not in W.HEAD_VOLATILE}))
        assert W.head_fingerprint(spec) == ref
    assert W.parse_store_aliases("") == ()
    assert W.parse_store_aliases(" /old/=>/new/ ; /o2=>/n2;") == (("/old/", "/new/"), ("/o2", "/n2"))
    print("ok canon_store_paths is the identity without aliases; head_fingerprint unchanged")


if __name__ == "__main__":
    test_load_group_table_fails_closed()
    test_groups_none_unchanged()
    test_groups_one_fold_per_group()
    test_exposure_matched_equal_counts()
    test_canon_identity_without_aliases()
    print("ALL OK")
