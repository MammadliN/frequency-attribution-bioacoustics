"""Synthetic tests of audit/stats.py (run from the code root: python audit/test_stats.py). No real data, no split
state: AUDIT_SPLIT_DIR points to a temporary folder for the whole run."""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
_TMP = tempfile.TemporaryDirectory()
os.environ["AUDIT_SPLIT_DIR"] = _TMP.name
from audit import stats as ST  # noqa: E402


def dummy_params():
    p = ST.params_template()
    p.update(R=2, B=200, boot_seed=7, donor_seed="x", encoders=["e"], sets=["a", "b"],
             n_expected={"arep": 1, "test": 1, "test_tf": 1})
    p["heads"] = {"u_arms": ["full"], "losses": ["bce"], "seeds": [0, 1], "checkpoints": ["best_micro"]}
    return p


def t_validate_rules():
    """Rules of validate_params beyond the types: B > 0, n_expected with arep / test / test_tf."""
    import json
    for mutate, what in ((lambda q: q.update(B=0), "B 0"),
                         (lambda q: q["n_expected"].pop("test_tf"), "n_expected.test_tf"),
                         (lambda q: q["n_expected"].update(arep=0), "n_expected.arep")):
        q = json.loads(json.dumps(dummy_params()))
        mutate(q)
        try:
            ST.validate_params(q)
            return False
        except ST.ParamsError as exc:
            assert what in str(exc), (what, str(exc))
    ST.validate_params(dummy_params())
    return True


def t_write_once(tmp=None):
    """E: write_new_file refuses an existing file and leaves no temporary file."""
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "x" / "RESULTS.json"
        ST.write_new_file(f, b"one")
        assert f.read_bytes() == b"one"
        try:
            ST.write_new_file(f, b"two")
            return False
        except ST.WriteOnceError:
            pass
        assert f.read_bytes() == b"one" and [q.name for q in f.parent.iterdir()] == ["RESULTS.json"]
        try:
            ST.refuse_existing([f, Path(d) / "y"], "H09")
            return False
        except ST.WriteOnceError as exc:
            assert "RESULTS.json" in str(exc)
    return True


def t_params():
    try:
        ST.validate_params(ST.params_template())
        return False
    except ST.ParamsError:
        pass
    p = dummy_params()
    ST.validate_params(p)
    txt = "plan text\n```audit-params\n" + __import__("json").dumps(p) + "\n```\nmore\n"
    assert ST.parse_params_text(txt)["R"] == 2
    p["heads"]["seeds"] = None
    try:
        ST.validate_params(p)
        return False
    except ST.ParamsError:
        return True


def t_resampler():
    strata = ["arep"] * 7 + ["test"] * 12 + ["arep"] * 3
    rs = ST.Resampler(strata, 300, 5)
    st = np.asarray(strata)
    for b in range(rs.B):
        assert all(st[rs.idx[b, rs.rows[s]]].tolist() == [s] * len(rs.rows[s]) for s in rs.rows)
        assert rs.counts[b, st == "arep"].sum() == 10 and rs.counts[b, st == "test"].sum() == 12
    assert np.array_equal(rs.idx, ST.Resampler(strata, 300, 5).idx)
    one = ST.Resampler(["x"] * 9, 50, 20261121)            # single stratum = the reference resample matrix
    assert np.array_equal(one.idx, np.random.default_rng(20261121).integers(0, 9, size=(50, 9)))
    return True


def run():
    tests = [t_params, t_resampler, t_validate_rules, t_write_once]
    n = 0
    for t in tests:
        ok = t()
        assert ok, t.__name__
        print(f"  ok {t.__name__}")
        n += 1
    real = Path(__file__).resolve().parent / "split_state"
    assert Path(os.environ["AUDIT_SPLIT_DIR"]) != real
    print(f"test_stats: {n}/{len(tests)} passed")


if __name__ == "__main__":
    run()
