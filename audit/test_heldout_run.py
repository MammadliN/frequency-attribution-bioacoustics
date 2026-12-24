"""Tests of audit/heldout_run.py without data (run from the code root: python audit/test_heldout_run.py).
Temporary AUDIT_SPLIT_DIR only; synthetic audio and embeddings."""
import io
import json
import os
import sys
import tempfile
from contextlib import redirect_stderr
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
_TMP = tempfile.TemporaryDirectory()
SDIR = Path(_TMP.name) / "split_state"
os.environ["AUDIT_SPLIT_DIR"] = str(SDIR)
for v in ("PAMWSL_TEST_RUN", "SLURM_JOB_ID"):
    os.environ.pop(v, None)
from audit import splits as S  # noqa: E402
from audit import heldout_run as HR  # noqa: E402
from audit import stats as ST  # noqa: E402


def quiet(argv):
    with redirect_stderr(io.StringIO()) as e:
        rc = HR.main(argv)
    return rc, e.getvalue()


def t_variants():
    R = 3
    names = [v["name"] for v in HR.core_variants(R)]
    assert len(names) == len(set(names)) == 1 + 2 * 2 * R
    assert {"clean_shap_31", "clean_tp_fnjv_r2", "clean_tp_pr_fnjvplant_r0"} <= set(names)
    return True


def t_access_refusals(tmp: Path):
    """Argument rules; test-run access only through PAMWSL_TEST_RUN=1 in the stage's own process; dry runs refuse
    while it is set."""
    SDIR.mkdir(parents=True, exist_ok=True)
    assert quiet(["--stage", "H01"])[0] == 2                     # encoder required
    assert quiet(["--stage", "H00", "--encoder", "birdnet"])[0] == 2
    assert quiet(["--stage", "H09"])[0] == 2
    plan = tmp / "params.md"
    plan.write_text("```audit-params\n" + json.dumps(__import__("test_stats").dummy_params()) + "\n```\n",
                    encoding="utf-8")
    os.environ["AUDIT_SPLIT_DIR"] = str(SDIR)                      # test_stats import set its own dir
    # the dry run refuses while the test-run flag is set (and never sets it)
    os.environ[S.TEST_RUN_ENV] = "1"
    try:
        rc, err = quiet(["--dry-run-adev", "--params", str(plan), "--stage", "H00"])
        assert rc == 2 and S.TEST_RUN_ENV in err, err
    finally:
        os.environ.pop(S.TEST_RUN_ENV, None)
    # the test run sets the flag in its own process before anything is loaded (an incomplete parameter file stops it)
    bad = tmp / "bad.md"
    bad.write_text("```audit-params\n{\"R\": 5}\n```\n", encoding="utf-8")
    try:
        rc, err = quiet(["--stage", "H00", "--params", str(bad)])
        assert rc == 2 and "ParamsError" in err and os.environ.get(S.TEST_RUN_ENV) == "1", err
    finally:
        os.environ.pop(S.TEST_RUN_ENV, None)
    # open_stage: test run fails closed without the flag; dry run refuses with it
    params = __import__("test_stats").dummy_params()
    held, dry = _hctx(tmp / "held", params, dry=False), _hctx(tmp / "dry", params, dry=True)
    try:
        HR.open_stage(held, "H00", "x")
        return False
    except S.SplitError:
        pass
    HR.open_stage(dry, "H00", "x")
    os.environ[S.TEST_RUN_ENV] = "1"
    try:
        HR.open_stage(held, "H00", "x")
        try:
            HR.open_stage(dry, "H00", "x")
            return False
        except HR.RunError as exc:
            assert S.TEST_RUN_ENV in str(exc)
    finally:
        os.environ.pop(S.TEST_RUN_ENV, None)
    return True


def t_guard_dev(tmp: Path):
    os.environ["AUDIT_SPLIT_DIR"] = str(tmp / "empty")            # no state: fail closed for every INCT* key
    S._CACHE.clear()
    try:
        HR.guard_dev(["INCT4_20200101_000000"])
        return False
    except HR.RunError:
        pass
    HR.guard_dev(["FNJV_1_x"])
    os.environ["AUDIT_SPLIT_DIR"] = str(SDIR)
    S._CACHE.clear()
    return True


# ------------------------------------------------------------------ H06, H09, H07 (synthetic only)
SP15 = ["DENMIN", "BOARAN", "DENNAN", "LEPFUS", "SCIFUS", "PHYALB", "PHYCUV", "PHYNAT", "BOAFAB", "BOABIS", "LEPPOD",
        "LEPLAT", "SPHSUR", "SCIPER", "PITAZU"]
PL7 = ["DENNAN", "SCIFUS", "PHYALB", "PHYNAT", "BOABIS", "LEPPOD", "SPHSUR"]


def _head(path: Path, rng, dim: int) -> None:
    import torch
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"linear.weight": torch.tensor(rng.normal(0, 0.5, (15, dim)), dtype=torch.float32),
                "linear.bias": torch.tensor(rng.normal(0, 0.5, 15), dtype=torch.float32)}, path)
    (path.parent / "DONE").write_text("x")


def _set_root(tmp: Path) -> Path:
    os.environ["AUDIT_ROOT"] = str(tmp / "auditroot")
    return tmp / "auditroot"


def _plan_files(root: Path, pooled, extra, don) -> None:
    pdir = root / "plan"
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / "recipients.json").write_text(json.dumps({"pooled": pooled, "extra": extra}), encoding="utf-8")
    (pdir / "donors.csv").write_text(don.to_csv(index=False, lineterminator="\n"), encoding="utf-8")
    (pdir / "PLAN_HASHES.json").write_text(json.dumps({"recipients_json": S.sha256_file(pdir / "recipients.json"),
                                                       "donors_csv": S.sha256_file(pdir / "donors.csv")}),
                                           encoding="utf-8")


def _hctx(root: Path, params, dry: bool, encoder=None):
    """HCtx without the parameter file / path profile (synthetic tests only)."""
    import yaml
    c = object.__new__(HR.HCtx)
    c.dry, c.encoder, c.params, c.R = dry, encoder, params, int(params["R"])
    c.plan_path, c.plan_sha256 = Path("synthetic"), "0" * 64
    c.paths = type("P", (), {"profile": "local"})()
    c.species, c.planted = list(SP15), list(PL7)
    c.ucfg = yaml.safe_load((HR.CODE_ROOT / "experiments/dev_used/config.yaml").read_text(encoding="utf-8"))
    c.bcfg = yaml.safe_load((HR.CODE_ROOT / "experiments/dev_band/config.yaml").read_text(encoding="utf-8"))
    c.root, c.tf_set = root, ("tf437" if dry else "test_tf")
    c.pooled_sets = ["adev"] if dry else ["arep", "test"]
    c.logfile = root / "logs" / "test.log"
    return c


def t_h06_h09(tmp: Path):
    """H06 on synthetic embeddings: truth from strong events, scores = the clamped lin pooling of rev_lib, restart
    without error; H09: the injection table on the shared resampling matrix, mean logit change of a planted head."""
    import pandas as pd
    import torch
    import pamwsl.birdnet as bn
    ST.ref_paths()
    import rev_lib as L
    old_root, old_w = os.environ.get("AUDIT_ROOT"), os.environ.get("AUDIT_SCORE_WORKERS")
    _set_root(tmp)
    os.environ["AUDIT_SCORE_WORKERS"] = "1"
    rng = np.random.default_rng(3)
    dim, arms = 6, ["full", "bm10"]
    try:
        from audit import roots
        params = __import__("test_stats").dummy_params()
        params["heads"].update(u_arms=arms, checkpoints=["best_micro", "last"])
        ctx = _hctx(tmp / "held", params, dry=False, encoder="birdnet")
        ctx.eroot, ctx.dim, ctx.B = ctx.root / "birdnet", dim, 50
        for a in arms:
            for sd in params["heads"]["seeds"]:
                for ck in params["heads"]["checkpoints"]:
                    _head(roots.u_run("birdnet") / "heads" / f"{a}__bce__s{sd}" / f"{ck}.pt", rng, dim)
        keys = [f"SYNA_{i}" for i in range(12)]
        pooled = [{"key": k, "set": "arep" if i < 5 else "test", "site": "S1"} for i, k in enumerate(keys)]
        _plan_files(ctx.root, pooled, {"test_tf": []}, pd.DataFrame({"key": keys}))
        Y = np.zeros((len(keys), 15), bool)
        Y[:7, 0] = Y[3:, 1] = True
        for arm in ["full"] + [f"val_plant_m{abs(int(x))}" for x in HR.INJ_LEVELS]:
            for k in keys:
                bn.save_npz(ctx.eroot / "arms" / arm / bn.npz_name(k), rng.normal(0, 1, (3, dim)).astype(np.float32),
                            np.arange(3), np.arange(3))
        tab = pd.DataFrame({"key": keys})
        saved = HR.tables_by_scope, HR.build_truth
        HR.tables_by_scope = lambda c: (None, {"pooled": tab, "test_tf": tab.iloc[:0]}, {})
        HR.build_truth = lambda c, t, out: HR._savez_atomic(out, {"keys": np.array(list(t["key"])), "Y_bag": Y})
        try:
            HR.stage_h06(ctx)
            HR.stage_h06(ctx)                                              # restart: nothing to do
        finally:
            HR.tables_by_scope, HR.build_truth = saved
        heads = json.loads((ctx.eroot / "scores" / "heads.json").read_text())
        assert len(heads) == 2 * 1 * 2 * 2 and len({h["path"] for h in heads}) == len(heads)
        Sc = np.load(ctx.eroot / "scores" / "arm_val_plant_m20__pooled.npy")
        worst = 0.0
        for i in (0, 11):
            E, _, _ = bn.load_npz(ctx.eroot / "arms" / "val_plant_m20" / bn.npz_name(keys[i]))
            for j, h in enumerate(heads):
                st = {k: v.numpy().astype(np.float64) for k, v in torch.load(h["path"], weights_only=True).items()}
                worst = max(worst, float(np.max(np.abs(Sc[i, j] - L.lin_pool_logit(
                    E.astype(np.float64) @ st["linear.weight"].T + st["linear.bias"])))))
        assert Sc.shape == (12, 8, 15) and worst < 1e-5, worst
        HR.stage_h09(ctx)
        t = pd.read_csv(ctx.eroot / "inputs" / "injection_h5.csv")
        assert len(t) == 2 * 2 * 3 and set(t["injection_db"]) == {-30.0, -20.0, -10.0}
        # mean logit change on planted classes, recomputed from the stored scores
        r = t[(t["head_arm"] == "full") & (t["checkpoint"] == "last") & (t["injection_db"] == -20.0)].iloc[0]
        js = [j for j, h in enumerate(heads) if h["arm"] == "full" and h["ck"] == "last"]
        C0 = np.load(ctx.eroot / "scores" / "arm_full__pooled.npy")
        pl = [i for i, s in enumerate(SP15) if s in PL7]
        exp = float((Sc[:, js].astype(np.float64) - C0[:, js].astype(np.float64))[:, :, pl].mean())
        assert abs(r["dlogit_pl"] - exp) < 1e-5, (r["dlogit_pl"], exp)
    finally:
        for k, v in (("AUDIT_ROOT", old_root), ("AUDIT_SCORE_WORKERS", old_w)):
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return True


def _h07_params():
    p = __import__("test_stats").dummy_params()
    p["h07"] = {"families": ["stubfam", "known"], "seeds": [0, 1], "checkpoints": ["best_micro", "last"],
                "primary_checkpoint": "best_micro", "frozen_seeds": [0, 1], "reference_ck_frozen": "best_micro",
                "species_list": ["DENMIN", "BOARAN", "DENNAN", "LEPFUS"], "planted_kept": ["DENNAN", "PHYALB"],
                "min_donor_pairs": 3, "seed_boot_seed": "h07-test"}
    return p


def t_h07_pipeline(tmp: Path):
    """H07 VARIANTS (in-process, synthetic audio) = run_band.build_signals with the H00 donors; SCORE of stub FT
    checkpoints = ft_common.score_recordings; FROZEN = run_band.bag_logits on the H02 embeddings, dry-run parity
    with a FROZENREF-like root bit-identical."""
    import pandas as pd
    import pamwsl.birdnet as bn
    ST.ref_paths()
    F = HR._fa().F
    import run_band as RB
    import atest_transplant as AT
    old_root = os.environ.get("AUDIT_ROOT")
    _set_root(tmp)
    rng = np.random.default_rng(5)
    try:
        from audit import roots
        params = _h07_params()
        root = tmp / "dry"
        ctx = _hctx(root, params, dry=True)
        keys = ["SYNA_1", "SYNA_2", "SYNA_3", "SYNA_4"]
        train = pd.DataFrame({"key": ["FNJV_d0", "FNJV_d1", "FNJV_d2"], "label_code": ["DENMIN", "DENNAN", "BOARAN"],
                              "audio_path": [f"/fnjv/FNJV_d{i}.wav" for i in range(3)]})
        drows = [{"key": k, "src": "fnjv", "round": r, "donor_key": f"FNJV_d{(i + r) % 3}",
                  "donor_path": f"/elsewhere/FNJV_d{(i + r) % 3}.wav",
                  "donor_species": train["label_code"][(i + r) % 3]} for i, k in enumerate(keys) for r in range(2)]
        drows += [{"key": k, "src": "field", "round": 0, "donor_key": keys[(i + 1) % 4], "donor_path": "-",
                   "donor_species": ""} for i, k in enumerate(keys)]
        don = pd.DataFrame(drows)
        pooled = [{"key": k, "set": "adev", "site": "S1"} for k in keys]
        _plan_files(root, pooled, {"tf437": []}, don)
        pt = pd.DataFrame({"key": keys, "audio_path": [f"/a/{k}.wav" for k in keys], "collection": "S1",
                           "label_code": ["DENMIN", "", "BOARAN", ""], "strong_events": [[], [], [], []],
                           "set": "adev"})
        audio = {k: rng.normal(0, 0.1, 32000 * (3 + i)) for i, k in enumerate(keys)}
        audio.update({f"FNJV_d{i}": rng.normal(0, 0.2, 32000 * 2 + 77 * i) for i in range(3)})
        orig, saved = RB._mono, HR.tables_by_scope
        RB._mono = lambda path, key, s, arm: audio[key].astype(np.float64)
        HR.tables_by_scope = lambda c: (train, {"pooled": pt, "tf437": pt.iloc[:0]}, {})
        try:
            HR.stage_h07_variants(ctx, 0, 1, workers=1)
            HR.stage_h07_variants(ctx, 0, 1, workers=1)            # restart: nothing to do
            vl = HR.core_variants(2)
            ok_v = True
            for i, k in enumerate(keys):
                task = {"key": k, "audio_path": f"/a/{k}.wav", "sr": 32000, "cfg": ctx.bcfg, "variants": vl,
                        "todo": [v["name"] for v in vl], "plant": ctx.rb_plant_spec(), "plant_donor": ctx.rb_plant_spec(),
                        "bm10": ctx.bm10_spec(), "planted": ctx.planted,
                        "donors": [dict(d, donor_path=f"/fnjv/{d['donor_key']}.wav") for d in drows
                                   if d["key"] == k and d["src"] == "fnjv"], "out_root": ""}
                for name, y in RB.build_signals(task):
                    ok_v &= bool(np.array_equal(np.load(root / "ft" / "var" / name / f"{k}.npy"),
                                                np.asarray(y, np.float32)))
            assert ok_v and len(list((root / "ft" / "var").iterdir())) == 9
        finally:
            RB._mono, HR.tables_by_scope = orig, saved
        with np.load(root / "ft" / "truth_pooled.npz") as t:
            assert np.array_equal(t["Y_bag"], AT.truth_matrix(pt, SP15)) and t["Y_bag"].sum() == 2
        # SCORE: stub checkpoints (3 arms x 2 seeds x 2 checkpoints)
        arms, cks = ["full", "bm10", "plant_m20"], ["best_micro", "last"]
        fdir = tmp / "ftmodels"
        recipe = {"bags_per_batch": 2, "windows_per_bag": 2, "encoder_lr": 1e-3, "head_lr": 1e-3, "adam_eps": 1e-8,
                  "weight_decay": 0.0, "grad_clip": 1.0, "score_batch": 16}
        for a in arms:
            for sd in (0, 1):
                d = fdir / "stubfam" / "models" / f"{a}__bce__s{sd}"
                eng = F.make_stub_engine(recipe, sd + 10 * arms.index(a), 15, 20261121)
                for ck in cks:
                    eng.write_weights(d / ck, {"engine": "stub", "n_classes": 15, "species": SP15, "ck": ck})
                (d / "DONE").write_text("x")
        fctx = type("FC", (), {})()
        fctx.cfg = {"arms": arms, "checkpoints": cks, "loss": "bce"}
        fctx.family_cfg = lambda f: {"seeds": [0, 1], "recipe": {"score_batch": 16}}
        fctx.units = lambda f: [{"family": f, "arm": a, "loss": "bce", "seed": s, "label": f"{a}__bce__s{s}"}
                                for a in arms for s in (0, 1)]
        fctx.unit_dir = lambda f, lab: fdir / f / "models" / lab
        try:
            HR.stage_h07_score(ctx, "cnn", fctx=fctx, check_host=False)        # not a plan family
            return False
        except HR.RunError:
            pass
        HR.stage_h07_score(ctx, "stubfam", fctx=fctx, check_host=False)
        heads = json.loads((root / "ft" / "stubfam" / "scores" / "heads.json").read_text())
        fns = [F.load_model(h["path"])[0] for h in heads]
        bag, _, _ = F.score_recordings(fns, F.EvalSet(keys, [root / "ft" / "var" / "clean_tp_fnjvplant_r1" / f"{k}.npy"
                                                             for k in keys]), 16)
        S = np.load(root / "ft" / "stubfam" / "scores" / "clean_tp_fnjvplant_r1.npy")
        assert S.shape == (4, 12, 15) and np.array_equal(S, np.transpose(bag, (1, 0, 2)).astype(np.float32))
        try:                                                    # a checkpoint with another class order is refused
            HR._fa().score_family(heads, keys, root / "ft" / "var", ["clean_shap_31"], tmp / "x", 16, "t",
                                  species=SP15[::-1])
            return False
        except RuntimeError as exc:
            assert "class order" in str(exc) and not (tmp / "x" / "clean_shap_31.npy").exists()
        try:
            HR.h07_host_ok("local", "cnn")
            return False
        except HR.RunError:
            pass
        HR.h07_host_ok("toaster", "cnn")
        HR.h07_host_ok("pegasus", "perch_full")
        # FROZEN: main-run-like perch2n heads on synthetic H02 embeddings; dry-run parity with a FROZENREF-like root
        dim = 8
        for a in arms:
            for sd in (0, 1):
                for ck in cks:
                    _head(roots.u_run("perch2n") / "heads" / f"{a}__bce__s{sd}" / f"{ck}.pt", rng, dim)
        for v in vl:
            for k in keys:
                e = rng.normal(0, 1, (int(rng.integers(1, 4)), dim)).astype(np.float32)
                bn.save_npz(root / "perch2n" / "emb" / v["name"] / f"{k}.npz", e, np.arange(len(e)), np.arange(len(e)))
        HR.stage_h07_frozen(ctx)                       # no reference root yet: no parity file
        fh = json.loads((root / "ft" / "frozen" / "scores" / "heads.json").read_text())
        import torch
        W = np.concatenate([torch.load(h["path"], weights_only=True)["linear.weight"].numpy() for h in fh]).astype(np.float64)
        b = np.concatenate([torch.load(h["path"], weights_only=True)["linear.bias"].numpy() for h in fh]).astype(np.float64)
        Sf = np.load(root / "ft" / "frozen" / "scores" / "clean_tp_fnjv_r1.npy")
        e, _, _ = bn.load_npz(root / "perch2n" / "emb" / "clean_tp_fnjv_r1" / "SYNA_3.npz")
        assert np.array_equal(Sf[2], RB.bag_logits(e, W, b, len(fh), 15).astype(np.float32))
        ref = roots.sub("ft", "frozen_ref", "perch2n")
        (ref / "scores").mkdir(parents=True)
        (ref / "plan.json").write_text(json.dumps({"keys": keys[::-1]}))           # other row order on purpose
        (ref / "scores" / "heads.json").write_text(json.dumps(fh))
        for v in vl:
            np.save(ref / "scores" / f"{v['name']}.npy", np.load(root / "ft" / "frozen" / "scores" / f"{v['name']}.npy")[::-1])
        HR.stage_h07_frozen(ctx)
        par = json.loads((root / "ft" / "frozen" / "DRYRUN_PARITY_H07.json").read_text())
        assert par["all_bit_identical"] and par["heads_json_equal"] and par["max_abs_diff"] == 0.0
    finally:
        if old_root is None:
            os.environ.pop("AUDIT_ROOT", None)
        else:
            os.environ["AUDIT_ROOT"] = old_root
    return True


def _known_scores(root: Path, keys, dsp, seeds, dA, dG, R: int) -> None:
    """Score root with known effects (selfcheck_ft_atest.write_root rule): tp_fnjv adds alpha on the donor's class,
    tp_fnjvplant adds gamma on every class when the donor is planted; full - bm10 = f dA[s], plant_m20 - bm10 = f dG[s],
    f = 1 (best_micro) or 0.5 (last). Dyadic values: exact in float32."""
    heads = [{"arm": a, "loss": "bce", "seed": s, "ck": ck, "path": f"/x/{a}/{s}/{ck}"}
             for a in ("full", "bm10", "plant_m20") for s in seeds for ck in ("best_micro", "last")]
    (root / "scores").mkdir(parents=True, exist_ok=True)
    (root / "scores" / "heads.json").write_text(json.dumps(heads))
    rng = np.random.default_rng(len(str(root)))
    base = rng.integers(-3, 4, size=(len(keys), 1, 15)).astype(np.float64)
    H = len(heads)
    alpha, gamma = np.zeros(H), np.zeros(H)
    for j, h in enumerate(heads):
        f = 1.0 if h["ck"] == "best_micro" else 0.5
        i = seeds.index(h["seed"])
        alpha[j] = 0.0625 + (f * dA[i] if h["arm"] == "full" else 0.0)
        gamma[j] = 0.03125 + (f * dG[i] if h["arm"] == "plant_m20" else 0.0)
    for v in HR.core_variants(R):
        z = np.repeat(base, H, axis=1)
        if v["op"] == "tp" and v["donor"] == "fnjv":
            hit = np.array([[1.0 if dsp[i, v["round"]] == c else 0.0 for c in SP15] for i in range(len(keys))])
            z = z + hit[:, None, :] * alpha[None, :, None]
        if v["op"] == "tp" and v["donor"] == "fnjvplant":
            hit = np.array([1.0 if dsp[i, v["round"]] in PL7 else 0.0 for i in range(len(keys))])
            z = z + hit[:, None, None] * gamma[None, :, None]
        np.save(root / "scores" / f"{v['name']}.npy", z.astype(np.float32))


def t_h07_analyze(tmp: Path):
    """H07 ANALYZE on known-effect scores: Delta_R and its two-level replicates exact, shared stratified matrix
    (audit.stats.Resampler over A-rep / test), per-set rows from the blocks, precondition, sensitivity checkpoint."""
    import pandas as pd
    ST.ref_paths()
    FA = HR._fa()
    params = _h07_params()
    params["R"], params["B"], params["boot_seed"] = 3, 400, 13
    R, n = 3, 40
    root = tmp / "held"
    ctx = _hctx(root, params, dry=False)
    keys = [f"SYNR_{i:02d}" for i in range(16)] + [f"SYNT_{i:02d}" for i in range(n - 16)]
    sets = ["arep"] * 16 + ["test"] * (n - 16)
    rng = np.random.default_rng(9)
    pool = np.array(["DENMIN", "BOARAN", "DENNAN", "LEPFUS", "PHYALB"], dtype=object)
    dsp = pool[rng.integers(0, len(pool), size=(n, R))]
    don = pd.DataFrame([{"key": k, "src": "fnjv", "round": r, "donor_key": f"FNJV_{i}_{r}", "donor_path": "-",
                         "donor_species": dsp[i, r]} for i, k in enumerate(keys) for r in range(R)])
    _plan_files(root, [{"key": k, "set": s, "site": "S"} for k, s in zip(keys, sets)], {"test_tf": []}, don)
    Y = np.zeros((n, 15), bool)
    Y[:5, SP15.index("LEPFUS")] = True
    (root / "ft").mkdir(parents=True)
    np.savez(root / "ft" / "truth_pooled.npz", keys=np.array(keys), Y_bag=Y)
    seeds = [0, 1]
    dA_f, dG_f = 0.125 * np.array([0.75, 1.25]), np.array([0.75, 1.25])
    dA_m, dG_m = np.array([0.03125, 0.0625]), np.array([1.5, 2.0])
    _known_scores(root / "ft" / "frozen", keys, dsp, seeds, dA_f, dG_f, R)
    _known_scores(root / "ft" / "known", keys, dsp, seeds, dA_m, dG_m, R)
    for m in ("frozen", "known"):
        (root / "ft" / m / "donors.csv").write_text(don.to_csv(index=False))
    out = HR.stage_h07_analyze(ctx, ["known"])
    rs = ST.Resampler(sets, 400, 13)
    w = FA.seed_weights("known", 2, 400, "h07-test")
    d_b2 = 0.125 - (w @ dA_m) / (w @ dG_m)
    r_bm = [r for r in out["results"] if r["family"] == "known" and r["ck"] == "best_micro"][0]
    r_last = [r for r in out["results"] if r["family"] == "known" and r["ck"] == "last"][0]
    exp_pt = 0.125 - dA_m.mean() / dG_m.mean()
    assert abs(r_bm["delta_R"] - exp_pt) < 1e-12 and r_bm["role"] == "estimate" and r_last["role"] == "sensitivity"
    assert abs(r_last["delta_R"] - (0.125 - 0.5 * dA_m.mean() / (0.5 * dG_m.mean()))) < 1e-12
    assert np.allclose(r_bm["two_level"]["ci95"], np.nanpercentile(d_b2, [2.5, 97.5]), atol=1e-12)
    assert r_bm["precondition"]["ok"] and out["info"]["resampling_sha256"] == rs.sha256()
    assert out["info"]["strata"] == ["arep", "test"] and out["info"]["R"] == 3
    ps = [p for p in out["per_set"] if p.get("family") == "known" and p["ck"] == "best_micro"]
    assert {p["set"] for p in ps} == {"arep", "test"} and all(abs(p["delta_R"] - exp_pt) < 1e-12 for p in ps)
    adir = root / "ft" / "analysis" / "known"                          # E: one write-once folder per family set
    assert sorted(f.name for f in adir.iterdir()) == sorted(HR.H07_ANALYSIS_FILES)
    before = (adir / "h07_results.json").read_bytes()
    try:
        HR.stage_h07_analyze(ctx, ["known"])
        return False
    except ST.WriteOnceError:
        pass
    assert (adir / "h07_results.json").read_bytes() == before
    bad = dict(params, h07={k: v for k, v in params["h07"].items() if k != "seed_boot_seed"})
    try:
        HR.stage_h07_analyze(_hctx(root, bad, dry=False), ["known"])
        return False
    except ST.ParamsError:
        pass
    return True


def t_h07_cli(tmp: Path):
    """H07 argument rules (as every stage)."""
    assert quiet(["--stage", "H07"])[0] == 2                              # no step
    assert quiet(["--stage", "H07", "--step", "SCORE"])[0] == 2           # no family
    assert quiet(["--stage", "H07", "--step", "ANALYZE", "--encoder", "perch2n"])[0] == 2
    assert quiet(["--stage", "H06", "--encoder", "birdnet", "--step", "SCORE"])[0] == 2
    assert S.TEST_RUN_ENV not in os.environ                                # argument errors stop before the flag
    return True


# ------------------------------------------------------------------ requeue and shard handling
class Skip(Exception):
    pass


def _need_torch():
    try:
        import torch  # noqa: F401
    except ImportError:
        raise Skip("torch not installed")


def t_requeue(tmp: Path):
    """I: USR1 / TERM -> exit 75 (the requeue code of slurm/run_cpu.sh); a signal while a write-once group is written
    is held back until the group is complete, and the stage then ends normally."""
    import subprocess
    pre = ("import sys, signal, time\nsys.path.insert(0, sys.argv[1])\nfrom audit import heldout_run as HR\n"
           "HR.install_requeue_handlers()\n")
    plain = pre + "signal.raise_signal(signal.SIGTERM)\ntime.sleep(5)\nsys.exit(3)\n"
    p = subprocess.run([sys.executable, "-c", plain, str(HR.CODE_ROOT)], capture_output=True, text=True, timeout=120)
    assert p.returncode == HR.REQUEUE_RC and "exit 75" in p.stdout, (p.returncode, p.stdout, p.stderr)
    held = pre + ("out = open(sys.argv[2], 'w')\nwith HR.critical():\n    signal.raise_signal(signal.SIGTERM)\n"
                  "    time.sleep(0.2)\n    out.write('complete')\n    out.close()\nsys.exit(0)\n")
    f = tmp / "group.txt"
    p = subprocess.run([sys.executable, "-c", held, str(HR.CODE_ROOT), str(f)], capture_output=True, text=True,
                       timeout=120)
    assert p.returncode == 0 and f.read_text() == "complete" and "ends normally" in p.stdout, \
        (p.returncode, p.stdout, p.stderr)
    return True


def t_parallel_truth_writes(tmp: Path):
    """J: parallel writers of the same npz (H07 VARIANTS shards writing ft/truth_pooled.npz) use their own temporary
    names (host + pid) and an atomic rename: no error, the file holds the content, no temporary file is left."""
    import subprocess
    out = tmp / "ft" / "truth_pooled.npz"
    code = ("import sys, numpy as np; sys.path.insert(0, sys.argv[1]); from audit import heldout_run as HR; "
            "from pathlib import Path\n"
            "d = {'keys': np.array(['a', 'b', 'c']), 'Y_bag': np.eye(3, dtype=bool)}\n"
            "for _ in range(40):\n    HR._savez_atomic(Path(sys.argv[2]), d)\n")
    ps = [subprocess.Popen([sys.executable, "-c", code, str(HR.CODE_ROOT), str(out)], stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, text=True) for _ in range(3)]
    res = [(p.wait(timeout=300), p.stderr.read()) for p in ps]
    # Windows cannot replace a file another process holds open for a moment (PermissionError); POSIX renames never
    # fail this way. Only that Windows error is tolerated here; the name rule is what this test checks.
    for rc, err in res:
        assert rc == 0 or (os.name == "nt" and "PermissionError" in err), err
    with np.load(out) as z:
        assert list(z["keys"]) == ["a", "b", "c"] and z["Y_bag"].sum() == 3
    assert [f.name for f in out.parent.iterdir()] == ["truth_pooled.npz"]
    assert HR._tmp_name(out).name.startswith("truth_pooled.tmp_") and str(os.getpid()) in HR._tmp_name(out).name
    return True


def t_write_once_h09(tmp: Path):
    """H09 refuses before any work when its write-once output exists; B and seed of the test run / the dry run."""
    params = __import__("test_stats").dummy_params()
    ctx = _hctx(tmp / "held", params, dry=False, encoder="birdnet")
    ctx.eroot = ctx.root / "birdnet"
    (ctx.eroot / "inputs").mkdir(parents=True)
    (ctx.eroot / "inputs" / "injection_h5.csv").write_bytes(b"x")
    try:
        HR.stage_h09(ctx)
        return False
    except ST.WriteOnceError as exc:
        assert "write-once" in str(exc)
    assert HR.boot_params(_hctx(tmp, params, dry=True)) == (1000, 20261118)       # dry run = development B / seed
    assert HR.boot_params(ctx) == (int(params["B"]), int(params["boot_seed"]))
    return True


def t_param_checks():
    """The parameter file of the repository passes every check; an h07 list that differs from config_ft.yaml, a missing
    key and a missing arm are refused."""
    p = ST.read_params(HR.DEFAULT_PARAMS)
    HR.param_checks(p)
    for mutate, what in ((lambda q: q["h07"].pop("min_donor_pairs"), "h07.min_donor_pairs"),
                         (lambda q: q["h07"].update(seeds=[0, 1]), "h07"),
                         (lambda q: q["heads"].update(u_arms=["full"]), "heads.u_arms")):
        q = json.loads(json.dumps(p))
        mutate(q)
        try:
            HR.param_checks(q)
            return False
        except ST.ParamsError as exc:
            assert what in str(exc), (what, str(exc))
    return True


def run():
    n = skipped = 0
    tests = ((t_variants, ()), (t_access_refusals, ("tmp",)), (t_guard_dev, ("tmp",)),
             (t_h07_cli, ("tmp",)), (t_h06_h09, ("tmp",)), (t_h07_pipeline, ("tmp",)), (t_h07_analyze, ("tmp",)),
             (t_param_checks, ()), (t_requeue, ("tmp",)), (t_parallel_truth_writes, ("tmp",)),
             (t_write_once_h09, ("tmp",)))
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        for i, (fn, args) in enumerate(tests):
            sub = Path(t) / f"t{i}"
            sub.mkdir()
            try:
                if fn in (t_h06_h09, t_h07_pipeline):
                    _need_torch()
                ok = fn(*[sub for _ in args])
            except Skip as exc:
                print(f"  SKIP {fn.__name__}: {exc}")
                skipped += 1
                continue
            assert ok, fn.__name__
            print(f"  ok {fn.__name__}")
            n += 1
    print(f"test_heldout_run: {n}/{len(tests)} passed, {skipped} skipped")


if __name__ == "__main__":
    run()
