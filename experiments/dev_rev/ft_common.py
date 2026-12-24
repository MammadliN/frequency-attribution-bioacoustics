"""Development study: fine-tuned Perch 2.0 and a from-scratch CNN trained on FNJV audio.

Question: do archive-trained models rely more on the archive-only >10 kHz band (H) when the encoder is fine-tuned
(partially or fully) or trained from scratch than frozen encoders + linear heads do?

Shared part of ft_rev.py (Perch, JAX) and cnn_rev.py (CNN, torch): tables and guards, FNJV arm audio, native
5-s windows and bags, the MIL training loop, checkpoints and `load_model`, the dev_band A-dev / held-out variant
waveforms, parity checks, scoring and the read-out (U1 / dev_band formats). Settings: config_ft.yaml.

Data rules (asserted in code): FNJV training files only for training; A-dev (446) only for checkpoint selection
and read-out; the 437 held-out no-target recordings only as transplant recipients; A-rep (190)
and the AnuraSet test split are never read (their keys are taken from the label table only, to assert that no
requested key is one of them).

Checkpoint contract (for the frequency-XAI code):
    score_fn, sr = load_model(ckpt_dir)
    logits = score_fn(x)          # x: float32 [B, 160000] = native 5-s windows at sr = 32000 Hz
                                  # logits: float32 [B, 15] instance logits, species order = anura15
    bag, inst = recording_logits(score_fn, waveform_1d)   # native grid + lin pooling = the bag logit
    h = load_handle(ckpt_dir)     # dict with score_fn, sr, frontend / score_from_frontend (differentiable), meta
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import math
import os
import shutil
import signal
import sys
import threading
import time
import traceback
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
CODE_ROOT = HERE.parents[1]
for _p in (str(EXP / "native_input"), str(EXP / "dev_band"), str(EXP / "dev_used"), str(CODE_ROOT), str(HERE)):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

SR = 32000
WIN = 160000                    # native Perch input: 5 s at 32 kHz
SHORT_RULE = "tile"
CONFIG = HERE / "config_ft.yaml"
CODE_FILES = ("ft_common.py", "ft_rev.py", "cnn_rev.py", "config_ft.yaml")
STOP = {"flag": False}


class Requeue(Exception):
    """Stop signal received: exit 75 (units resume from their last epoch)."""


def _sig(signum, frame):  # noqa: ARG001
    STOP["flag"] = True


def log(msg: str) -> None:
    print(f"[{time.strftime('%F %T')}] [{os.environ.get('SLURM_JOB_ID', 'local')}] {msg}", flush=True)


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def _audit_precision() -> Dict[str, Any]:
    """Precision environment of this process for the run provenance."""
    from audit import precision as P32

    return P32.provenance()


def write_json(path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=1, default=_json_default), encoding="utf-8")
    os.replace(tmp, path)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    return str(o)


def save_npy(path, x: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name[:-4] + f".tmp{os.getpid()}.npy")
    np.save(tmp, x)
    os.replace(tmp, path)


def read_yaml(path) -> Dict[str, Any]:
    import yaml

    with open(path, "r", encoding="utf-8") as fh:
        from rev_lib import expand_cfg

        return expand_cfg(yaml.safe_load(fh))


def derive_seed(*parts) -> int:
    """Seed derived from the given parts; callers pass the config's fixed seed_base first (stable across runs, < 2**31)."""
    return int(np.random.default_rng([int(abs(zlib.crc32(str(p).encode("utf-8")))) for p in parts]).integers(2 ** 31))


def code_sha() -> Dict[str, str]:
    return {f: sha256_file(HERE / f) for f in CODE_FILES if (HERE / f).exists()}


# ==============================================================================================================
# tables and guards
# ==============================================================================================================

@dataclass
class Tables:
    train: Any                      # FNJV training files: key, label_code, audio_path
    adev: Any                       # A-dev: key, label_code, strong_events, audio_path, collection
    heldout: Any                    # held-out no-target recipients: key, audio_path, collection
    test_keys: FrozenSet[str]       # AnuraSet test split (keys only, never read)
    arep_keys: FrozenSet[str]       # A-rep (keys only, never read)

    def keys(self, role: str) -> List[str]:
        return list(getattr(self, role)["key"].astype(str))

    def path_of(self, key: str, role: str) -> str:
        guard([key], self, role)
        t = getattr(self, role)
        hit = t[t["key"].astype(str) == str(key)]
        if len(hit) != 1:
            raise KeyError(f"{role}: key {key} found {len(hit)} times")
        return str(hit["audio_path"].iloc[0])


def guard(keys: Iterable[str], T: Tables, role: str) -> None:
    """Every key whose audio is opened passes here. role: train | adev | heldout."""
    keys = set(map(str, keys))
    bad = sorted(keys & set(T.test_keys))
    if bad:
        raise RuntimeError(f"AnuraSet TEST recordings requested (forbidden): {bad[:5]}")
    bad = sorted(keys & set(T.arep_keys))
    if bad:
        raise RuntimeError(f"A-rep recordings requested (forbidden): {bad[:5]}")
    own = set(T.keys(role))
    if not keys <= own:
        raise RuntimeError(f"{role}: {len(keys - own)} keys outside the {role} table, e.g. {sorted(keys - own)[:3]}")
    others = {"train": ("adev", "heldout"), "adev": ("train", "heldout"), "heldout": ("train", "adev")}[role]
    for o in others:
        x = sorted(keys & set(T.keys(o)))
        if x:
            raise RuntimeError(f"{role} keys also in {o}: {x[:3]}")


def check_tables(T: Tables, expected: Optional[Mapping[str, int]], species: Sequence[str]) -> Dict[str, int]:
    n = {"train": len(T.train), "adev": len(T.adev), "heldout": len(T.heldout), "arep": len(T.arep_keys),
         "test": len(T.test_keys)}
    if expected:
        for k, v in expected.items():
            if n[k] != int(v):
                raise RuntimeError(f"{k}: {n[k]} recordings, expected {v}")
    for role in ("train", "adev", "heldout"):
        ks = T.keys(role)
        if len(set(ks)) != len(ks):
            raise RuntimeError(f"{role}: duplicate keys")
        guard(ks, T, role)
    if set(T.arep_keys) & set(T.test_keys):
        raise RuntimeError("A-rep overlaps the test split")
    bad = set(T.train["label_code"].astype(str)) - set(species)
    if bad:
        raise RuntimeError(f"FNJV labels outside the species set: {sorted(bad)}")
    return n


def load_tables_full(ctx) -> Tables:
    """FNJV train + A-dev (devu_work.load_tables), A-rep keys only, held-out recipients (confirm run)."""
    import pandas as pd

    import devu_work as work

    train, adev, test_keys = work.load_tables(ctx.paths, ctx.sset, check_audio=True)
    from rev_lib import heldout_guard_keys

    arep_keys = heldout_guard_keys(test_keys)         # held-out key list of audit.splits, keys only (load_arep_table refuses test-run data)
    rec = pd.read_csv(ctx.refs["confirm"] / "recipients.csv", dtype={"key": str, "collection": str})
    root = Path(ctx.paths[ctx.sset.eval_audio_root_key])
    rec = pd.DataFrame({"key": rec["key"].astype(str), "collection": rec["collection"].astype(str),
                        "audio_path": [str(root / c / f"{k}.wav") for k, c in zip(rec["key"], rec["collection"])]})
    miss = [p for p in rec["audio_path"] if not Path(p).exists()]
    if miss:
        raise RuntimeError(f"{len(miss)} held-out wav files missing, e.g. {miss[:2]}")
    return Tables(train=train.reset_index(drop=True), adev=adev.reset_index(drop=True), heldout=rec,
                  test_keys=frozenset(test_keys), arep_keys=arep_keys)


def smoke_tables(T: Tables, sm: Mapping[str, Any]) -> Tables:
    import pandas as pd

    parts = [g.head(int(sm["fnjv_per_species"])) for _, g in T.train.groupby("label_code", sort=False)]
    train = pd.concat(parts).sort_index().reset_index(drop=True)
    return Tables(train=train, adev=T.adev.head(int(sm["n_adev"])).reset_index(drop=True),
                  heldout=T.heldout.head(int(sm["n_heldout"])).reset_index(drop=True), test_keys=T.test_keys,
                  arep_keys=T.arep_keys)


class FTContext:
    def __init__(self, cfg: Dict[str, Any], smoke: bool = False, profile: Optional[str] = None,
                 runs_root: Optional[str] = None, refs: Optional[Mapping[str, Any]] = None,
                 tables: Optional[Tables] = None) -> None:
        from pamwsl.paths import load_paths
        from pamwsl.species import get_species_set

        self.cfg, self.smoke = cfg, bool(smoke)
        self.paths = load_paths(profile)
        self.profile = self.paths.profile
        rr = Path(runs_root) if runs_root else Path(str(self.paths["runs_root"]))
        self.root = rr / (cfg["experiment"] + ("_smoke" if smoke else ""))
        self.cache = self.root / "cache"
        r = refs if refs is not None else cfg["refs"].get(self.profile, {})
        self.refs = {k: Path(v) for k, v in r.items()}
        self.sset = get_species_set(cfg["species_set"])
        self.species = list(self.sset.species)
        self.C = len(self.species)
        self.ucfg = read_yaml(CODE_ROOT / cfg["devu_config"])
        self.bcfg = read_yaml(CODE_ROOT / cfg["band_config"])
        self.ccfg = read_yaml(CODE_ROOT / cfg["confirm_config"])
        # dev_band / dev_band_confirm hold 8 FNJV donor rounds; the FT/CNN read-out uses the first
        # `fnjv_rounds` of them (config_ft.yaml: 8 = all rounds). The stored plans keep their
        # own round count.
        self.band_rounds = {"adev": int(self.bcfg["fnjv_rounds"]), "heldout": int(self.ccfg["fnjv_rounds"])}
        if cfg.get("fnjv_rounds") is not None:
            r = int(cfg["fnjv_rounds"])
            if r > min(self.band_rounds.values()):
                raise SystemExit(f"fnjv_rounds {r} > the dev_band rounds {self.band_rounds}")
            self.bcfg = dict(self.bcfg, fnjv_rounds=r)
            self.ccfg = dict(self.ccfg, fnjv_rounds=r)
        self.planted = list(self.ucfg["plant"]["planted_species"])
        self.out_sfx = ""                    # --out-tag: SCORE / ANALYZE write <which>_<tag>, report_<tag>, eval_<tag>
        self.sets = ("adev", "heldout")      # --sets adev: VARIANTS / SCORE / ANALYZE on A-dev only (no held-out)
        self._tables = tables
        self._full_tables: Optional[Tables] = None

    def tables(self) -> Tables:
        if self._tables is None:
            T = load_tables_full(self)
            check_tables(T, self.cfg.get("expected_counts"), self.species)
            self._full_tables = T
            if self.smoke:
                T = smoke_tables(T, self.cfg["smoke"])
            self._tables = T
        return self._tables

    def donor_tables(self) -> Tables:
        """Tables for donor path lookup: the full (checked) tables, also in smoke mode (donors of the smoke
        recipients are usually outside the smoke subset); every lookup still passes `guard`."""
        T = self.tables()
        return self._full_tables if self._full_tables is not None else T

    def family_cfg(self, family: str) -> Dict[str, Any]:
        if family not in self.cfg["families"]:
            raise SystemExit(f"unknown family {family}; config has {sorted(self.cfg['families'])}")
        f = dict(self.cfg["families"][family])
        f["recipe"] = dict(self.cfg["recipe"][f["engine"]])
        f["seeds"] = list(self.cfg["smoke"]["seeds"]) if self.smoke else [int(s) for s in f["seeds"]]
        if self.smoke:
            f["recipe"]["max_epochs_run"] = int(self.cfg["smoke"]["max_epochs"])
            if f["recipe"].get("snapshot_every"):
                f["recipe"]["snapshot_every"] = 1          # smoke: snapshot every epoch (exercises the code path)
        return f

    def units(self, family: str) -> List[Dict[str, Any]]:
        f = self.family_cfg(family)
        return [{"family": family, "arm": a, "loss": self.cfg["loss"], "seed": int(s),
                 "label": f"{a}__{self.cfg['loss']}__s{int(s)}"} for a in self.cfg["arms"] for s in f["seeds"]]

    def unit_dir(self, family: str, label: str) -> Path:
        return self.root / family / "models" / label

    def truth_Y(self) -> np.ndarray:
        """A-dev bag truth from the table (pamwsl eval_target = U1's rule), table order."""
        from pamwsl.bags import eval_target

        idx = {s: i for i, s in enumerate(self.species)}
        T = self.tables()
        return np.stack([eval_target(r.label_code, r.strong_events, idx, len(idx)).numpy() > 0
                         for r in T.adev.itertuples()])


# ==============================================================================================================
# FNJV arm audio (dev_used chains) and the A-dev clean audio
# ==============================================================================================================

def plant_spec(ucfg: Mapping[str, Any], level_db: float) -> Dict[str, Any]:
    p = ucfg["plant"]
    return {"band_hz": list(p["band_hz"]), "ref_band_hz": list(p["ref_band_hz"]), "order": int(p["order"]),
            "seed": int(p["seed"]), "level_db": float(level_db)}


def arm_audio_spec(ucfg: Mapping[str, Any], planted: Sequence[str], arm: str, label_code: str
                   ) -> Tuple[Dict[str, Any], str]:
    """(devu_audio arm spec, cache name) of one FNJV file in one training arm (= dev_used run.py audio_spec).
    plant arm: planted-species files get bm10 + cue, the others the bm10 audio (U1 rule)."""
    bm10 = {"kind": "filt", "via_sr": int(ucfg["arms"]["bm10"]["via_sr"])}
    if arm == "full":
        return {"kind": "direct"}, "full"
    if arm == "bm10":
        return bm10, "bm10"
    a = ucfg["arms"][arm]
    if a["kind"] != "plant" or a["base"] != "bm10":
        raise ValueError(f"arm {arm} not supported")
    if str(label_code) in set(planted):
        return {"kind": "plant", "base": bm10, "plant": plant_spec(ucfg, float(a["level_db"]))}, arm
    return bm10, "bm10"


def fnjv_wave_path(ctx: FTContext, arm: str, key: str, label_code: str) -> Path:
    _, name = arm_audio_spec(ctx.ucfg, ctx.planted, arm, label_code)
    return ctx.cache / "fnjv" / name / f"{key}.npy"


def prep_task(task: Dict[str, Any]) -> Dict[str, Any]:
    """Worker: one recording through one devu_audio arm at 32 kHz -> float32 .npy (no level change)."""
    from devu_audio import arm_audio

    out = Path(task["out"])
    if out.exists():
        try:
            n = int(np.load(out, mmap_mode="r").shape[0])
            return {"key": task["key"], "status": "exists", "n": n}
        except Exception:
            out.unlink()
    t0 = time.perf_counter()
    mono, _ = arm_audio(Path(task["audio_path"]), task["key"], SR, task["spec"])
    x = mono.reshape(-1).numpy().astype(np.float32)
    if not np.isfinite(x).all() or x.size == 0:
        raise ValueError(f"{task['key']}: bad waveform")
    save_npy(out, x)
    return {"key": task["key"], "status": "written", "n": int(x.size), "seconds": time.perf_counter() - t0}


def prep_tasks(ctx: FTContext) -> List[Dict[str, Any]]:
    T = ctx.tables()
    guard(T.keys("train"), T, "train")
    guard(T.keys("adev"), T, "adev")
    tasks, seen = [], set()
    for arm in ctx.cfg["arms"]:
        for r in T.train.itertuples():
            spec, name = arm_audio_spec(ctx.ucfg, ctx.planted, arm, r.label_code)
            out = ctx.cache / "fnjv" / name / f"{r.key}.npy"
            if str(out) in seen:
                continue
            seen.add(str(out))
            tasks.append({"key": str(r.key), "audio_path": str(r.audio_path), "spec": spec, "out": str(out)})
    for r in T.adev.itertuples():
        tasks.append({"key": str(r.key), "audio_path": str(r.audio_path), "spec": {"kind": "direct"},
                      "out": str(ctx.cache / "adev" / "clean" / f"{r.key}.npy")})
    return tasks


# ==============================================================================================================
# native windows, bags, evaluation sets
# ==============================================================================================================

def window_starts(n: int) -> Optional[List[int]]:
    """Start samples of the native 5-s windows of a 32 kHz recording of n samples (= native_perch_batch);
    None = shorter than 5 s (one tiled row, rule 'tile')."""
    from pamwsl.perch import native_grid

    grid = native_grid(int(n), SR)
    if not grid:
        return None
    out = []
    for s, _e in grid:
        i = int(round(s * SR))
        if i + WIN > n:
            if i + WIN - n <= 2:
                i = n - WIN
            else:
                raise ValueError(f"window at {s} s does not fit {n} samples")
        out.append(i)
    return out


def cut_window(x: np.ndarray, starts: Optional[List[int]], j: int) -> np.ndarray:
    if starts is None:
        xx = np.asarray(x, np.float32)
        return np.tile(xx, -(-WIN // xx.size))[:WIN]
    s = starts[j]
    return np.asarray(x[s:s + WIN], np.float32)


def recording_windows(x: np.ndarray) -> np.ndarray:
    """[W, 160000] native windows of a whole recording (pamwsl.perch.native_perch_batch, rule 'tile')."""
    from pamwsl.perch import native_perch_batch

    return native_perch_batch(np.asarray(x, np.float32).reshape(-1), SR, short_rule=SHORT_RULE)[0]


class BagSet:
    """FNJV training bags (one recording each) with per-epoch window sampling.

    Epoch order and window draws depend only on (seed_base, seed, epoch, key): the three arms of one seed see the
    same bag order and (where the window counts agree) the same windows. A batch = `bags_per_batch` bags x
    `windows_per_bag` slots; bags with fewer windows use all of them, empty slots are masked (copies of a real
    window, never zeros, excluded from pooling and loss)."""

    def __init__(self, keys: Sequence[str], Y: np.ndarray, paths: Sequence[Path], bags_per_batch: int,
                 windows_per_bag: int, seed_base: int, seed: int) -> None:
        self.keys = [str(k) for k in keys]
        self.Y = np.asarray(Y, np.float32)
        self.paths = [Path(p) for p in paths]
        self.B, self.M = int(bags_per_batch), int(windows_per_bag)
        self.seed_base, self.seed = int(seed_base), int(seed)
        self.n_samples = [int(np.load(p, mmap_mode="r").shape[0]) for p in self.paths]
        self.starts = [window_starts(n) for n in self.n_samples]
        self.n_win = [1 if s is None else len(s) for s in self.starts]
        if len(self.keys) != len(self.paths) or len(self.keys) != len(self.Y):
            raise ValueError("BagSet: keys / labels / paths differ in length")

    def __len__(self) -> int:
        return len(self.keys)

    def order(self, epoch: int) -> np.ndarray:
        return np.random.default_rng([self.seed_base, 101, self.seed, int(epoch)]).permutation(len(self.keys))

    def picks(self, i: int, epoch: int) -> np.ndarray:
        n = self.n_win[i]
        rng = np.random.default_rng([self.seed_base, 102, self.seed, int(epoch), zlib.crc32(self.keys[i].encode())])
        return np.sort(rng.choice(n, size=min(self.M, n), replace=False))

    def batch(self, ids: Sequence[int], epoch: int):
        B, M = self.B, self.M
        if not 0 < len(ids) <= B:
            raise ValueError("batch size")
        x = np.empty((B * M, WIN), np.float32)
        mask = np.zeros((B, M), bool)
        y = np.zeros((B, self.Y.shape[1]), np.float32)
        w = np.zeros(B, np.float32)
        for b, i in enumerate(ids):
            arr = np.load(self.paths[i], mmap_mode="r")
            for m, j in enumerate(self.picks(int(i), epoch)):
                x[b * M + m] = cut_window(arr, self.starts[i], int(j))
                mask[b, m] = True
            y[b], w[b] = self.Y[i], 1.0
        flat = mask.reshape(-1)
        x[~flat] = x[int(np.flatnonzero(flat)[0])]
        return x, mask, y, w

    def batches(self, epoch: int):
        o = self.order(epoch)
        for s in range(0, len(o), self.B):
            yield self.batch(o[s:s + self.B], epoch)


def prefetch(it, n: int = 2):
    """Background thread for the next batches (numpy slicing / file reads overlap the GPU step)."""
    import queue

    q: "queue.Queue" = queue.Queue(maxsize=n)
    END = object()
    err: List[BaseException] = []

    def run():
        try:
            for v in it:
                q.put(v)
        except BaseException as e:  # noqa: BLE001
            err.append(e)
        finally:
            q.put(END)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    while True:
        v = q.get()
        if v is END:
            break
        yield v
    if err:
        raise err[0]


class EvalSet:
    """Recordings (float32 .npy at 32 kHz) scored on the native grid."""

    def __init__(self, keys: Sequence[str], paths: Sequence[Path]) -> None:
        self.keys = [str(k) for k in keys]
        self.paths = [Path(p) for p in paths]

    def windows(self, i: int) -> np.ndarray:
        return recording_windows(np.load(self.paths[i]))


def bag_logit_np(inst: np.ndarray) -> np.ndarray:
    """lin pooling bag logit of one bag [W, C] (float64; = dev_band run_band.bag_logits / pamwsl LinearMIL)."""
    L = np.asarray(inst, np.float64)
    with np.errstate(over="ignore"):
        p = 1.0 / (1.0 + np.exp(-L))
    bp = (p * p).sum(0) / (p.sum(0) + 1e-8)
    bp = np.clip(bp, 1e-6, 1 - 1e-6)
    return np.log(bp / (1 - bp))


def masked_lin_pool_logit(xp, sigmoid, z, mask):
    """z [B, M, C] instance logits, mask [B, M] (float) -> bag logits [B, C]; works for numpy, torch and jax.numpy."""
    p = sigmoid(z) * mask[..., None]
    bp = (p * p).sum(1) / (p.sum(1) + 1e-8)
    bp = xp.clip(bp, 1e-6, 1 - 1e-6)
    return xp.log(bp / (1 - bp))


def score_recordings(score_fns: Sequence[Callable], es: EvalSet, bs: int):
    """Every fn on every native window of every recording. Returns (bag [F, n, C] float64,
    inst list of [W_total, C] float32 per fn, n_inst [n])."""
    F = len(score_fns)
    inst: List[List[np.ndarray]] = [[] for _ in range(F)]
    n_inst: List[int] = []
    buf: List[np.ndarray] = []
    nbuf = 0

    def flush():
        nonlocal buf, nbuf
        if not buf:
            return
        x = np.concatenate(buf)
        for f, fn in enumerate(score_fns):
            inst[f].append(np.asarray(fn(x), np.float32))
        buf, nbuf = [], 0

    for i in range(len(es.keys)):
        w = es.windows(i)
        n_inst.append(len(w))
        for s in range(0, len(w), bs):
            part = w[s:s + bs]
            if nbuf + len(part) > bs:
                flush()
            buf.append(part)
            nbuf += len(part)
    flush()
    off = np.concatenate([[0], np.cumsum(n_inst)])
    inst_cat = [np.concatenate(v) for v in inst]
    bag = np.stack([np.stack([bag_logit_np(ic[off[k]:off[k + 1]]) for k in range(len(n_inst))]) for ic in inst_cat])
    return bag, inst_cat, np.asarray(n_inst, np.int64)


def f1_micro_macro(Y: np.ndarray, bag_logits: np.ndarray, species: Sequence[str]) -> Tuple[float, float]:
    """pamwsl.metrics.multilabel_scores at threshold 0.5 on sigmoid(bag logit) (= pamwsl.metrics.bag_level)."""
    from pamwsl.metrics import multilabel_scores

    p = 1.0 / (1.0 + np.exp(-np.asarray(bag_logits, np.float64)))
    m = multilabel_scores(np.asarray(Y, np.int32), (p >= 0.5).astype(np.int32), species)
    return float(m["micro_f1"]), float(m["macro_f1"])


# ==============================================================================================================
# training loop (framework agnostic; engines in ft_rev.py / cnn_rev.py / TorchMILEngine below)
# ==============================================================================================================

def cosine_factor(epoch: int, max_epochs: int) -> float:
    return 0.5 * (1 + math.cos(math.pi * epoch / max_epochs))      # native_input: per epoch, over max_epochs


def train_unit(engine, bags: BagSet, adev: EvalSet, Y_adev: np.ndarray, species: Sequence[str],
               recipe: Mapping[str, Any], out: Path, meta: Dict[str, Any]) -> Dict[str, Any]:
    """Train one model; best_micro (strict > on A-dev bag micro-F1, earliest epoch) and last are written as
    checkpoint directories; every epoch writes state.pkl (resume)."""
    out.mkdir(parents=True, exist_ok=True)
    state = out / "state.pkl"
    max_epochs = int(recipe["max_epochs"])
    run_epochs = int(recipe.get("max_epochs_run", max_epochs))
    st = dict(epoch=0, best_micro=-1.0, best_macro=-1.0, best_micro_epoch=None, bad=0, history=[], steps=0,
              train_seconds=0.0, early_stopped=False)
    if state.exists():
        st = engine.load_state(state)
        log(f"{meta['label']}: resumed after epoch {st['epoch']}")
    while st["epoch"] < run_epochs:
        e = st["epoch"]
        t0 = time.time()
        engine.set_factor(cosine_factor(e, max_epochs))
        losses = []
        for x, mask, y, w in prefetch(bags.batches(e)):
            losses.append(engine.train_step(x, mask, y, w, st["steps"]))
            st["steps"] += 1
            if STOP["flag"]:
                raise Requeue()
        t_train = time.time() - t0
        bag, _, _ = score_recordings([engine.score], adev, int(recipe["score_batch"]))
        mi, ma = f1_micro_macro(Y_adev, bag[0], species)
        improved = False
        if mi > st["best_micro"]:
            st["best_micro"], st["best_micro_epoch"] = mi, e + 1
            engine.write_weights(out / "best_micro", dict(meta, ck="best_micro", epoch=e + 1, val_micro_f1=mi))
            improved = True
        if ma > st["best_macro"]:
            st["best_macro"] = ma
            improved = True
        st["bad"] = 0 if improved else st["bad"] + 1
        st["epoch"] = e + 1
        st["train_seconds"] += time.time() - t0
        st["history"].append(dict(epoch=e + 1, train_loss_mean=float(np.mean(losses)), val_micro_f1=mi,
                                  val_macro_f1=ma, improved=improved, seconds_train=round(t_train, 1),
                                  seconds=round(time.time() - t0, 1)))
        engine.save_state(state, st)
        K_snap = int(recipe.get("snapshot_every", 0) or 0)
        if K_snap > 0 and (e + 1) % K_snap == 0:
            # Weight snapshots every K epochs (epoch curves). write_weights only copies the
            # current weights to disk (no RNG draw, no state change), so training and selection are unchanged.
            engine.write_weights(out / "snapshots" / f"e{e + 1:03d}",
                                 dict(meta, ck=f"e{e + 1:03d}", epoch=e + 1, val_micro_f1=mi, val_macro_f1=ma))
        log(f"{meta['label']} epoch {e + 1}: loss {np.mean(losses):.4f} A-dev micro {mi:.4f} macro {ma:.4f}"
            f"{' *' if improved else ''} ({time.time() - t0:.0f}s)")
        if st["epoch"] >= int(recipe["min_epochs"]) and st["bad"] >= int(recipe["patience"]):
            st["early_stopped"] = True
            engine.save_state(state, st)
            break
    engine.write_weights(out / "last", dict(meta, ck="last", epoch=st["epoch"]))
    return st


def finish_unit(engine_loader: Callable[[Path], Callable], adev: EvalSet, truth_keys: Sequence[str],
                truth_n_inst: Optional[np.ndarray], checkpoints: Sequence[str], out: Path, bs: int) -> None:
    """Clean A-dev outputs of best_micro and last in U1 format (val_outputs.npz, truth key order)."""
    pos = {k: i for i, k in enumerate(adev.keys)}
    order = [pos[k] for k in truth_keys]
    res: Dict[str, np.ndarray] = {}
    for ck in checkpoints:
        bag, inst, n_inst = score_recordings([engine_loader(out / ck)], adev, bs)
        off = np.concatenate([[0], np.cumsum(n_inst)])
        res[f"{ck}__clean__bag"] = bag[0][order].astype(np.float32)
        res[f"{ck}__clean__inst"] = np.concatenate([inst[0][off[i]:off[i + 1]] for i in order]).astype(np.float32)
        res["n_inst"] = n_inst[order]
    res["keys"] = np.array(list(truth_keys))
    if truth_n_inst is not None and not np.array_equal(res["n_inst"], truth_n_inst):
        raise RuntimeError("A-dev window counts differ from the U1n truth file (native grid mismatch)")
    tmp = out / "val_outputs.tmp.npz"
    np.savez_compressed(tmp, **res)
    os.replace(tmp, out / "val_outputs.npz")


# ==============================================================================================================
# torch engine (CNN; the stub trunk of the self-check)
# ==============================================================================================================

class TorchMILEngine:
    """Instance model (waveform window -> C logits) + lin-pooling MIL, AdamW, global clip, epoch factor."""

    framework = "torch"

    def __init__(self, model, encoder_params, head_params, recipe: Mapping[str, Any], family: str,
                 device: Optional[str] = None) -> None:
        import torch

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.family = family
        self.recipe = dict(recipe)
        self.base_lrs = [float(recipe["encoder_lr"]), float(recipe["head_lr"])]
        self.opt = torch.optim.AdamW([{"params": list(encoder_params), "lr": self.base_lrs[0]},
                                      {"params": list(head_params), "lr": self.base_lrs[1]}],
                                     eps=float(recipe["adam_eps"]), weight_decay=float(recipe["weight_decay"]))
        self.B, self.M = int(recipe["bags_per_batch"]), int(recipe["windows_per_bag"])
        torch.backends.cudnn.benchmark = False

    def set_factor(self, f: float) -> None:
        for g, base in zip(self.opt.param_groups, self.base_lrs):
            g["lr"] = base * float(f)

    def train_step(self, x, mask, y, w, step) -> float:  # noqa: ARG002
        torch = self.torch
        self.model.train()
        valid = np.flatnonzero(mask.reshape(-1))
        zv = self.model(torch.from_numpy(x[valid]).to(self.device))
        z = torch.zeros((x.shape[0], zv.shape[1]), dtype=zv.dtype, device=self.device)
        z = z.index_copy(0, torch.as_tensor(valid, device=self.device), zv).view(mask.shape[0], mask.shape[1], -1)
        mt = torch.as_tensor(mask, dtype=zv.dtype, device=self.device)
        bag = masked_lin_pool_logit(torch, torch.sigmoid, z, mt)
        yt = torch.as_tensor(y, device=self.device)
        wt = torch.as_tensor(w, device=self.device)
        lb = torch.nn.functional.binary_cross_entropy_with_logits(bag, yt, reduction="none").mean(1)
        loss = (lb * wt).sum() / wt.sum()
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(self.recipe["grad_clip"]))
        self.opt.step()
        v = float(loss.detach().cpu())
        if not math.isfinite(v):
            raise FloatingPointError("non-finite training loss")
        return v

    def score(self, x: np.ndarray) -> np.ndarray:
        torch = self.torch
        self.model.eval()
        with torch.no_grad():
            return self.model(torch.from_numpy(np.ascontiguousarray(x, np.float32)).to(self.device)).float().cpu().numpy()

    def write_weights(self, d: Path, meta: Dict[str, Any]) -> None:
        d = Path(d)
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / f"weights.pt.tmp{os.getpid()}"
        self.torch.save({k: v.detach().cpu() for k, v in self.model.state_dict().items()}, tmp)
        os.replace(tmp, d / "weights.pt")
        write_json(d / "model.json", dict(meta, weights="weights.pt", weights_sha256=sha256_file(d / "weights.pt"),
                                          framework="torch", sr=SR, window_samples=WIN))

    def save_state(self, path: Path, st: Dict[str, Any]) -> None:
        tmp = Path(str(path) + f".tmp{os.getpid()}")
        obj = {"model": self.model.state_dict(), "opt": self.opt.state_dict(), "st": st,
               "rng": self.torch.get_rng_state()}
        if self.torch.cuda.is_available():
            obj["cuda_rng"] = self.torch.cuda.get_rng_state_all()
        self.torch.save(obj, tmp)
        os.replace(tmp, path)

    def load_state(self, path: Path) -> Dict[str, Any]:
        obj = self.torch.load(path, map_location=self.device, weights_only=False)      # our own file
        self.model.load_state_dict(obj["model"])
        self.opt.load_state_dict(obj["opt"])
        # map_location moves every tensor to the device, the RNG state too: set_rng_state needs a CPU ByteTensor
        self.torch.set_rng_state(obj["rng"].cpu())
        if "cuda_rng" in obj and self.torch.cuda.is_available():
            self.torch.cuda.set_rng_state_all([t.cpu() for t in obj["cuda_rng"]])
        return obj["st"]


def build_stub_model(n_classes: int):
    """Tiny waveform model for the self-check (stands in for the Perch trunk): strided conv -> |.| -> mean -> linear."""
    from torch import nn

    class Stub(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv1d(1, 8, kernel_size=400, stride=400)
            self.head = nn.Linear(8, n_classes)

        def forward(self, x):
            h = self.conv(x[:, None, :]).abs().mean(-1)
            return self.head(h)

    return Stub()


def make_stub_engine(recipe: Mapping[str, Any], seed: int, n_classes: int, seed_base: int):
    import torch

    torch.manual_seed(derive_seed(seed_base, "stub", seed))
    m = build_stub_model(n_classes)
    return TorchMILEngine(m, m.conv.parameters(), m.head.parameters(), recipe, "stub", device="cpu")


# ==============================================================================================================
# checkpoints: load_model / load_handle (the XAI contract)
# ==============================================================================================================

def read_meta(ckpt) -> Dict[str, Any]:
    d = Path(ckpt)
    meta = json.loads((d / "model.json").read_text(encoding="utf-8"))
    w = d / meta["weights"]
    if sha256_file(w) != meta["weights_sha256"]:
        raise ValueError(f"{w}: sha256 differs from model.json")
    return meta


def load_handle(ckpt) -> Dict[str, Any]:
    """Load a checkpoint directory written by ft_rev.py / cnn_rev.py (or the self-check stub).

    Returns a dict:
      score_fn(x)        x float32 [B, 160000] (5-s native windows at 32 kHz) -> float32 [B, 15] instance logits
      sr                 32000;  window_samples 160000;  species (anura15 order);  meta (model.json)
      framework          'jax' (Perch) or 'torch' (CNN, stub)
      frontend(x)        waveform windows -> the model's spectrogram input (Perch: log-mel [B, 500, 128] of the
                         official SimpleMelspec; CNN: log-mel / 10 [B, 128, 501] before the 224 x 448 resize)
      score_from_frontend(S)  spectrogram -> instance logits, differentiable in the handle's framework
                         (jax: jax.grad / jax.vjp work on it; torch: autograd), for spectrogram-space IG,
                         gradient x input and LRP. Gradients w.r.t. the WAVEFORM through Perch's SimpleMelspec can be
                         NaN where an STFT bin is exactly 0 (dev_band/ig_flax.py note): use spectrogram space.
      module / params    the raw model objects (torch nn.Module; jax params pytrees)
    """
    meta = read_meta(ckpt)
    fam = meta["engine"]
    if fam == "perch":
        import ft_rev

        return ft_rev.perch_handle(Path(ckpt), meta)
    if fam == "cnn":
        import cnn_rev

        return cnn_rev.cnn_handle(Path(ckpt), meta)
    if fam == "stub":
        import torch

        m = build_stub_model(int(meta["n_classes"]))
        m.load_state_dict(torch.load(Path(ckpt) / meta["weights"], map_location="cpu", weights_only=True))
        m.eval()

        def score_fn(x):
            with torch.no_grad():
                return m(torch.from_numpy(np.ascontiguousarray(x, np.float32))).numpy()
        return {"score_fn": score_fn, "sr": SR, "window_samples": WIN, "species": meta.get("species"), "meta": meta,
                "framework": "torch", "module": m, "frontend": None, "score_from_frontend": None}
    raise ValueError(f"unknown engine {fam}")


def load_model(ckpt) -> Tuple[Callable[[np.ndarray], np.ndarray], int]:
    """(score_fn, sr): score_fn(float32 [B, 160000] windows at sr=32000) -> float32 [B, 15] instance logits."""
    h = load_handle(ckpt)
    return h["score_fn"], int(h["sr"])


def recording_logits(score_fn: Callable, waveform: np.ndarray, bs: int = 64) -> Tuple[np.ndarray, np.ndarray]:
    """(bag logit [15], instance logits [W, 15]) of a whole recording at 32 kHz: native grid + lin pooling."""
    w = recording_windows(waveform)
    inst = np.concatenate([np.asarray(score_fn(w[i:i + bs]), np.float32) for i in range(0, len(w), bs)])
    return bag_logit_np(inst), inst


# ==============================================================================================================
# dev_band variants (A-dev, held-out) rebuilt with run_band.build_signals from the stored plan / donors
# ==============================================================================================================

def band_source(ctx: FTContext, which: str):
    """(reference root, band config, variant-list function) of the frozen study for 'adev' or 'heldout'."""
    import confirm_transplant as CT
    import run_band as R

    if which == "adev":
        return ctx.refs["band"], ctx.bcfg, R.variants
    if which == "heldout":
        return ctx.refs["confirm"], ctx.ccfg, CT.variants
    raise ValueError(which)


def cap_donor_rounds(don, R_: int):
    """donors.csv rows of the FNJV donor rounds 0..R_-1 (field donors unchanged)."""
    keep = (don["src"].astype(str) != "fnjv") | (don["round"].astype(int) < int(R_))
    return don[keep].reset_index(drop=True)


def load_band_plan(ctx: FTContext, which: str):
    """Stored plan.json / donors.csv of the frozen study, checked against the code's variant list and our tables."""
    import pandas as pd

    root, cfg, vfun = band_source(ctx, which)
    plan = json.loads((root / "plan.json").read_text(encoding="utf-8"))
    don = pd.read_csv(root / "donors.csv", keep_default_na=False)
    # the stored plan may hold more FNJV donor rounds than the read-out uses (dev_band: 8, config_ft: `fnjv_rounds`)
    stored_r = len({int(v["round"]) for v in plan["variants"] if v.get("donor") == "fnjv"})
    if plan["variants"] != vfun(dict(cfg, fnjv_rounds=stored_r)) or stored_r < int(cfg["fnjv_rounds"]):
        raise RuntimeError(f"{which}: stored plan variants differ from the code's variant list")
    R_ = int(cfg["fnjv_rounds"])
    if R_ < stored_r:                    # keep FNJV donor rounds 0..R_-1 only (variants and donors)
        plan = dict(plan, variants=[v for v in plan["variants"]
                                    if v.get("donor") not in ("fnjv", "fnjvplant") or int(v["round"]) < R_])
        don = cap_donor_rounds(don, R_)
        if plan["variants"] != vfun(cfg):
            raise RuntimeError(f"{which}: round-capped plan variants differ from the code's variant list")
    if int(plan["sr"]) != SR or plan.get("encoder") != "perch2n":
        raise RuntimeError(f"{which}: plan is not the 32 kHz perch2n plan ({plan.get('sr')}, {plan.get('encoder')})")
    T = ctx.tables()
    role = "adev" if which == "adev" else "heldout"
    keys = [k for k in plan["keys"] if k in set(T.keys(role))]
    if not ctx.smoke and keys != list(plan["keys"]):
        raise RuntimeError(f"{which}: plan keys are not all in the {role} table")
    if not ctx.smoke and set(keys) != set(T.keys(role)):
        raise RuntimeError(f"{which}: plan keys differ from the {role} table")
    guard(keys, T, role)
    plan = dict(plan, keys=keys)
    don = don[don["key"].astype(str).isin(set(keys))].reset_index(drop=True)
    return plan, don, cfg


def variant_names(ctx: FTContext, which: str, plan: Mapping[str, Any]) -> List[str]:
    allv = [v["name"] for v in plan["variants"]]
    want = ctx.cfg["adev_variants"] if which == "adev" else ctx.cfg["heldout_variants"]
    if want == "all":
        return allv
    miss = [v for v in want if v not in allv]
    if miss:
        raise RuntimeError(f"{which}: variants {miss} not in the plan")
    # the read-out uses every FNJV donor round 0..fnjv_rounds-1, so every transplant of those rounds must be
    # scored (else ANALYZE would stop later on a missing score file)
    R_ = int((ctx.bcfg if which == "adev" else ctx.ccfg)["fnjv_rounds"])
    need = [f"clean_{op}_{src}_r{r}" for src in ("fnjv", "fnjvplant") for r in range(R_) for op in ("tp", "tp_pr")]
    lack = [v for v in need if v not in want]
    if lack:
        raise RuntimeError(f"{which}: config variant list lacks the transplants of rounds < {R_}: {lack[:4]}")
    return list(want)


def _nfc(s: str) -> str:
    import unicodedata

    return unicodedata.normalize("NFC", str(s))


def remap_donor(T: Tables, rec: Mapping[str, Any]) -> Dict[str, Any]:
    """The donor path of this machine (stored donors.csv paths are Slurm-cluster paths): by donor key in our tables."""
    rec = dict(rec)
    role = "train" if rec["src"] == "fnjv" else "adev"
    new = T.path_of(str(rec["donor_key"]), role)
    if _nfc(Path(new).name) != _nfc(Path(str(rec["donor_path"]).replace("\\", "/")).name):
        raise RuntimeError(f"donor {rec['donor_key']}: file name differs ({new} vs {rec['donor_path']})")
    rec["donor_path"] = new
    return rec


def variant_task(ctx: FTContext, which: str, key: str, todo: Sequence[str], plan, don, cfg) -> Dict[str, Any]:
    """The task dict of dev_band run_band.stage_emb for one recipient (paths remapped to this machine)."""
    T = ctx.tables()
    role = "adev" if which == "adev" else "heldout"
    pspec = plant_spec(ctx.ucfg, float(cfg["pc_level_db"]))
    return {"key": key, "audio_path": T.path_of(key, role), "sr": SR, "cfg": cfg, "variants": plan["variants"],
            "todo": list(todo), "plant": pspec, "plant_donor": pspec,
            "bm10": {"kind": "filt", "via_sr": int(ctx.ucfg["arms"]["bm10"]["via_sr"])}, "planted": ctx.planted,
            "donors": [remap_donor(ctx.donor_tables(), r) for r in don[don["key"].astype(str) == key].to_dict("records")],
            "out_root": str(ctx.cache / f"{which}_var")}


def variant_worker(task: Dict[str, Any]) -> Dict[str, Any]:
    """Worker: run_band.build_signals (unchanged) for one recipient; one float32 .npy per variant."""
    import run_band as R

    t0 = time.perf_counter()
    n = 0
    for name, y in R.build_signals(task):
        save_npy(Path(task["out_root"]) / name / f"{task['key']}.npy", np.asarray(y, np.float32))
        n += 1
    return {"key": task["key"], "n": n, "seconds": time.perf_counter() - t0}


# ==============================================================================================================
# parity
# ==============================================================================================================

def embedding_parity(pairs: Sequence[Mapping[str, Any]], embed_fn: Callable[[np.ndarray], np.ndarray],
                     rule: str, thresholds: Mapping[str, float]) -> Dict[str, Any]:
    """pairs: {'part', 'name', 'key', 'wave' (.npy at 32 kHz), 'ref' (stored npz: emb, starts, ends)}.
    The native grid of our waveform must equal the stored one exactly; embeddings of our waveform (embed_fn) are
    compared with the stored ones by cosine. rule 'flax': median cosine > flax_cos_median_min; 'savedmodel' /
    'exact': min cosine > savedmodel_cos_min_min."""
    import pamwsl.birdnet as bn
    from pamwsl.perch import native_perch_batch

    rows = []
    for p in pairs:
        x = np.load(p["wave"])
        batch, s, e, _ = native_perch_batch(x, SR, short_rule=SHORT_RULE)
        E0, s0, e0 = bn.load_npz(Path(p["ref"]))
        grid = bool(len(s) == len(s0) and np.allclose(s, s0, atol=1e-4) and np.allclose(e, e0, atol=1e-4))
        E = np.asarray(embed_fn(batch), np.float64)
        E0 = np.asarray(E0, np.float64)
        if E.shape != E0.shape:
            rows.append(dict(part=p["part"], name=p["name"], key=p["key"], grid_equal=False, cos_min=float("nan"),
                             max_abs=float("inf"), n_rows=int(len(E))))
            continue
        cos = (E * E0).sum(1) / (np.linalg.norm(E, axis=1) * np.linalg.norm(E0, axis=1) + 1e-30)
        rows.append(dict(part=p["part"], name=p["name"], key=p["key"], grid_equal=grid, cos_min=float(cos.min()),
                         cos_median=float(np.median(cos)), max_abs=float(np.abs(E - E0).max()), n_rows=int(len(E))))
    out: Dict[str, Any] = {"rule": rule, "n_pairs": len(rows), "rows": rows, "parts": {}}
    ok_all = bool(rows)
    for part in sorted({r["part"] for r in rows}):
        rr = [r for r in rows if r["part"] == part]
        cmin = float(np.nanmin([r["cos_min"] for r in rr]))
        cmed = float(np.nanmedian([r.get("cos_median", np.nan) for r in rr]))
        grid = all(r["grid_equal"] for r in rr)
        if rule == "flax":
            ok = grid and cmed > float(thresholds["flax_cos_median_min"])
        else:
            ok = grid and cmin > float(thresholds["savedmodel_cos_min_min"])
        out["parts"][part] = dict(n=len(rr), grid_all_equal=grid, cos_min=cmin, cos_median=cmed,
                                  max_abs=float(np.nanmax([r["max_abs"] for r in rr])), passed=bool(ok))
        ok_all = ok_all and ok
    out["passed"] = bool(ok_all)
    return out


def parity_pairs(ctx: FTContext, parts: Sequence[str]) -> List[Dict[str, Any]]:
    import pamwsl.birdnet as bn

    T = ctx.tables()
    n = int(ctx.cfg["parity"]["n_keys"])
    pairs: List[Dict[str, Any]] = []
    if "fnjv" in parts:
        for arm in ctx.cfg["arms"]:
            rows = T.train[T.train["label_code"].isin(ctx.planted)] if arm.startswith("plant") else T.train
            for r in rows.head(n).itertuples():
                _, name = arm_audio_spec(ctx.ucfg, ctx.planted, arm, r.label_code)
                pairs.append(dict(part="fnjv", name=name, key=str(r.key), wave=ctx.cache / "fnjv" / name / f"{r.key}.npy",
                                  ref=ctx.refs["u_cache"] / name / bn.npz_name(str(r.key))))
    if "adev_clean" in parts:
        for k in T.keys("adev")[:n]:
            pairs.append(dict(part="adev_clean", name="clean", key=k, wave=ctx.cache / "adev" / "clean" / f"{k}.npy",
                              ref=ctx.refs["u_cache"] / "full" / bn.npz_name(k)))
    for which in ("adev", "heldout"):
        if f"{which}_var" not in parts:
            continue
        plan, _, _ = load_band_plan(ctx, which)
        root = band_source(ctx, which)[0]
        for v in variant_names(ctx, which, plan):
            for k in plan["keys"][:n]:
                pairs.append(dict(part=f"{which}_var", name=v, key=k, wave=ctx.cache / f"{which}_var" / v / f"{k}.npy",
                                  ref=root / "emb" / v / f"{k}.npz"))
    return pairs


def parity_ok(ctx: FTContext, parts: Sequence[str]) -> bool:
    for f in ctx.cache.glob("parity_*.json"):
        r = json.loads(f.read_text(encoding="utf-8"))
        if all(r.get("parts", {}).get(p, {}).get("passed") for p in parts):
            return True
    return False


# ==============================================================================================================
# stages
# ==============================================================================================================

def run_cpu_pool(fn, tasks, workers: int, what: str) -> None:
    from pamwsl.units import run_pool

    if not tasks:
        log(f"{what}: nothing to do")
        return
    t0 = time.perf_counter()
    outcomes = run_pool(fn, tasks, workers=workers, log=log)
    bad = [o for o in outcomes if not o.ok]
    for o in bad[:10]:
        log(f"{what}: task {o.index} FAILED\n{o.error}")
    log(f"{what}: {len(outcomes) - len(bad)} done, {len(bad)} failed in {time.perf_counter() - t0:.0f}s")
    if bad:
        raise RuntimeError(f"{what}: {len(bad)} tasks failed")


def stage_prep(ctx: FTContext, workers: int) -> None:
    tasks = [t for t in prep_tasks(ctx) if not Path(t["out"]).exists()]
    log(f"PREP: {len(tasks)} waveforms to write (FNJV arms {ctx.cfg['arms']} + A-dev clean)")
    run_cpu_pool(prep_task, tasks, workers, "PREP")
    write_json(ctx.cache / "prep_READY.json", {"n": len(prep_tasks(ctx)), "code_sha256": code_sha(),
                                               "written": time.strftime("%F %T")})


def stage_variants(ctx: FTContext, workers: int) -> None:
    info = {}
    for which in ctx.sets:
        plan, don, cfg = load_band_plan(ctx, which)
        names = variant_names(ctx, which, plan)
        tasks = []
        for k in plan["keys"]:
            todo = [v for v in names if not (ctx.cache / f"{which}_var" / v / f"{k}.npy").exists()]
            if todo:
                tasks.append(variant_task(ctx, which, k, todo, plan, don, cfg))
        log(f"VARIANTS {which}: {len(names)} variants x {len(plan['keys'])} recordings, {len(tasks)} with work")
        run_cpu_pool(variant_worker, tasks, workers, f"VARIANTS {which}")
        root = band_source(ctx, which)[0]
        info[which] = {"variants": names, "n_keys": len(plan["keys"]), "ref_root": str(root),
                       "plan_sha256": sha256_file(root / "plan.json"), "donors_sha256": sha256_file(root / "donors.csv")}
    write_json(ctx.cache / "variants_READY.json", dict(info, code_sha256=code_sha(), written=time.strftime("%F %T")))


def stage_parity(ctx: FTContext, embedder: str, parts: Sequence[str], embed_fn=None) -> Dict[str, Any]:
    """embedder: flax (anat_jax; Perch Flax reconstruction at the pretrained weights), savedmodel (pamwsl_gpu;
    the SavedModel of the frozen study), or a callable given by the self-check."""
    extra: Dict[str, Any] = {}
    if embed_fn is None:
        if embedder == "flax":
            import ft_rev

            embed_fn, extra = ft_rev.pretrained_embed_fn(check_against_anat=True)
        elif embedder == "savedmodel":
            from pamwsl.perch import PerchEmbedder

            e = ctx.ucfg["encoders"]["perch2n"]
            pe = PerchEmbedder(Path(str(ctx.paths[e["model_key"]])), expected_sha256=e.get("model_sha256"),
                               microbatch=int(e.get("microbatch", 2)))
            embed_fn = pe.embed_native
        else:
            raise SystemExit(f"unknown embedder {embedder}")
    rule = "flax" if embedder == "flax" else "savedmodel"
    rep = embedding_parity(parity_pairs(ctx, parts), embed_fn, rule, ctx.cfg["parity"])
    rep.update(extra, embedder=embedder, code_sha256=code_sha(), written=time.strftime("%F %T"))
    write_json(ctx.cache / f"parity_{embedder}.json", rep)
    log(f"PARITY ({embedder}): passed={rep['passed']} " + json.dumps({k: {kk: v[kk] for kk in ('cos_min', 'cos_median',
        'grid_all_equal', 'passed')} for k, v in rep["parts"].items()}))
    return rep


def training_data(ctx: FTContext, family: str, unit: Mapping[str, Any], fam: Mapping[str, Any]):
    T = ctx.tables()
    guard(T.keys("train"), T, "train")
    guard(T.keys("adev"), T, "adev")
    idx = {s: i for i, s in enumerate(ctx.species)}
    Y = np.zeros((len(T.train), ctx.C), np.float32)
    for i, c in enumerate(T.train["label_code"].astype(str)):
        Y[i, idx[c]] = 1.0                                              # FNJV: one species per file
    paths = [fnjv_wave_path(ctx, unit["arm"], k, c) for k, c in zip(T.train["key"].astype(str), T.train["label_code"])]
    r = fam["recipe"]
    bags = BagSet(T.keys("train"), Y, paths, r["bags_per_batch"], r["windows_per_bag"], int(ctx.cfg["seed_base"]),
                  int(unit["seed"]))
    adev = EvalSet(T.keys("adev"), [ctx.cache / "adev" / "clean" / f"{k}.npy" for k in T.keys("adev")])
    return bags, adev


def truth_reference(ctx: FTContext) -> Tuple[List[str], Optional[np.ndarray], np.ndarray]:
    """(truth key order, n_inst or None, Y_bag) for the U1-format outputs: U1n's val_truth.npz (full mode, checked
    against the table) or the table (smoke / self-check)."""
    T = ctx.tables()
    Y = ctx.truth_Y()
    f = ctx.refs.get("u_run", Path("/nonexistent")) / "eval" / "val_truth.npz"
    if ctx.smoke or not f.exists():
        return T.keys("adev"), None, Y
    z = np.load(f)
    keys = [str(k) for k in z["keys"]]
    if set(keys) != set(T.keys("adev")):
        raise RuntimeError("U1n truth keys differ from the A-dev table")
    pos = {k: i for i, k in enumerate(T.keys("adev"))}
    if not np.array_equal(z["Y_bag"].astype(bool), Y[[pos[k] for k in keys]]):
        raise RuntimeError("U1n truth Y_bag differs from the A-dev table")
    return keys, z["n_inst"].astype(np.int64), z["Y_bag"].astype(bool)


def stage_train(ctx: FTContext, family: str, make_engine: Callable, load_fn: Callable, only: Sequence[str],
                gate: bool = True) -> None:
    fam = ctx.family_cfg(family)
    if gate and not parity_ok(ctx, ["fnjv", "adev_clean"]):
        raise SystemExit("TRAIN refused: no passed parity file for parts fnjv + adev_clean (run PARITY)")
    if not (ctx.cache / "prep_READY.json").exists():
        raise SystemExit("TRAIN refused: PREP not finished")
    T = ctx.tables()
    Y_tab = ctx.truth_Y()
    tkeys, tn, _ = truth_reference(ctx)
    for u in ctx.units(family):
        if only and u["label"] not in only:
            continue
        out = ctx.unit_dir(family, u["label"])
        if (out / "DONE").exists():
            continue
        bags, adev = training_data(ctx, family, u, fam)
        meta = dict(u, engine=fam["engine"], mode=fam.get("mode"), species=ctx.species, n_classes=ctx.C,
                    recipe=fam["recipe"], seed_base=int(ctx.cfg["seed_base"]), code_sha256=code_sha(),
                    n_train=len(T.train), n_adev=len(T.adev), smoke=ctx.smoke)
        write_json(out / "unit.json", meta)
        eng = make_engine(ctx, family, fam, int(u["seed"]))
        log(f"TRAIN {family} {u['label']}: {len(bags)} FNJV bags, {sum(bags.n_win)} windows; A-dev {len(adev.keys)}")
        st = train_unit(eng, bags, adev, Y_tab, ctx.species, fam["recipe"], out, meta)
        write_json(out / "history.json", st["history"])
        write_json(out / "selection.json", {
            "rule": "best_micro (A-dev bag micro-F1, strict >, earliest epoch); last = final epoch; early stopping "
                    "when no micro-or-macro improvement for `patience` epochs after `min_epochs`",
            "best_micro_epoch": st["best_micro_epoch"], "best_micro_val": {"micro_f1": st["best_micro"]},
            "stop_epoch": st["epoch"], "early_stopped": st["early_stopped"], "train_seconds": st["train_seconds"],
            "steps": st["steps"]})
        finish_unit(load_fn, adev, tkeys, tn, ctx.cfg["checkpoints"], out, int(fam["recipe"]["score_batch"]))
        (out / "DONE").write_text(time.strftime("%F %T"))
        (out / "state.pkl").unlink(missing_ok=True)
        log(f"TRAIN {family} {u['label']}: done, best_micro epoch {st['best_micro_epoch']} "
            f"({st['best_micro']:.4f}), stop {st['epoch']}, {st['train_seconds'] / 3600:.2f} GPU-h")
        del eng


def heads_list(ctx: FTContext, family: str, partial_ok: bool) -> List[Dict[str, Any]]:
    units = ctx.units(family)
    done = [u for u in units if (ctx.unit_dir(family, u["label"]) / "DONE").exists()]
    if len(done) < len(units) and not partial_ok:
        raise SystemExit(f"{family}: {len(units) - len(done)} units not DONE (use --partial-ok to score the others)")
    seeds = {a: sorted(u["seed"] for u in done if u["arm"] == a) for a in ctx.cfg["arms"]}
    if len({tuple(v) for v in seeds.values()}) != 1:
        raise SystemExit(f"{family}: arms have different DONE seeds {seeds}; paired contrasts need equal seed sets")
    return [{"arm": u["arm"], "loss": u["loss"], "seed": u["seed"], "ck": ck,
             "path": str(ctx.unit_dir(family, u["label"]) / ck)} for u in done for ck in ctx.cfg["checkpoints"]]


def stage_score(ctx: FTContext, family: str, partial_ok: bool, rescore: bool, gate: bool = True) -> None:
    fam = ctx.family_cfg(family)
    if gate and not parity_ok(ctx, [f"{w}_var" for w in ctx.sets]):
        raise SystemExit("SCORE refused: no passed parity file for the variant waveforms (run PARITY)")
    heads = heads_list(ctx, family, partial_ok)
    fns = [load_model(h["path"])[0] for h in heads]
    bs = int(fam["recipe"]["score_batch"])
    for which in ctx.sets:
        plan, don, _ = load_band_plan(ctx, which)
        root = ctx.root / family / (which + ctx.out_sfx)
        sdir = root / "scores"
        hj = sdir / "heads.json"
        if hj.exists() and json.loads(hj.read_text()) != heads:
            if not rescore:
                raise SystemExit(f"{hj} lists other heads (use --rescore)")
            shutil.move(str(sdir), str(root / f"scores_old_{time.strftime('%Y%m%d%H%M%S')}"))
        sdir.mkdir(parents=True, exist_ok=True)
        write_json(root / "plan.json", plan)
        don.to_csv(root / "donors.csv", index=False)
        src = band_source(ctx, which)[0]
        if which == "heldout":
            shutil.copy2(src / "recipients.csv", root / "recipients.csv")
        write_json(hj, heads)
        for v in variant_names(ctx, which, plan):
            out = sdir / f"{v}.npy"
            if out.exists():
                continue
            t0 = time.perf_counter()
            es = EvalSet(plan["keys"], [ctx.cache / f"{which}_var" / v / f"{k}.npy" for k in plan["keys"]])
            bag, _, _ = score_recordings(fns, es, bs)
            save_npy(out, np.transpose(bag, (1, 0, 2)).astype(np.float32))            # [n, H, C]
            log(f"SCORE {family} {which} {v}: {len(plan['keys'])} recordings x {len(heads)} heads "
                f"({time.perf_counter() - t0:.0f}s)")


# ==============================================================================================================
# ANALYZE (CPU): U1 tables, dev_band tracking, ratio, cue injection, held-out read-out, paired frozen comparison
# ==============================================================================================================

class _NS:
    def __init__(self, **kw):
        self.__dict__.update(kw)

    def log(self, msg):
        log(msg)


def _band_ctx(ctx: FTContext, root: Path, u_run: Path, cfg: Mapping[str, Any], seeds: Sequence[int]):
    c = dict(cfg, losses=[ctx.cfg["loss"]], seeds=list(seeds), checkpoints=list(ctx.cfg["checkpoints"]),
             species_from=str(ctx.refs.get("band_species_from", "")))
    if ctx.smoke:
        c.update(bootstrap=int(ctx.cfg["smoke"]["bootstrap"]), min_pos=1, min_donor_pairs=1)
    return _NS(root=Path(root), u_run=Path(u_run), cfg=c, species=list(ctx.species), planted=list(ctx.planted),
               encoder="perch2n", native=True)


def tracking_stats(D, ck: str, rule: str, R_: int, min_pairs: int, arm_prefix: str = "") -> Dict[str, Any]:
    """Primary (full - bm10 species-mean tracking, FNJV donors, total effect) and control (plant_m20 - bm10, planted
    donors, planted group) with bootstrap arrays; rule 'adev' = the frozen study's species list as is (stage_parity),
    'heldout' = list members with >= min_pairs donor pairs (stage_analyze)."""
    import confirm_transplant as CT

    dsp = D.donor_species(R_)
    loss = "bce"

    def m1(s):
        return np.array([[1.0 if dsp[i, r] == s else 0.0 for r in range(R_)] for i in range(D.n)])
    E = CT.effects(D, "fnjv", "total", f"{arm_prefix}full-minus-bm10", loss, ck, R_)
    used = [s for s in D.sp_mean if rule == "adev" or int(m1(s).sum()) >= min_pairs]
    T = [CT.track(D, E, m1(s), D.sp.index(s)) for s in used]
    pt, bt = float(np.mean([t[0] for t in T])), np.mean([t[1] for t in T], 0)
    Ec = CT.effects(D, "fnjvplant", "total", f"{arm_prefix}plant_m20-minus-bm10", loss, ck, R_)
    grp = np.array([[1.0 if dsp[i, r] in D.ctx.planted else 0.0 for r in range(R_)] for i in range(D.n)])
    G = [CT.track(D, Ec, grp, D.sp.index(s)) for s in D.planted_kept]
    cpt, cbt = float(np.mean([g[0] for g in G])), np.mean([g[1] for g in G], 0)
    return {"species_used": used, "planted_kept": list(D.planted_kept), "primary": pt, "primary_boot": bt,
            "control": cpt, "control_boot": cbt, "ratio": pt / cpt, "ratio_boot": bt / cbt}


def _ci(b, lo=2.5, hi=97.5):
    return [float(x) for x in np.nanpercentile(b, [lo, hi])]


def ct_adev_data(ns, root: Path, boot: Tuple[int, int]):
    """confirm_transplant.Data on an A-dev score root: its root-override branch (recipients may carry species s,
    'absent' from the truth file) is taken only when root != ctx.root, so ctx.root is set to a placeholder."""
    import confirm_transplant as CT

    ns2 = _NS(**dict(ns.__dict__, root=Path(root) / "_ct_placeholder"))
    D = CT.Data(ns2, root=Path(root), boot=boot)
    D.don = cap_donor_rounds(D.don, int(ns.cfg["fnjv_rounds"]))   # stored dev_band roots hold 8 rounds
    return D


def stage_analyze(ctx: FTContext, family: str, partial_ok: bool) -> Dict[str, Any]:
    import pandas as pd

    import analysis as A
    import devu_report as rep
    import devu_work as work
    import confirm_transplant as CT
    import posthoc_contrast as PH

    fam = ctx.family_cfg(family)
    froot = ctx.root / family
    out = froot / ("report" + ctx.out_sfx)
    out.mkdir(parents=True, exist_ok=True)
    cks = list(ctx.cfg["checkpoints"])
    units = [u for u in ctx.units(family) if (ctx.unit_dir(family, u["label"]) / "DONE").exists()]
    if len(units) < len(ctx.units(family)) and not partial_ok:
        raise SystemExit(f"{family}: not all units DONE")
    udf = pd.DataFrame(units)[["arm", "loss", "seed", "label"]]
    summary: Dict[str, Any] = {"family": family, "units": [u["label"] for u in units], "smoke": ctx.smoke,
                               "code_sha256": code_sha(), "out_tag": ctx.out_sfx}

    # ---- (a) U1 tables: cmAP5 per arm, paired bootstrap vs bm10 / full (U1 resamples), threshold 0.5, injection
    tkeys, tn, Y = truth_reference(ctx)
    tdir = froot / "truth"
    if ctx.smoke or tn is None:
        T = ctx.tables()
        tdir.mkdir(parents=True, exist_ok=True)
        z0 = np.load(ctx.unit_dir(family, units[0]["label"]) / "val_outputs.npz")
        ninst = z0["n_inst"]
        np.savez_compressed(tdir / "val_truth.npz", keys=np.array(tkeys), n_inst=ninst, Y_bag=Y,
                            Y_seg=np.zeros((int(ninst.sum()), ctx.C), bool))
        nb = int(ctx.cfg["smoke"]["bootstrap"]) if ctx.smoke else int(ctx.ucfg["eval"]["bootstrap"])
        np.save(tdir / "boot_idx.npy", np.random.default_rng(int(ctx.ucfg["eval"]["bootstrap_seed"]))
                .integers(0, len(tkeys), size=(nb, len(tkeys))))
        truth_f, boot_f, u_run = tdir / "val_truth.npz", tdir / "boot_idx.npy", froot
        (froot / ("eval" + ctx.out_sfx)).mkdir(exist_ok=True)
        shutil.copy2(truth_f, froot / ("eval" + ctx.out_sfx) / "val_truth.npz")
    else:
        u_run = ctx.refs["u_run"]
        truth_f, boot_f = u_run / "eval" / "val_truth.npz", u_run / "eval" / "boot_idx.npy"
    edir = froot / ("eval" + ctx.out_sfx)
    edir.mkdir(exist_ok=True)
    for u in units:
        work.eval_unit({"unit_npz": str(ctx.unit_dir(family, u["label"]) / "val_outputs.npz"), "truth": str(truth_f),
                        "boot_idx": str(boot_f), "out_path": str(edir / f"{u['label']}.npz"), "checkpoints": cks})
    evals = {u["label"]: dict(np.load(edir / f"{u['label']}.npz")) for u in units}
    ucfg = dict(ctx.ucfg, eval=dict(ctx.ucfg["eval"], min_pos=(1 if ctx.smoke else ctx.ucfg["eval"]["min_pos"])))
    arm_df, pair_df, sp_df = rep.table_a(udf, evals, Y, ctx.species, ctx.planted, ucfg, cks)
    outputs: Dict[str, Dict[str, np.ndarray]] = {}
    ad = froot / ("adev" + ctx.out_sfx)
    plan = json.loads((ad / "plan.json").read_text())
    heads = json.loads((ad / "scores" / "heads.json").read_text())
    pkeys = plan["keys"]
    ppos = {k: i for i, k in enumerate(pkeys)}
    order = [ppos[k] for k in tkeys]
    cue = np.load(ad / "scores" / "cue_shap_31.npy")
    for u in units:
        z = np.load(ctx.unit_dir(family, u["label"]) / "val_outputs.npz")
        o = {k: z[k] for k in z.files if k.endswith("__bag")}
        for ck in cks:
            j = [i for i, h in enumerate(heads) if h["arm"] == u["arm"] and h["seed"] == u["seed"] and h["ck"] == ck]
            o[f"{ck}__inj_m20__bag"] = cue[order, j[0], :]
        outputs[u["label"]] = o
    f1_df = rep.table_f1(udf, outputs, Y, ctx.species, ctx.planted, ucfg, cks)
    b_df = rep.table_b(udf, outputs, Y, ctx.species, ctx.planted, ucfg, cks, {"inj_m20": -20.0}, np.load(boot_f))
    hist = []
    for u in units:
        s = json.loads((ctx.unit_dir(family, u["label"]) / "selection.json").read_text())
        hist.append({"arm": u["arm"], "loss": u["loss"], "seed": u["seed"], "best_micro_epoch": s["best_micro_epoch"],
                     "stop_epoch": s["stop_epoch"], "val_micro_f1_best": s["best_micro_val"]["micro_f1"],
                     "train_gpu_hours": s["train_seconds"] / 3600})
    for name, df in (("a_arms", arm_df), ("a_pairs", pair_df), ("a_pairs_species", sp_df), ("a_threshold05", f1_df),
                     ("b_injection", b_df), ("units", pd.DataFrame(hist))):
        df.insert(0, "family", family)
        df.to_csv(out / f"{name}.csv", index=False)

    # ---- (b) dev_band read-out on our scores (same code, same variants, same donors, same resamples)
    bctx = _band_ctx(ctx, ad, u_run, ctx.bcfg, fam["seeds"])

    class Diff2(PH.Diff):
        def groups(self):
            return [(f"{a}-minus-bm10", "bce", ck) for a in ("full", "plant_m20") for ck in cks]
    D = A.Data(bctx)
    A.tracking(D).to_csv(out / "transplant_tracking.csv", index=False)
    Dd = Diff2(bctx)
    A.tracking(Dd).to_csv(out / "tracking_minus_bm10.csv", index=False)
    rows = []
    ops = [("clean", "clean_shap_15", "zero_H"), ("cue", "cue_shap_15", "zero_H"), ("clean", "clean_road_H", "road_H"),
           ("cue", "cue_road_H", "road_H"), ("clean", "clean_ttbm10", "ttbm10")]
    for DD in (D, Dd):
        groups = DD.groups() if DD is Dd else [(a, "bce", ck) for a in ctx.cfg["arms"] for ck in cks]
        for arm, loss, ck in groups:
            for recip, var, op in ops:
                z0 = DD.z(f"{recip}_shap_31", arm, loss, ck)
                rows += A.species_rows(DD, (DD.z(var, arm, loss, ck) - z0).mean(1),
                                       {"recip": recip, "op": op, "arm": arm, "loss": loss, "ck": ck})
            rows += A.species_rows(DD, (DD.z("cue_shap_31", arm, loss, ck) - DD.z("clean_shap_31", arm, loss, ck)).mean(1),
                                   {"recip": "clean", "op": "cue_injection_m20", "arm": arm, "loss": loss, "ck": ck})
    pd.DataFrame(rows).to_csv(out / "deletion_subset.csv", index=False)

    # ---- (c) ratio on A-dev + paired comparison with the frozen heads (same recipients, donors, resamples)
    R_ = int(ctx.bcfg["fnjv_rounds"])
    minp = int(ctx.bcfg["min_donor_pairs"])
    have_sp = bool(ctx.refs.get("band_species_from")) and (Path(ctx.refs["band_species_from"]) / "perch2n" / "analysis"
                                                           / "posthoc" / "tracking_minus_bm10.csv").exists()
    ratio_rows = []
    if have_sp:
        bseed, bn_ = int(ctx.bcfg["boot_seed"]), int(bctx.cfg["bootstrap"])
        Dft = ct_adev_data(bctx, ad, (bseed, bn_))
        frozen_root = ctx.refs.get("band")
        fz = None
        if frozen_root and (frozen_root / "scores" / "heads.json").exists() and not ctx.smoke:
            fctx = _band_ctx(ctx, frozen_root, u_run, ctx.bcfg, ctx.bcfg["seeds"])
            fz = ct_adev_data(fctx, frozen_root, (bseed, bn_))
        ratio_rows += _ratio_rows("adev", Dft, fz, cks, "adev", R_, minp, family)
        # ---- (d) held-out no-target recordings (the confirm run's code and quantities)
        if "heldout" not in ctx.sets:
            log("ANALYZE: --sets adev -> held-out read-out skipped")
            pd.DataFrame(ratio_rows).to_csv(out / "tracking_ratio_vs_frozen.csv", index=False)
            summary["ratio_rows"] = ratio_rows
            write_json(out / "summary.json", dict(summary, sets=list(ctx.sets)))
            log(f"ANALYZE {family}: report in {out}")
            return summary
        ho = froot / ("heldout" + ctx.out_sfx)
        hctx = _band_ctx(ctx, ho, u_run, ctx.ccfg, fam["seeds"])
        (ho / "analysis").mkdir(parents=True, exist_ok=True)
        try:
            CT.stage_analyze(hctx)
            Dho = CT.Data(hctx)                       # root == ctx.root: recipients carry no target species
            fzh = None
            croot = ctx.refs.get("confirm")
            if croot and (croot / "scores" / "heads.json").exists() and not ctx.smoke:
                fzh = CT.Data(_band_ctx(ctx, croot, u_run, ctx.ccfg, ctx.ccfg["seeds"]))
                fzh.don = cap_donor_rounds(fzh.don, int(ctx.ccfg["fnjv_rounds"]))   # 8 stored rounds
            ratio_rows += _ratio_rows("heldout", Dho, fzh, cks, "heldout", int(ctx.ccfg["fnjv_rounds"]),
                                      int(hctx.cfg["min_donor_pairs"]), family)
        except Exception:
            if not ctx.smoke:
                raise
            log(f"ANALYZE (smoke): held-out read-out skipped (too few recipients)\n{traceback.format_exc()}")
        pd.DataFrame(ratio_rows).to_csv(out / "tracking_ratio_vs_frozen.csv", index=False)
    else:
        log("ANALYZE: band_species_from missing -> ratio / held-out / frozen comparison skipped")
    summary["ratio_rows"] = ratio_rows
    write_json(out / "summary.json", summary)
    log(f"ANALYZE {family}: report in {out}")
    return summary


def _ratio_rows(setname, Dft, Dfz, cks, rule, R_, minp, family) -> List[Dict[str, Any]]:
    rows = []
    for ck in cks:
        a = tracking_stats(Dft, ck, rule, R_, minp)
        b = tracking_stats(Dfz, "best_micro", rule, R_, minp) if Dfz is not None else None
        for q in ("primary", "control", "ratio"):
            r = {"set": setname, "family": family, "ck": ck, "quantity": q, "est": a[q], "ci95": _ci(a[f"{q}_boot"]),
                 "species_used": " ".join(a["species_used"]) if q != "control" else " ".join(a["planted_kept"])}
            if b is not None:
                d = a[f"{q}_boot"] - b[f"{q}_boot"]
                r.update(frozen_bce_best_micro=b[q], frozen_ci95=_ci(b[f"{q}_boot"]), diff_ft_minus_frozen=a[q] - b[q],
                         diff_ci95=_ci(d), diff_p_two_sided=float(min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0)))))
            rows.append(r)
    return rows


# ==============================================================================================================
# driver
# ==============================================================================================================

STAGES = ("PREP", "VARIANTS", "PARITY", "TRAIN", "SCORE", "ANALYZE")


def driver(argv: Optional[Sequence[str]], families: Sequence[str], make_engine: Callable, load_fn: Callable,
           description: str) -> int:
    ap = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", required=True, help=",".join(STAGES))
    ap.add_argument("--family", choices=list(families), default=None)
    ap.add_argument("--units", default="", help="comma list of unit labels (e.g. full__bce__s0); default all")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--profile", default=None)
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    ap.add_argument("--embedder", choices=["flax", "savedmodel"], default="flax")
    ap.add_argument("--parity-parts", default="fnjv,adev_clean,adev_var,heldout_var")
    ap.add_argument("--partial-ok", action="store_true")
    ap.add_argument("--rescore", action="store_true")
    ap.add_argument("--sets", default="adev,heldout", help="adev,heldout (default) or adev: VARIANTS / SCORE / ANALYZE")
    ap.add_argument("--out-tag", default="", help="SCORE / ANALYZE outputs in <which>_<tag>/, report_<tag>/, eval_<tag>/")
    ap.add_argument("--no-gate", action="store_true", help="smoke only: skip the parity gates")
    a = ap.parse_args(argv)
    if a.no_gate and not a.smoke:
        raise SystemExit("--no-gate is allowed with --smoke only")
    signal.signal(signal.SIGUSR1, _sig)
    signal.signal(signal.SIGTERM, _sig)
    cfg = read_yaml(a.config)
    ctx = FTContext(cfg, smoke=a.smoke, profile=a.profile)
    sets = tuple(x for x in a.sets.split(",") if x)
    if not sets or "adev" not in sets or not set(sets) <= {"adev", "heldout"}:
        raise SystemExit("--sets: adev or adev,heldout")
    ctx.sets = sets
    if a.out_tag:
        if not re.fullmatch(r"[A-Za-z0-9]+", a.out_tag):
            raise SystemExit("--out-tag: letters and digits only")
        ctx.out_sfx = "_" + a.out_tag
    ctx.root.mkdir(parents=True, exist_ok=True)
    stages = [s.strip().upper() for s in a.stages.split(",") if s.strip()]
    only = [u for u in a.units.split(",") if u]
    for s in stages:
        if s not in STAGES:
            raise SystemExit(f"unknown stage {s}")
        if s in ("TRAIN", "SCORE", "ANALYZE") and not a.family:
            raise SystemExit(f"{s} needs --family")
    write_json(ctx.root / "provenance" / f"run_{os.environ.get('SLURM_JOB_ID', 'local')}_{int(time.time())}.json",
               {"argv": sys.argv, "profile": ctx.profile, "code_sha256": code_sha(), "refs": ctx.refs,
                "host": os.uname().nodename if hasattr(os, "uname") else "", "env": os.environ.get("CONDA_DEFAULT_ENV"),
                "precision": _audit_precision()})
    try:
        for s in stages:
            t0 = time.perf_counter()
            log(f"=== {s} ===")
            if s == "PREP":
                stage_prep(ctx, a.workers)
            elif s == "VARIANTS":
                stage_variants(ctx, a.workers)
            elif s == "PARITY":
                stage_parity(ctx, a.embedder, [p for p in a.parity_parts.split(",") if p])
            elif s == "TRAIN":
                stage_train(ctx, a.family, make_engine, load_fn, only, gate=not a.no_gate)
            elif s == "SCORE":
                stage_score(ctx, a.family, a.partial_ok, a.rescore, gate=not a.no_gate)
            elif s == "ANALYZE":
                stage_analyze(ctx, a.family, a.partial_ok)
            log(f"=== {s} finished in {time.perf_counter() - t0:.0f}s ===")
    except Requeue:
        log("stop signal: exit 75 (units resume from their last epoch)")
        return 75
    except SystemExit:
        raise
    except Exception:
        log(f"FAILED:\n{traceback.format_exc()}")
        return 1
    return 0
