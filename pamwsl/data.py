"""Training (FNJV) and evaluation (AnuraSet) tables.

FNJV semantics: metadata_filtered_filled.csv, drop NaN codes and
'IGNORE', keep target species, one weak label per recording, metadata row order kept.
Also: per-source relabel/exclude by catalog number (before the IGNORE filter),
multi-collection loading with deduplication on the NFC-normalised file name (first source
wins), and loud failure when a kept file does not resolve on disk.

AnuraSet semantics: strong-label CSV grouped by
`file_name` (pandas groupby, i.e. sorted), subset 'train' if any row says train, events of
target species in CSV row order, files without target events dropped, wav path
<root>/<site>/<stem>.wav; train pool / test pool by subset; validation =
train_test_split(train_pool, test_size, random_state=split_seed, shuffle=True)[1].

Validation protocol 'explicit_val' (label CSV with a third subset value 'val'): val = the 'val' files,
train pool = 'train' + 'val' files.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import pandas as pd

from .audio import nfc, resolve_in_dir
from .paths import Paths
from .species import SpeciesSet

CATALOG_COL = "Número de catálogo"
FILE_COL = "Arquivo do registro"
CODE_COL = "Code"

TABLE_COLUMNS = ["key", "file_name", "audio_path", "label_code", "source", "collection",
                 "catalog", "subset", "strong_events"]


class DataCheckError(RuntimeError):
    """A hard data check failed (counts, lists, leakage)."""


def read_fnjv_metadata(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")
    missing = {CATALOG_COL, FILE_COL, CODE_COL}.difference(df.columns)
    if missing:
        raise DataCheckError(f"FNJV metadata {path} is missing columns {sorted(missing)}")
    return df


def load_fnjv_train_table(sset: SpeciesSet, paths: Paths, resolve_audio: bool = True
                          ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Ordered FNJV training table for a species set, plus an info dict (counts, duplicates)."""
    species = list(sset.species)
    parts: List[pd.DataFrame] = []
    info: Dict[str, Any] = {"sources": []}
    for src in sset.fnjv_sources:
        meta_path = paths[src.metadata_key]
        df = read_fnjv_metadata(meta_path)
        catalog = pd.to_numeric(df[CATALOG_COL], errors="coerce")
        df = df.assign(_catalog=catalog)
        # Relabel by catalog number BEFORE the IGNORE filter (species set in configs/species_sets.yaml).
        for cat, code in src.relabel.items():
            mask = df["_catalog"] == cat
            if int(mask.sum()) != 1:
                raise DataCheckError(f"{meta_path}: relabel catalog {cat} matches {int(mask.sum())} rows (expected 1)")
            df.loc[mask, CODE_COL] = code
        for cat in src.exclude:
            mask = df["_catalog"] == cat
            if int(mask.sum()) != 1:
                raise DataCheckError(f"{meta_path}: exclude catalog {cat} matches {int(mask.sum())} rows (expected 1)")
        df = df[~df["_catalog"].isin(list(src.exclude))]
        df = df[df[CODE_COL].notna()].copy()
        df[CODE_COL] = df[CODE_COL].astype(str).str.strip()
        df = df[df[CODE_COL] != "IGNORE"]
        df = df[df[CODE_COL].isin(species)]
        if "Classe" in df.columns and (df["Classe"].astype(str) == "Aves").any():
            raise DataCheckError(f"{meta_path}: an Aves recording survived the filters")
        audio_dir = paths[src.audio_dir_key]
        rows = []
        for name, code, cat in zip(df[FILE_COL].astype(str), df[CODE_COL], df["_catalog"]):
            audio_path = resolve_in_dir(audio_dir, name) if resolve_audio else audio_dir / name
            rows.append({
                "key": nfc(Path(name).stem),
                "file_name": name,
                "audio_path": str(audio_path),
                "label_code": str(code),
                "source": "FNJV",
                "collection": src.collection,
                "catalog": int(cat) if pd.notna(cat) else None,
                "subset": "train",
                "strong_events": [],
            })
        part = pd.DataFrame(rows, columns=TABLE_COLUMNS)
        info["sources"].append({"collection": src.collection, "metadata": str(meta_path),
                                "rows_kept": len(part),
                                "per_species": part["label_code"].value_counts().to_dict()})
        parts.append(part)

    table = pd.concat(parts, ignore_index=True)
    # Deduplicate on the NFC file name; the first source (578) wins.
    norm = table["file_name"].map(nfc)
    dup_mask = norm.duplicated(keep="first")
    dups = table[dup_mask]
    for _, d in dups.iterrows():
        first = table[(norm == nfc(d["file_name"])) & ~dup_mask].iloc[0]
        if first["label_code"] != d["label_code"]:
            raise DataCheckError(f"Duplicate file {d['file_name']!r} has codes {first['label_code']} vs {d['label_code']}")
    info["duplicates_removed"] = int(dup_mask.sum())
    info["duplicate_files"] = dups["file_name"].tolist()
    table = table[~dup_mask].reset_index(drop=True)
    if table["key"].duplicated().any():
        raise DataCheckError(f"Duplicate cache keys in FNJV table: {table.loc[table['key'].duplicated(), 'key'].tolist()}")
    if table.empty:
        raise DataCheckError(f"FNJV table for {sset.name} is empty")
    info["total"] = len(table)
    info["per_species"] = {c: int((table["label_code"] == c).sum()) for c in species}
    return table, info


def load_anuraset_table(species: Sequence[str], label_csv: Path, anura_root: Path,
                        check_audio: bool = True) -> pd.DataFrame:
    meta = pd.read_csv(label_csv)
    required = {"file_name", "file_path", "start_second", "end_second", "label", "subset"}
    missing = required.difference(meta.columns)
    if missing:
        raise DataCheckError(f"AnuraSet label CSV {label_csv} is missing columns {sorted(missing)}")
    species = list(species)
    rows: List[Dict[str, Any]] = []
    missing_audio: List[str] = []
    for file_name, grp in meta.groupby("file_name"):  # sorted by file_name
        subset_vals = {str(x).strip().lower() for x in grp["subset"].dropna().tolist()}
        subset = "val" if "val" in subset_vals else "train" if "train" in subset_vals else ("test" if "test" in subset_vals else "train")
        tgt = grp[grp["label"].isin(species)]
        events = [(float(r.start_second), float(r.end_second), str(r.label)) for r in tgt.itertuples(index=False)]
        if not events:
            continue  # USE_NEGATIVE_SAMPLES=False: only files with a target species
        stem = Path(str(file_name)).stem
        site = stem.split("_", 1)[0]
        wav = Path(anura_root) / site / f"{stem}.wav"
        if check_audio and not wav.exists():
            missing_audio.append(str(wav))
        rows.append({
            "key": nfc(stem),
            "file_name": str(file_name),
            "audio_path": str(wav),
            "label_code": events[0][2],
            "source": "ANURASET",
            "collection": site,
            "catalog": None,
            "subset": subset,
            "strong_events": events,
        })
    if missing_audio:
        raise DataCheckError(f"{len(missing_audio)} AnuraSet wav files missing, e.g. {missing_audio[:3]}")
    table = pd.DataFrame(rows, columns=TABLE_COLUMNS)
    if table.empty:
        raise DataCheckError(f"No AnuraSet files with target species in {label_csv}")
    return table


def split_anuraset(table, test_size, split_seed, protocol=""):
    """Audit wrapper: the standard split, unchanged; rows of test-run recordings keep only their key (audit.splits)."""
    from audit.splits import strip_heldout_rows
    return tuple(strip_heldout_rows(x) for x in _split_anuraset_raw(table, test_size, split_seed, protocol))


def _split_anuraset_raw(table: pd.DataFrame, test_size: float, split_seed: int, protocol: str = ""
                   ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(train_pool, val, test) with the standard split (train part of the pool is not used).
    protocol 'explicit_val': the split is given by the subset column (train / val / test)."""
    from sklearn.model_selection import train_test_split

    subset = table["subset"].str.lower()
    if protocol == "explicit_val":
        pool = table[subset.isin(["train", "val"])].reset_index(drop=True)
        val = table[subset == "val"].reset_index(drop=True)
        test = table[subset == "test"].reset_index(drop=True)
        if val.empty or test.empty or len(pool) == len(val):
            raise DataCheckError("explicit_val split needs non-empty train, val and test subsets")
        return pool, val, test
    train_pool = table[subset == "train"].reset_index(drop=True)
    test_pool = table[subset == "test"].reset_index(drop=True)
    if test_pool.empty or len(train_pool) < 2:
        raise DataCheckError("AnuraSet split needs a non-empty test subset and >= 2 train-subset files")
    train_part, val_part = train_test_split(train_pool, test_size=test_size,
                                            random_state=split_seed, shuffle=True)
    if set(train_part["key"]) & set(val_part["key"]):
        raise DataCheckError("train/val split overlap")
    return train_pool, val_part.reset_index(drop=True), test_pool

