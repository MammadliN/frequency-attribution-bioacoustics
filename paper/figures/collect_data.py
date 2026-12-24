#!/usr/bin/env python
"""Write the result tables that make_figures.py reads to <AUDIT_PAPER_OUT>/figures/data.

Every table is reduced to the rows and columns of the figures; the values are copied as text. Missing files are listed,
and the figures that need them cannot be drawn. The tables stored in paper/figures/data/ were written this way.

  python paper/figures/collect_data.py"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import locations as L  # noqa: E402

import pandas as pd  # noqa: E402

DATA = L.OUT / "figures" / "data"
MODELS = {"birdnet": "recording", "perch2n": "recording", "perch_ft_partial": "window1", "perch_ft_full": "window1"}
F, A, I = "FreqRISE OLS (band H)", "direct: tp - tp without band H", "transplant effect: tp - clean"
ARMS = {"arm": ["full-bm10"], "subset": ["all eligible"], "set": ["heldout"]}


def sources():
    """name in the data folder -> (file written by the scripts of the repository, {column: rows to keep}, columns)"""
    s = {}
    for m, unit in MODELS.items():
        s[f"dev_results_{m}.csv"] = (
            L.OUT / "masking" / f"results_{m}.csv",
            {"unit": [unit], "arm": ["full-bm10"], "measure": [F, A, I],
             "statistic": ["mean over kept species", "tracking (species mean)"]},
            ["model", "unit", "inputs", "measure", "statistic", "arm", "est", "lo", "hi"])
        s[f"units_{m}_{unit}.csv"] = (
            L.OUT / "masking_heldout" / f"units_{m}_{unit}.csv", {},
            ["key", "round", "donor_species", "donor_species_scored",
             *(f"{q} | {a}" for a in ("full-bm10", "full", "bm10") for q in (F, A))])
    s["s2_F_A_by_model_rule.csv"] = (
        L.OUT / "agreement_tables" / "s2_F_A_by_model_rule.csv", {"set": ["heldout"], "rule_min_matched_units": ["20"]},
        ["set", "model", "arm", "rule_min_matched_units", "F_minus_A", "F_minus_A_lo", "F_minus_A_hi"])
    s["s2_unit_agreement.csv"] = (L.OUT / "agreement_tables" / "s2_unit_agreement.csv",
                                  {"subset": ["all eligible"], "set": ["heldout"]},
                                  ["set", "model", "arm", "subset", "n", "pearson_r", "pearson_r_lo", "pearson_r_hi",
                                   "median_abs_F_minus_A"])
    r = ["pearson_r", "pearson_r_lo", "pearson_r_hi"]
    s["split_half_vs_half.csv"] = (L.OUT / "split_half" / "split_half_vs_half.csv", {**ARMS, "split_seed": ["20261222"]},
                                   ["set", "model", "arm", "subset", "split_seed", "n"] + r)
    s["split_half_vs_direct.csv"] = (L.OUT / "split_half" / "split_half_vs_direct.csv", ARMS,
                                     ["set", "model", "arm", "subset", "split_seed", "estimate", "n"] + r)
    s["shapley_contexts.csv"] = (L.OUT / "band_combinations" / "shapley_contexts.csv", {},
                                 ["model", "arm", "estimate", "n", "r_A", "r_A_lo", "r_A_hi"])
    for e in ("birdnet", "perch2n"):
        s[f"withheld_{e}.csv"] = (
            L.OUT / "masking_folds" / f"stats_{e}.csv",
            {"rule": ["K1"], "arm": ["full-bm10"], "classifiers": ["fold|seen", "fold|withheld"], "stat": ["halves", "r"]},
            ["encoder", "rule", "classifiers", "arm", "stat", "est", "group_lo", "group_hi", "group_n"])
    s["example_ex00.npz"] = (L.OUT / "example_spectra" / "ex00.npz", None, None)
    return s


def main() -> int:
    DATA.mkdir(parents=True, exist_ok=True)
    missing = []
    for name, (src, keep, columns) in sources().items():
        if not src.is_file():
            missing.append((name, src))
            continue
        if keep is None:                                       # spectrogram, copied
            shutil.copyfile(src, DATA / name)
            continue
        d = pd.read_csv(src, dtype=str, keep_default_na=False)
        for column, values in keep.items():
            d = d[d[column].isin(values)]
        d[columns].to_csv(DATA / name, index=False, lineterminator="\n")
    for name, src in missing:
        print(f"missing: {name}  <- {src}")
    print(f"{DATA}: {len(list(DATA.iterdir()))} files")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
