"""Donor plan and truth table of a scored recording set. Used by audit/heldout_run.py."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Sequence, Tuple

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parents[1]
for _p in (str(CODE_ROOT), str(CODE_ROOT / "experiments" / "dev_used"), str(CODE_ROOT / "experiments" / "dev_band"),
           str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def draw_donors(train: pd.DataFrame, keys: Sequence[str], seed: str, rounds: int) -> Tuple[pd.DataFrame, List[str]]:
    """Rule of confirm_transplant.stage_plan: per recipient and round, donor species uniform over the FNJV species,
    then the file uniform within species; Generator seeded with band_ops.seed_of(seed, 'fnjv', key, round)."""
    import band_ops as BO

    sp_list = sorted(train["label_code"].astype(str).unique())
    rows = []
    for key in keys:
        for r in range(int(rounds)):
            rng = np.random.default_rng(BO.seed_of(str(seed), "fnjv", str(key), str(r)))
            s = sp_list[int(rng.integers(len(sp_list)))]
            cand = train[train["label_code"].astype(str) == s].reset_index(drop=True)
            d = cand.iloc[int(rng.integers(len(cand)))]
            rows.append({"key": str(key), "src": "fnjv", "round": r, "donor_key": str(d["key"]),
                         "donor_path": str(d["audio_path"]), "donor_species": s})
    return pd.DataFrame(rows), sp_list


def truth_matrix(table: pd.DataFrame, species: Sequence[str]) -> np.ndarray:
    """Recording-level presence [n, C]: pamwsl.bags.eval_target (strong events, else label_code), as in the truth
    file of every evaluation (build_bag)."""
    from pamwsl.bags import _as_events, eval_target

    idx = {c: i for i, c in enumerate(species)}
    return np.stack([eval_target(str(r.get("label_code") or ""), _as_events(r.get("strong_events")), idx,
                                 len(species)).numpy() > 0 for r in table.to_dict("records")]).astype(bool)
