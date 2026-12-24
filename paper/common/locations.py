"""Folders used by the scripts in paper/. They are set as environment variables
(configs/environment.example.sh); the defaults are placeholders.

  AUDIT_ROOT        runs root of development outputs and heldout/ (audit/roots.py); read only here
  AUDIT_PAPER_OUT   everything the scripts in paper/ write
  AUDIT_EXPMATCH_ROOT   runs root of the fold classifiers with equal training counts (docs/REPRODUCE.md); read only here
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]                      # root of this repository
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from audit import roots  # noqa: E402


def _env(name: str, default) -> Path:
    return Path(os.environ.get(name) or str(default))


RUNS = roots.base()
OUT = _env("AUDIT_PAPER_OUT", "/path/to/runs/paper")
EXPMATCH = _env("AUDIT_EXPMATCH_ROOT", "/path/to/runs_expmatch")


def anuraset_audio(key: str) -> Path:
    """Raw one-minute AnuraSet recording <anuraset_raw>/<site>/<key>.wav (configs/paths.yaml)."""
    from pamwsl.paths import load_paths

    return Path(str(load_paths(None)["anuraset_raw"])) / key.split("_")[0] / f"{key}.wav"
