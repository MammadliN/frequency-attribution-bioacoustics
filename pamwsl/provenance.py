"""Provenance helpers: file hashes, code hash, environment and SLURM information, atomic JSON."""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from .paths import CODE_ROOT

# Files that make up "the code" for the code hash (relative to CODE_ROOT).
CODE_GLOBS: Tuple[str, ...] = (
    "pamwsl/**/*.py",
    "configs/*.yaml",
    "experiments/**/*.py",
    "experiments/**/*.yaml",
    "slurm/*.sh",
    "requirements/*.txt",
)

def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def code_files(root: Path = CODE_ROOT, globs: Sequence[str] = CODE_GLOBS) -> List[Path]:
    files = set()
    for pattern in globs:
        for p in root.glob(pattern):
            if p.is_file() and "__pycache__" not in p.parts:
                files.add(p)
    return sorted(files, key=lambda p: p.relative_to(root).as_posix())


def code_hash(root: Path = CODE_ROOT, globs: Sequence[str] = CODE_GLOBS) -> Tuple[str, Dict[str, str]]:
    """sha256 over '<relpath>\\t<sha256>' lines of all code files; returns (hash, per-file map)."""
    per_file = {p.relative_to(root).as_posix(): sha256_file(p) for p in code_files(root, globs)}
    blob = "\n".join(f"{k}\t{v}" for k, v in sorted(per_file.items()))
    return sha256_text(blob), per_file


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":"), default=_json_default)


def pip_freeze() -> str:
    try:
        out = subprocess.run(
            [sys.executable, "-m", "pip", "freeze", "--all"],
            capture_output=True, text=True, timeout=300, check=False,
        )
        return out.stdout
    except Exception as exc:  # pragma: no cover - environment dependent
        return f"# pip freeze failed: {exc}\n"


def write_json(path: Path, obj: Any) -> None:
    """Atomic JSON write (tmp file + os.replace)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False, sort_keys=False, default=_json_default)
        fh.write("\n")
    os.replace(tmp, path)


def write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    os.replace(tmp, path)


def read_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _json_default(obj: Any) -> Any:
    try:
        import numpy as np

        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    except ImportError:  # pragma: no cover
        pass
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    raise TypeError(f"Not JSON serialisable: {type(obj)}")


# --------------------------------------------------------------------------------------
# sha256sum-compatible manifests ("<hex>  <relative path>")
# --------------------------------------------------------------------------------------
