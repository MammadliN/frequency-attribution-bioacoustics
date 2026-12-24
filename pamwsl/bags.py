"""Bags built from BirdNET NPZ caches.

A bag is one recording; its instances are the 3 s / 1 s-hop BirdNET windows. Window times come
from the NPZ starts/ends (identical to the 22 kHz windows derived from audio, whose count
must match the NPZ row count).

Targets:
  * weak target  : multi-hot of the '|'-separated label_code (single code -> one-hot);
  * eval target  : union of strong-event labels when the bag has target events, else weak;
  * segment truth: window w is positive for class c if any c event overlaps it by more than
                   0 s, i.e. max(w.start, ev.start) < min(w.end, ev.end).
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from .birdnet import EMBED_DIM, EmbeddingStore, validate_native_segments, validate_segments

LABEL_SEP = "|"

Event = Tuple[float, float, str]


@dataclass
class Bag:
    key: str
    source: str
    label_code: str
    embeddings: torch.Tensor            # [n, D] float32
    starts: np.ndarray                  # [n] float32 seconds
    ends: np.ndarray                    # [n] float32 seconds
    strong_events: Tuple[Event, ...]
    weak_target: torch.Tensor           # [C] float32
    eval_target: torch.Tensor           # [C] float32
    segment_target: np.ndarray          # [n, C] int32 (all zeros without strong events)

    @property
    def n_instances(self) -> int:
        return int(self.embeddings.shape[0])


def parse_label_code(code: object) -> List[str]:
    if code is None or (isinstance(code, float) and np.isnan(code)):
        return []
    return [p.strip() for p in str(code).split(LABEL_SEP) if p.strip()]


def multi_hot(codes: Sequence[str], species_index: Mapping[str, int], n_classes: int) -> torch.Tensor:
    target = torch.zeros(n_classes, dtype=torch.float32)
    for c in codes:
        idx = species_index.get(c)
        if idx is not None:
            target[idx] = 1.0
    return target


def eval_target(label_code: str, events: Sequence[Event], species_index: Mapping[str, int],
                n_classes: int) -> torch.Tensor:
    if events:
        t = multi_hot([e[2] for e in events], species_index, n_classes)
        if torch.any(t > 0):
            return t
    return multi_hot(parse_label_code(label_code), species_index, n_classes)


def segment_labels(starts: np.ndarray, ends: np.ndarray, events: Sequence[Event],
                   species: Sequence[str]) -> np.ndarray:
    """[n_windows, C] int32: overlap > 0 s with any event of that class."""
    n = len(starts)
    out = np.zeros((n, len(species)), dtype=np.int32)
    if not events:
        return out
    ws = starts.astype(np.float64)
    we = ends.astype(np.float64)
    for c_idx, code in enumerate(species):
        for es, ee, lab in events:
            if lab != code:
                continue
            hit = np.maximum(ws, float(es)) < np.minimum(we, float(ee))
            out[:, c_idx] |= hit.astype(np.int32)
    return out


def _as_events(value: object) -> Tuple[Event, ...]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ()
    if isinstance(value, str):  # e.g. "[]" read back from a CSV
        value = [] if value.strip() in ("", "[]") else ast.literal_eval(value)
    return tuple((float(s), float(e), str(l)) for s, e, l in value)


def build_bag(row: Mapping[str, object], store: EmbeddingStore, species: Sequence[str],
              species_index: Optional[Mapping[str, int]] = None, dim: int = EMBED_DIM,
              native_window_s: Optional[float] = None) -> Bag:
    """native_window_s: the store holds native-input windows of that length (no zero padding)."""
    species_index = species_index or {c: i for i, c in enumerate(species)}
    key = str(row["key"])
    emb, starts, ends = store.load(key)
    if native_window_s is None:
        validate_segments(emb, starts, ends, dim=dim, where=f"{store.name}:{key}")
    else:
        validate_native_segments(emb, starts, ends, float(native_window_s), dim, where=f"{store.name}:{key}")
    events = _as_events(row.get("strong_events"))
    label_code = str(row.get("label_code") or "")
    n_classes = len(species)
    return Bag(
        key=key,
        source=str(row.get("source", "")),
        label_code=label_code,
        embeddings=torch.from_numpy(np.ascontiguousarray(emb, dtype=np.float32)),
        starts=np.asarray(starts, dtype=np.float32),
        ends=np.asarray(ends, dtype=np.float32),
        strong_events=events,
        weak_target=multi_hot(parse_label_code(label_code), species_index, n_classes),
        eval_target=eval_target(label_code, events, species_index, n_classes),
        segment_target=segment_labels(np.asarray(starts), np.asarray(ends), events, species),
    )


def build_bags(table: pd.DataFrame, stores: Mapping[str, EmbeddingStore], species: Sequence[str],
               dim: int = EMBED_DIM, native_window_s: Optional[float] = None) -> List[Bag]:
    """Build bags in table order; `stores` maps the table's `source` column to a store.
    `dim`: embedding width of the stores (1024 BirdNET, 1536 Perch 2.0)."""
    species_index = {c: i for i, c in enumerate(species)}
    bags = []
    for row in table.to_dict(orient="records"):
        src = str(row.get("source", ""))
        if src not in stores:
            raise KeyError(f"No embedding store for source '{src}' (have {sorted(stores)})")
        bags.append(build_bag(row, stores[src], species, species_index, dim=dim, native_window_s=native_window_s))
    if not bags:
        raise RuntimeError("No bags built")
    return bags


def target_matrix(bags: Sequence[Bag], kind: str = "weak") -> np.ndarray:
    if kind not in ("weak", "eval"):
        raise ValueError(kind)
    rows = [(b.weak_target if kind == "weak" else b.eval_target).numpy() for b in bags]
    return np.stack(rows, axis=0).astype(np.float32)
