"""Species-set registry (configs/species_sets.yaml)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import yaml

from .paths import CONFIG_DIR

DEFAULT_SPECIES_YAML = CONFIG_DIR / "species_sets.yaml"


@dataclass(frozen=True)
class FnjvSource:
    collection: str
    metadata_key: str
    audio_dir_key: str
    relabel: Mapping[int, str] = field(default_factory=dict)
    exclude: Tuple[int, ...] = ()


@dataclass(frozen=True)
class ValidationProtocol:
    protocol: str
    test_size: float
    split_seed: int


@dataclass(frozen=True)
class SpeciesSet:
    name: str
    species: Tuple[str, ...]
    fnjv_sources: Tuple[FnjvSource, ...]
    dedupe_on: str
    anuraset_labels_key: str
    validation: ValidationProtocol
    expected: Mapping[str, Any] = field(default_factory=dict)
    description: str = ""
    eval_audio_root_key: str = "anuraset_raw"   # paths key of the evaluation audio root

    @property
    def n_classes(self) -> int:
        return len(self.species)

    def index(self) -> Dict[str, int]:
        return {code: i for i, code in enumerate(self.species)}


def _parse_set(name: str, raw: Mapping[str, Any]) -> SpeciesSet:
    species = tuple(str(s) for s in raw["species"])
    if len(set(species)) != len(species):
        raise ValueError(f"species set {name}: duplicate species codes")
    sources = []
    for src in raw["fnjv_sources"]:
        sources.append(FnjvSource(
            collection=str(src["collection"]),
            metadata_key=str(src["metadata_key"]),
            audio_dir_key=str(src["audio_dir_key"]),
            relabel={int(k): str(v) for k, v in (src.get("relabel") or {}).items()},
            exclude=tuple(int(x) for x in (src.get("exclude") or [])),
        ))
    for src in sources:
        bad = [c for c in src.relabel.values() if c not in species]
        if bad:
            raise ValueError(f"species set {name}: relabel targets not in species list: {bad}")
    val = raw["validation"]
    return SpeciesSet(
        name=name,
        species=species,
        fnjv_sources=tuple(sources),
        dedupe_on=str(raw.get("dedupe_on", "Arquivo do registro")),
        anuraset_labels_key=str(raw["anuraset_labels_key"]),
        validation=ValidationProtocol(
            protocol=str(val["protocol"]),
            test_size=float(val["test_size"]),
            split_seed=int(val["split_seed"]),
        ),
        expected=dict(raw.get("expected") or {}),
        description=str(raw.get("description", "")),
        eval_audio_root_key=str(raw.get("eval_audio_root_key", "anuraset_raw")),
    )


def load_species_sets(path: Optional[Path] = None) -> Dict[str, SpeciesSet]:
    with open(path or DEFAULT_SPECIES_YAML, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return {name: _parse_set(name, body) for name, body in raw["sets"].items()}


def get_species_set(name: str, path: Optional[Path] = None) -> SpeciesSet:
    sets = load_species_sets(path)
    if name not in sets:
        raise KeyError(f"Unknown species set '{name}'. Available: {sorted(sets)}")
    return sets[name]
