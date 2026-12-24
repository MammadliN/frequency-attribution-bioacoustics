"""Path profiles: configs/paths.yaml + PAMWSL_* environment overrides.

Usage:
    paths = load_paths()            # profile from PAMWSL_PROFILE or auto-detected
    paths["birdnet_model"]         # -> pathlib.Path
    path_of("data_root", "cache")    # one key of the active profile (+ parts), cached

path_of(..., must_exist=True) is for inputs: on a server profile other than the Slurm-cluster one (e.g. the GPU
server) a missing path raises MissingPathError at once, naming the key and the profile (data that is not on that
machine yet). On the Slurm-cluster and local profiles it only resolves (no existence check); PAMWSL_PATH_CHECK=1
forces the check on every profile.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Mapping, Optional

try:
    import yaml
except ModuleNotFoundError:  # pragma: no cover - envs without PyYAML use the small parser below
    yaml = None

CODE_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = CODE_ROOT / "configs"
DEFAULT_PATHS_YAML = CONFIG_DIR / "paths.yaml"

_REF = re.compile(r"\$\{([A-Za-z0-9_]+)\}")
HOST_KIND_PROFILES = {"slurm": "pegasus", "gpu_server": "toaster", "local": "local"}


def default_profile() -> str:
    """PAMWSL_PROFILE if set; else PAMWSL_HOST_KIND (slurm -> 'pegasus', gpu_server -> 'toaster', local -> 'local');
    else 'pegasus' when the Slurm-cluster marker directory exists (PAMWSL_SLURM_MARKER_DIR, default /cluster/work),
    'toaster' when the GPU-server marker directory exists (PAMWSL_GPU_SERVER_MARKER_DIR, default /data/user),
    else 'local'. The profile names are the keys of configs/paths.yaml ('pegasus' = the Slurm cluster,
    'toaster' = the GPU server)."""
    env = os.environ.get("PAMWSL_PROFILE", "").strip()
    if env:
        return env
    kind = os.environ.get("PAMWSL_HOST_KIND", "").strip().lower()
    if kind:
        if kind not in HOST_KIND_PROFILES:
            raise ValueError(f"PAMWSL_HOST_KIND={kind!r}; expected one of {sorted(HOST_KIND_PROFILES)}")
        return HOST_KIND_PROFILES[kind]
    if os.name == "posix" and Path(os.environ.get("PAMWSL_SLURM_MARKER_DIR", "/cluster/work")).is_dir():
        return "pegasus"
    if os.name == "posix" and Path(os.environ.get("PAMWSL_GPU_SERVER_MARKER_DIR", "/data/user")).is_dir():
        return "toaster"
    return "local"


@dataclass(frozen=True)
class Paths:
    profile: str
    values: Mapping[str, str] = field(default_factory=dict)

    def __getitem__(self, key: str) -> Path:
        if key not in self.values:
            raise KeyError(f"paths.yaml profile '{self.profile}' has no key '{key}'")
        return Path(self.values[key])

    def __contains__(self, key: str) -> bool:
        return key in self.values

    def get(self, key: str, default: Optional[Path] = None) -> Optional[Path]:
        return Path(self.values[key]) if key in self.values else default

    def as_dict(self) -> Dict[str, str]:
        return dict(self.values)


def _resolve_refs(values: Dict[str, str]) -> Dict[str, str]:
    out = dict(values)
    for _ in range(20):
        changed = False
        for key, val in out.items():
            def repl(m: re.Match) -> str:
                ref = m.group(1)
                if ref not in out:
                    raise KeyError(f"paths.yaml: '{key}' references unknown key '{ref}'")
                return out[ref]

            new = _REF.sub(repl, val)
            if new != val:
                out[key] = new
                changed = True
        if not changed:
            return out
    raise ValueError("paths.yaml: unresolved or cyclic ${...} references")


def _parse_simple_yaml(text: str) -> Dict:
    """Parser for the subset of YAML that configs/paths.yaml uses (used only when PyYAML is missing):
    `profiles:`, 2-space profile names with an optional `&anchor`, 4-space `key: value` lines, `<<: *anchor`,
    full-line and trailing ` #` comments. tests/test_paths_profiles.py checks it equals yaml.safe_load."""
    profiles: Dict[str, Dict[str, str]] = {}
    anchors: Dict[str, Dict[str, str]] = {}
    cur: Optional[Dict[str, str]] = None
    for line in text.splitlines():
        body = line.split(" #", 1)[0].rstrip() if not line.lstrip().startswith("#") else ""
        if not body.strip():
            continue
        indent = len(body) - len(body.lstrip())
        if indent == 0:
            continue                                   # "profiles:"
        key, _, val = body.strip().partition(":")
        val = val.strip()
        if indent == 2:
            cur = profiles.setdefault(key, {})
            if val.startswith("&"):
                anchors[val[1:]] = cur
        elif cur is not None and key == "<<" and val.startswith("*"):
            cur.update(anchors[val[1:]])
        elif cur is not None:
            cur[key] = val
    return {"profiles": profiles}


def load_paths(profile: Optional[str] = None, yaml_path: Optional[Path] = None) -> Paths:
    yaml_path = Path(yaml_path) if yaml_path else DEFAULT_PATHS_YAML
    with open(yaml_path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) if yaml is not None else _parse_simple_yaml(fh.read())
    profile = profile or default_profile()
    profiles = raw.get("profiles", {})
    if profile not in profiles:
        raise KeyError(f"Unknown path profile '{profile}'. Available: {sorted(profiles)}")
    values = {str(k): str(v) for k, v in profiles[profile].items()}
    # Environment overrides are applied before ${...} resolution.
    for key in list(values):
        env = os.environ.get("PAMWSL_" + key.upper())
        if env:
            values[key] = env
    return Paths(profile=profile, values=_resolve_refs(values))


def expand_config_path(value, paths: Paths) -> Path:
    """Resolve ${name} references in a path value of an experiment config: `name` is a key of the paths profile
    (e.g. ${data_root}, ${runs_root}), `audit_root` is the runs root of audit/roots.py ($AUDIT_ROOT, else
    `runs_root` of the profile), any other name is an environment variable. A value without ${...} is used as given."""
    def repl(m: re.Match) -> str:
        ref = m.group(1)
        if ref in paths:
            return str(paths[ref])
        if ref == "audit_root":
            return os.environ.get("AUDIT_ROOT") or str(paths["runs_root"])
        if ref in os.environ:
            return os.environ[ref]
        raise KeyError(f"config path {value!r}: unknown reference ${{{ref}}} (no paths key or environment variable)")

    return Path(_REF.sub(repl, str(value)))


# ----------------------------------------------------------------------------- single-key lookups
_ACTIVE: Dict[str, Paths] = {}
NO_CHECK_PROFILES = ("pegasus", "local")


class MissingPathError(FileNotFoundError):
    """An input path of the active profile does not exist on this machine."""


def active_paths(profile: Optional[str] = None) -> Paths:
    """load_paths(profile) of the active profile, cached per process (env overrides read once)."""
    name = profile or default_profile()
    if name not in _ACTIVE:
        _ACTIVE[name] = load_paths(name)
    return _ACTIVE[name]


def path_of(key: str, *parts: str, must_exist: bool = False, profile: Optional[str] = None) -> Path:
    """Path of `key` in the active profile, joined with `parts`. See the module docstring for must_exist."""
    paths = active_paths(profile)
    p = paths[key].joinpath(*parts) if parts else paths[key]
    force = os.environ.get("PAMWSL_PATH_CHECK", "") == "1"
    if must_exist and (force or paths.profile not in NO_CHECK_PROFILES) and not p.exists():
        import socket

        raise MissingPathError(
            f"paths.yaml key '{key}'{' + ' + '/'.join(parts) if parts else ''} (profile '{paths.profile}') -> {p} "
            f"does not exist on this machine ({socket.gethostname()}). The data is not here yet: copy it to this "
            f"machine or run this job on a machine that has it.")
    return p
