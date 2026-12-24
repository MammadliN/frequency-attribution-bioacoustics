#!/usr/bin/env bash
# Build one venv on the GPU server (no scheduler, no container) idempotently; the GPU-server twin of
# slurm/env_build.sh (same READY / lock / resolved.txt contract). The interpreter is uv's CPython 3.12.3
# (= the python of the NGC 25.06 container used on the Slurm cluster) and packages come from `uv pip install`
# (same requirements files; pip's index behaviour via --index-strategy unsafe-best-match).
#
#   PAMWSL_ENV_NAME=pamwsl_gpu PAMWSL_REQUIREMENTS=<code>/requirements/pamwsl_gpu.txt \
#     bash <code>/toaster/env_build_toaster.sh
#
#   <envs>/<name>/               the venv (envs root: PAMWSL_ENVS_ROOT, required)
#   <envs>/<name>.READY          sha256 of the requirements file it was built from
#   <envs>/<name>.resolved.txt   pip freeze --all of the built env
#   <envs>/<name>.build.log      uv / pip output of the build
#
# Tools: PAMWSL_UV (default: `uv` on PATH, else ~/.local/bin/uv); PAMWSL_PYTHON (default: the CPython 3.12.3 that
# `uv python find 3.12.3` returns; install it once with `uv python install 3.12.3`).
#
# Resolved versions: when toaster/locks/<name>.txt exists (the resolved.txt of the same env built on the Slurm
# cluster), it is passed as a constraints file, so every package - also the ones the requirements file leaves
# unpinned - gets the same version. PAMWSL_LOCK=<file> picks another file, PAMWSL_LOCK=none builds without one.
# With such a file, READY holds sha256("<sha256 of requirements> <sha256 of the version file>").
#
# If READY exists but the requirements changed, the existing env is never touched (exit 3): use a new
# PAMWSL_ENV_NAME. One builder at a time: the atomic `mkdir <envs>/<name>.building`, as in slurm/env_build.sh.
set -euo pipefail
CODE=${PAMWSL_CODE_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}
ENVS=${PAMWSL_ENVS_ROOT:?set PAMWSL_ENVS_ROOT (folder of the Python environments)}
NAME=${PAMWSL_ENV_NAME:-pamwsl_cpu}
REQ=${PAMWSL_REQUIREMENTS:-$CODE/requirements/pamwsl_cpu.txt}
UV=${PAMWSL_UV:-$(command -v uv || echo "$HOME/.local/bin/uv")}
[[ -x "$UV" ]] || { echo "env_build_toaster: uv not found at $UV (install uv or set PAMWSL_UV)" >&2; exit 2; }
PY=${PAMWSL_PYTHON:-$("$UV" python find 3.12.3 2>/dev/null || true)}
ENV="$ENVS/$NAME"
READY="$ENVS/$NAME.READY"
mkdir -p "$ENVS"
[[ -x "$PY" ]] || { echo "env_build_toaster: python 3.12.3 not found (run: uv python install 3.12.3, or set PAMWSL_PYTHON)" >&2; exit 2; }
[[ -f "$REQ" ]] || { echo "env_build_toaster: requirements not found: $REQ" >&2; exit 2; }
LOCK_FILE=${PAMWSL_LOCK:-$CODE/toaster/locks/$NAME.txt}
[[ "$LOCK_FILE" == none || -f "$LOCK_FILE" ]] || LOCK_FILE=none
if [[ "$LOCK_FILE" == none ]]; then
  want=$(sha256sum "$REQ" | cut -d' ' -f1)
else
  want=$(printf '%s %s' "$(sha256sum "$REQ" | cut -d' ' -f1)" "$(sha256sum "$LOCK_FILE" | cut -d' ' -f1)" | sha256sum | cut -d' ' -f1)
fi

check_ready() {  # 0 = ready and matching, 1 = not built, exits 3 on a mismatch
  [[ -f "$READY" ]] || return 1
  local have
  have=$(cut -d' ' -f1 "$READY")
  if [[ "$have" == "$want" ]]; then
    echo "env_build: $NAME ready ($want)"
    return 0
  fi
  echo "env_build: $NAME was built from another requirements file ($have != $want)." >&2
  echo "env_build: set PAMWSL_ENV_NAME to a new name to build a second env." >&2
  exit 3
}

check_ready && exit 0

LOCK="$ENVS/$NAME.building"
STALE_S=${PAMWSL_ENV_LOCK_STALE_S:-600}
MAX_WAIT_S=${PAMWSL_ENV_LOCK_MAX_WAIT_S:-5400}
waited=0
while ! mkdir "$LOCK" 2>/dev/null; do
  check_ready && exit 0
  now=$(date +%s)
  hb=$(stat -c %Y "$LOCK/heartbeat" 2>/dev/null || stat -c %Y "$LOCK" 2>/dev/null || echo "$now")
  age=$(( now - hb ))
  owner=$(cat "$LOCK/owner" 2>/dev/null || echo '?')
  if (( age > STALE_S )); then
    echo "env_build: lock $LOCK looks abandoned (heartbeat ${age}s old, owner: $owner)." >&2
    echo "env_build: if that build is gone, remove the lock and the half-built env: rm -rf '$LOCK' '$ENV'" >&2
    exit 4
  fi
  if (( waited >= MAX_WAIT_S )); then
    echo "env_build: gave up after ${waited}s waiting for $LOCK (owner: $owner)" >&2
    exit 4
  fi
  echo "env_build: another job is building $NAME (owner: $owner); waiting"
  sleep 20; waited=$((waited + 20))
done

hb_pid=''
release_lock() {
  [[ -n "$hb_pid" ]] && kill "$hb_pid" 2>/dev/null || true
  rm -rf "$LOCK"
}
trap release_lock EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
trap 'exit 129' HUP
echo "job=${PAMWSL_JOB_ID:-none} host=$(hostname) pid=$$ since=$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$LOCK/owner"
touch "$LOCK/heartbeat"
( while sleep 30; do touch "$LOCK/heartbeat" 2>/dev/null || exit 0; done ) &
hb_pid=$!
check_ready && exit 0

LOG="$ENVS/$NAME.build.log"
echo "env_build: building $ENV from $REQ (log: $LOG)"
unset PIP_CONSTRAINT PYTHONPATH PYTHONHOME LD_LIBRARY_PATH LD_PRELOAD VIRTUAL_ENV CONDA_PREFIX
rm -rf "$ENV"               # only reached by the lock holder when no READY marker exists (half-built env)
{
  echo "# $(date -u +%FT%TZ) uv=$("$UV" --version) python=$("$PY" -V 2>&1) req=$REQ sha256=$want"
  "$UV" venv --python "$PY" "$ENV"
  # pip itself, at the version the Slurm-cluster envs carry, so `pip check` / `pip freeze --all` are the same tools.
  "$UV" pip install --python "$ENV/bin/python" "pip==25.0.1"
  lockargs=(); [[ "$LOCK_FILE" == none ]] || lockargs=(-c "$LOCK_FILE")
  echo "# resolved versions: $LOCK_FILE"
  "$UV" pip install --python "$ENV/bin/python" --index-strategy unsafe-best-match -r "$REQ" "${lockargs[@]}"
  "$UV" pip check --python "$ENV/bin/python"
  "$ENV/bin/python" -m pip check
} 2>&1 | tee "$LOG"
"$ENV/bin/python" - <<'PY'
import importlib, importlib.util
# Same import check as slurm/env_build.sh, except that packages a requirements file does not list
# are reported as absent instead of failing.
import numpy, pandas, scipy
out = ["numpy", numpy.__version__]
for mod in ("sklearn", "soundfile", "torch", "torchaudio", "yaml"):
    if importlib.util.find_spec(mod):
        m = importlib.import_module(mod)
        out += [mod, getattr(m, "__version__", "?")]
    else:
        out += [mod, "absent"]
if importlib.util.find_spec("soundfile"):
    import soundfile
    out += ["libsndfile", soundfile.__libsndfile_version__]
print(*out)
if importlib.util.find_spec("tensorflow"):   # torch-only envs have no TF
    import tensorflow as tf
    print("tf", tf.__version__)
    assert hasattr(tf.lite, "Interpreter"), "tf.lite.Interpreter missing"
PY
"$ENV/bin/python" -m pip freeze --all > "$ENVS/$NAME.resolved.txt"
if [[ "$LOCK_FILE" == none ]]; then echo "$want  $(basename "$REQ")" > "$READY"
else echo "$want  $(basename "$REQ") lock=$(basename "$LOCK_FILE")" > "$READY"; fi
echo "env_build: $NAME READY"
