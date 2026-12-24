#!/bin/bash
# Run every audit/test_*.py and experiments/dev_rev/test_*.py on synthetic data.
#
#   bash tests/run_all_tests.sh [PYTHON]        (from any folder; PYTHON defaults to python3)
#
# The tests need numpy, scipy, pandas, pyyaml, soundfile and torch (see requirements/pamwsl_cpu.txt).
# These settings keep the tests away from any real state:
#   - the host name is patched to "testhost" (so no host-specific branch of the code is taken), and
#   - AUDIT_SPLIT_DIR points to a fresh, empty temporary folder (never a real split state), and PAMWSL_TEST_RUN
#     is unset.
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=${1:-python3}
SHIM=$(mktemp -d)
SPLIT=$(mktemp -d)
trap 'rm -rf "$SHIM" "$SPLIT"' EXIT
cat > "$SHIM/sitecustomize.py" <<'EOF'
import socket
socket.gethostname = lambda: "testhost"
EOF
export AUDIT_SPLIT_DIR="$SPLIT"
export PYTHONPATH="$SHIM:$ROOT:$ROOT/audit"
export PYTHONDONTWRITEBYTECODE=1
unset PAMWSL_PROFILE PAMWSL_HOST_KIND PAMWSL_TEST_RUN AUDIT_ROOT
cd "$ROOT"
rc_all=0
for t in audit/test_*.py experiments/dev_rev/test_*.py; do
  t0=$(date +%s)
  echo "===== $t"
  "$PY" "$t"
  rc=$?
  echo "===== $t: rc=$rc in $(( $(date +%s) - t0 ))s"
  [ $rc -ne 0 ] && rc_all=1
done
[ $rc_all -eq 0 ] && echo "ALL TEST FILES PASSED" || echo "SOME TEST FILES FAILED"
exit $rc_all
