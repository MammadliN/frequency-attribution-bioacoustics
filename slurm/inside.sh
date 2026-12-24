#!/usr/bin/env bash
# Slurm cluster, container step: runs INSIDE the container started by slurm/run_cpu.sh (pyxis/enroot). Builds or
# activates the venv, sets a reproducible environment and execs the python entry point (so it receives USR1/TERM
# directly). On a GPU server without a scheduler use toaster/run_toaster.sh instead.
#   bash slurm/inside.sh audit/heldout_run.py --stage H00 --dry-run-adev
set -euo pipefail
CODE=${PAMWSL_CODE_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}
ENVS=${PAMWSL_ENVS_ROOT:?set PAMWSL_ENVS_ROOT (folder of the Python environments, see configs/environment.example.sh)}
ENV_NAME=${PAMWSL_ENV_NAME:-pamwsl_cpu}

# sbatch --export=ALL forwards the submitting shell; never inherit another env's packages.
# The NGC image puts its own torch/lib first on LD_LIBRARY_PATH, so the venv's torch _C would
# otherwise load the image's newer libtorch_python.so (ProcessGroup.Options AttributeError).
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV LD_LIBRARY_PATH LD_PRELOAD

bash "$CODE/slurm/env_build.sh"          # idempotent: returns at once when READY matches
# shellcheck disable=SC1090
source "$ENVS/$ENV_NAME/bin/activate"

export PAMWSL_CODE_ROOT="$CODE"
export PAMWSL_PROFILE=${PAMWSL_PROFILE:-pegasus}   # the Slurm-cluster profile of configs/paths.yaml
export PYTHONPATH="$CODE"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PYTHONUNBUFFERED=1
# One thread per process: parallelism comes from the process pools.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TF_CPP_MIN_LOG_LEVEL=2
# Float32 precision for Perch 2.0: PAMWSL_PERCH_FP32=1 (set for every job that computes or reads back a Perch 2.0
# number, CPU or GPU) = float32 everywhere: cuBLAS / cuDNN never use TensorFloat-32 (NVIDIA_TF32_OVERRIDE=0) and the
# JAX default matmul / conv precision is 'highest'. Without the flag nothing changes here (other job families, e.g.
# the torch CNN jobs, keep their behaviour); the Perch entry points (pamwsl/perch.py, ig_flax.py, anat_ft_perch.py,
# ft_rev.py) refuse to run without it.
case "${PAMWSL_PERCH_FP32:-}" in
  1) export NVIDIA_TF32_OVERRIDE=0 JAX_DEFAULT_MATMUL_PRECISION=highest ;;
  ""|0) ;;
  *) echo "inside: PAMWSL_PERCH_FP32 must be 0 or 1, got '${PAMWSL_PERCH_FP32}'" >&2; exit 2 ;;
esac
if [[ "${PAMWSL_GPU:-0}" == 1 ]]; then
  # Perch 2.0 extraction (env pamwsl_gpu): TF sees the job's GPU; several extract processes share it.
  # Deterministic XLA: deterministic ops and no Triton GEMM.
  export TF_FORCE_GPU_ALLOW_GROWTH=true TF_DETERMINISTIC_OPS=1
  export XLA_FLAGS="--xla_gpu_deterministic_ops=true --xla_gpu_enable_triton_gemm=false"
else
  # CPU-only code (TFLite without delegates, torch on CPU), like birdnet_analyzer.model did.
  export CUDA_VISIBLE_DEVICES=""
fi
export MPLBACKEND=Agg

echo "inside: $(hostname) python=$(command -v python) $(python -V 2>&1) code=$CODE"
cd "$CODE"
# Runs root and precision environment are checked before every job (audit/roots.py check-env).
python -m audit.roots check-env || { echo "inside: job refused by audit/roots.py check-env" >&2; exit 2; }
exec python -u "$@"
