# Example environment for running this code on your own machines. Copy, edit and `source` it.
# The paths in configs/paths.yaml are placeholders (/path/to/...); set the variables below, or edit
# configs/paths.yaml, to point to your storage.

# --- host kind and path profile (pamwsl/paths.py; configs/paths.yaml)
export PAMWSL_HOST_KIND=slurm               # slurm (Slurm cluster) | gpu_server (GPU server without a scheduler) | local
# export PAMWSL_PROFILE=pegasus             # or name the profile directly: pegasus (Slurm cluster) | toaster (GPU server) | local

# --- data and run roots (any key of configs/paths.yaml can be overridden as PAMWSL_<KEY_IN_UPPER_CASE>)
export PAMWSL_DATA_ROOT=/path/to/data       # caches, models (BirdNET V2.4 TFLite, Perch 2.0)
export PAMWSL_ENVS_ROOT=/path/to/envs       # Python environments built from requirements/
export PAMWSL_RUNS_ROOT=/path/to/runs       # outputs of every stage, one sub-folder per experiment (audit/roots.py)
# raw audio, read-only (keys of configs/paths.yaml):
#   export PAMWSL_ANURASET_RAW=/path/to/datasets/AnuraSet/raw_data      AnuraSet (public, DOI 10.5281/zenodo.8056090)
#   export PAMWSL_FNJV_578_AUDIO=/path/to/datasets/FNJV/578             FNJV archive recordings (not redistributable)
#   export PAMWSL_FNJV_458_AUDIO=/path/to/datasets/FNJV/458
# read-only datasets folder mounted into the container by slurm/run_cpu.sh (optional):
#   export PAMWSL_DATASETS_ROOT=/path/to/datasets

# --- finished runs that a stage reads (audit/roots.py), only if they are not below PAMWSL_RUNS_ROOT
# export AUDIT_ROOT=/path/to/runs

# --- split state (audit/splits.py): written by `python -m audit.splits build`
# Default: $PAMWSL_RUNS_ROOT/split_state. The test-run stages set PAMWSL_TEST_RUN=1 in their own process;
# never export PAMWSL_TEST_RUN in a shell.
# export AUDIT_SPLIT_DIR=/path/to/runs/split_state

# --- inputs of slurm/setup_data.sh (needed once)
# export PAMWSL_FNJV_578_METADATA_SRC=/path/to/fnjv578.csv      metadata tables of the two FNJV collections
# export PAMWSL_FNJV_458_METADATA_SRC=/path/to/fnjv458.csv
# export PAMWSL_ANURASET_SRC=/path/to/datasets/AnuraSet        with strong_labels/ and anuraset/metadata.csv
# export PAMWSL_BIRDNET_SRC=/path/to/BirdNET_GLOBAL_6K_V2.4_Model_FP32.tflite

# --- numerical precision of Perch 2.0 (audit/precision.py; required by the Perch entry points)
export PAMWSL_PERCH_FP32=1
export NVIDIA_TF32_OVERRIDE=0
export JAX_DEFAULT_MATMUL_PRECISION=highest

# --- Slurm launcher (slurm/run_cpu.sh)
# export PAMWSL_PARTITION=<comma list of partitions>
# export PAMWSL_EXCLUDE=<comma list of nodes to avoid>
# export PAMWSL_IMAGE=nvcr.io#nvidia/pytorch:25.06-py3
# --- GPU-server launcher (toaster/run_toaster.sh)
# export PAMWSL_GPU=1 PAMWSL_SHARE_GPU=0 PAMWSL_MAX_GPUS=2

# --- paper (paper/common/locations.py): analyses and figures of the paper
export AUDIT_PAPER_OUT=/path/to/runs/paper                       # everything the scripts in paper/ write
export AUDIT_EXPMATCH_ROOT=/path/to/runs_expmatch                 # fold classifiers with equal training counts (docs/REPRODUCE.md)
