# Reproducing the study

The commands below rerun the paper from the recordings to the figures, in order. Short names (`bm10`, `A-dev`, `H07`,
`E`) are explained in [`STAGES.md`](STAGES.md); the script behind each table and figure is listed in
[`paper/analysis/README.md`](../paper/analysis/README.md).

`E` stands for `birdnet` or `perch2n` (frozen encoders), `F` for `perch_partial` or `perch_full` (fine-tuned Perch 2.0):
run the command once for each. All outputs go to one folder, `$PAMWSL_RUNS_ROOT`, with one sub-folder per experiment
(`audit/roots.py`); embedding caches go to `$PAMWSL_DATA_ROOT/cache`. Every stage keeps its finished files, so an
interrupted command can simply be started again.

## 0 Setup

**Environments** (Python 3.12, `requirements/`):

| Name | Used for |
|---|---|
| `pamwsl_cpu` | BirdNET embeddings, linear classifiers, all statistics |
| `pamwsl_gpu` | embeddings of the frozen Perch 2.0; NVIDIA GPU with 32-bit float kernels, tested on A100, H100 and RTX A6000 |
| `anat_jax` | fine-tuning of Perch 2.0 and all gradients of Perch 2.0; NVIDIA GPU |
| `x2_torch` | the CNN trained from scratch; NVIDIA GPU |

**Folders.** Copy `configs/environment.example.sh`, fill in the paths and source it. Every key of `configs/paths.yaml`
can be set as `PAMWSL_<KEY_IN_UPPER_CASE>`. `python -m audit.roots show` prints the result. The three precision variables
of the example file are needed for every Perch 2.0 job: they switch off the reduced matrix precision (TensorFloat-32)
that recent GPUs use by default.

The configuration files know two kinds of machine: `PAMWSL_HOST_KIND=slurm` for everything except the CNN, and
`gpu_server` for the CNN. Both names only select paths; on a single machine use `slurm` and follow step 3 for the CNN.

**Data.**
1. AnuraSet and the FNJV recordings below the raw-audio keys of `configs/paths.yaml`.
2. Label table, archive metadata and BirdNET model (the inputs are named in the header of the script):
   ```
   bash slurm/setup_data.sh
   ```
3. Perch 2.0 (Kaggle `google/bird-vocalization-classifier/tensorFlow2/perch_v2/2`) in `<data root>/models/perch_v2_2`.
4. Flax version of Perch 2.0: the code of [google-research/perch](https://github.com/google-research/perch), commit
   `268825b95907`, in the folder `perch_flax_root` of `configs/paths.yaml`, and the encoder weights exported from the
   model of point 3. The scripts compare the checksum of the exported file.
   ```
   python experiments/prepare/export_perch_encoder.py
   ```

**Split and parameters.** The first command writes the lists of development and test recordings; code of the development
steps refuses the test recordings. The last command must print `run parameters complete`.
```
python -m audit.splits build
python -m audit.splits status
python -m audit.stats check-params --params configs/test_run_params.md
```

**Check of the code.**
```
sha256sum -c audit/DEPLOY_LIST.sha256
bash tests/run_all_tests.sh python
```

**Running a command.** On a single machine, call the scripts with `python` as written. On a Slurm cluster, put the
launcher in front; it takes the resources from environment variables and starts the job again when it reaches its time
limit:
```
PAMWSL_JOB_NAME=h01_pe PAMWSL_ARRAY=0-1 PAMWSL_CPUS=8 PAMWSL_MEM=64G PAMWSL_TIME=06:00:00 \
  PAMWSL_GPU=1 PAMWSL_GRES=gpu:1 PAMWSL_ENV_NAME=pamwsl_gpu PAMWSL_REQUIREMENTS=$PWD/requirements/pamwsl_gpu.txt \
  bash slurm/run_cpu.sh audit/heldout_run.py --stage H01 --encoder perch2n --nshards 2
```
On a GPU server without a scheduler, build the environment once and use the other launcher. `audit/toaster_job.py` limits
the GPU memory of a job on a shared card:
```
PAMWSL_ENV_NAME=x2_torch PAMWSL_REQUIREMENTS=$PWD/requirements/x2_torch.txt bash toaster/env_build_toaster.sh
PAMWSL_JOB_NAME=cnn PAMWSL_GPU=1 PAMWSL_ENV_NAME=x2_torch PAMWSL_CPUS=8 bash toaster/run_toaster.sh audit/toaster_job.py \
  --torch-mem-gb 24 -- experiments/dev_rev/cnn_rev.py --stages TRAIN,SCORE --family cnn
```
`--shard i --nshards n` splits the recordings over `n` jobs; in a job array the shard is taken from the array index.

## 1 Frozen encoders on the development recordings

```
python experiments/dev_used/run.py --mode full --encoder E
python experiments/dev_band/run_band.py --encoder E --stages PLAN
python experiments/dev_band/run_band.py --encoder E --stages EMB --shard 0 --nshards 1
python experiments/dev_band/run_band.py --encoder E --stages SCORE
python experiments/dev_band/ig_flax.py --steps 64 --grid geom --out analysis_igg64                    # env anat_jax
python experiments/dev_band/run_band.py --encoder E --stages ANALYZE,CMAP
python experiments/dev_band/posthoc_contrast.py --encoder E
python experiments/dev_band/confirm_transplant.py --encoder E --stages PLAN
python experiments/dev_band/confirm_transplant.py --encoder E --stages EMB --shard 0 --nshards 1
python experiments/dev_band/confirm_transplant.py --encoder E --stages SCORE,ANALYZE
python experiments/dev_band/confirm_transplant.py --stages COMBINE
```
`ig_flax.py` takes `--nshards n` in a job array; `--merge` then joins the parts.

Classifiers that omit one of five recordist folds, and the same with equal numbers of training files per species. The
second set has its own runs root and reads everything else from the main one:
```
python experiments/dev_rev/heads_rev.py --encoder E --stages PRE,HEADS
AUDIT_ROOT=$PAMWSL_RUNS_ROOT AUDIT_SPLIT_DIR=$PAMWSL_RUNS_ROOT/split_state PAMWSL_RUNS_ROOT=$AUDIT_EXPMATCH_ROOT \
  python experiments/dev_rev/heads_rev.py --encoder E --config experiments/dev_rev/config_heads_expmatch.yaml \
  --stages PRE,HEADS
```
The recordists are grouped with `experiments/dev_rev/recordist_groups.csv`: name variants of one person are merged, and
joint recordings join the groups of their persons. The table is derived from the names of the recordists and is therefore
not part of this repository. The corresponding author of the paper provides it on request; the scripts check its SHA-256
(`fold.group_table_sha256` in `experiments/dev_rev/config_heads.yaml`).

## 2 Fine-tuned Perch 2.0

Three training conditions x ten seeds for each family:
```
python experiments/dev_rev/ft_rev.py --stages PREP,VARIANTS                                            # env anat_jax
python experiments/dev_rev/ft_rev.py --stages PARITY --embedder flax                                   # env anat_jax
python experiments/dev_rev/ft_rev.py --stages TRAIN,SCORE --family F                                   # env anat_jax
python experiments/dev_rev/ft_rev.py --stages ANALYZE --family F
python experiments/dev_rev/frozen_toaster_ft.py --stages FROZENREF
python experiments/dev_rev/frozen_toaster_ft.py --stages COMPARE --family F
```

## 3 CNN trained from scratch

With `PAMWSL_HOST_KIND=gpu_server` the scripts read the results of step 1 from `inputs/` below the runs root. Copy them
there, or link them when both use the same runs root:
```
mkdir -p $PAMWSL_RUNS_ROOT/inputs/ft_frozen_ref && cd $PAMWSL_RUNS_ROOT/inputs
ln -s ../dev_band ../dev_band_confirm ../dev_used .
ln -s $PAMWSL_DATA_ROOT/cache/audit_used/full audit_used_cache
ln -s ../../ft/frozen_ref/perch2n ft_frozen_ref/perch2n
```
Then, in the root of the repository:
```
export PAMWSL_HOST_KIND=gpu_server
python experiments/dev_rev/cnn_rev.py --stages PREP,VARIANTS --family cnn                              # env x2_torch
python experiments/dev_rev/cnn_rev.py --stages TRAIN,SCORE --family cnn                                # env x2_torch
python experiments/dev_rev/cnn_rev.py --stages ANALYZE --family cnn
python experiments/dev_rev/frozen_toaster_ft.py --stages COMPARE --family cnn
```
Keep this host kind for every later command with `cnn` or `cnn_scratch`, and `slurm` for all others.

## 4 Attribution methods on 100 development recordings

`M` = `birdnet`, `perch2n`, `perch_ft_partial`, `perch_ft_full` or `cnn_scratch`. The gradients of Perch 2.0 need the
environment `anat_jax`, the CNN needs `x2_torch`.
```
# random frequency masks and gradients
python experiments/dev_rev/freq_xai.py --model birdnet --stages PRE,EMB,SCORE,ANALYZE
python experiments/dev_rev/freq_xai.py --model perch2n --stages PRE,EMB,SCORE
python experiments/dev_rev/freq_xai.py --model perch2n --stages GRAD                                   # env anat_jax
python experiments/dev_rev/freq_xai.py --model perch2n --stages ANALYZE
python experiments/dev_rev/freq_xai.py --model perch_ft_partial --stages PRE,FN_RISE,GRAD,ANALYZE      # also perch_ft_full, cnn_scratch
# graded attenuation, replacement, Blur Integrated Gradients, finite differences
python experiments/dev_rev/dose_xai.py --model birdnet --stages PRE,DOSE,ANALYZE
python experiments/dev_rev/dose_xai.py --model perch2n --stages PRE,DOSE
python experiments/dev_rev/dose_xai.py --model perch2n --stages FDVAL,PGRAD                            # env anat_jax
python experiments/dev_rev/dose_xai.py --model perch2n --stages ANALYZE
python experiments/dev_rev/dose_xai.py --model perch_ft_partial --stages PRE,DOSE,BLUR,ANALYZE         # also perch_ft_full, cnn_scratch
```
`dose_xai.py` compares the checksums of the classifier files that `freq_xai.py --stages PRE` writes with
`config_dosexai.yaml` (`frozen.heads`). Enter the values of your own run there; training on other hardware can change the
last bits of the weights.

Transplants on the same 100 recordings:
```
python experiments/dev_rev/ft_atest.py --stages VARIANTS
python experiments/dev_rev/ft_atest.py --stages SCORE --family F                                       # env anat_jax
python experiments/dev_rev/ft_atest.py --stages ANALYZE --adev-source stored
python experiments/dev_rev/ft_atest.py --stages VARIANTS,SCORE --family cnn                            # env x2_torch
python experiments/dev_rev/ft_atest.py --stages ANALYZE --adev-source stored --family cnn
```

## 5 Held-out recordings

`audit/heldout_run.py` with the parameters of `configs/test_run_params.md`: 510 labelled recordings (190 kept from the
AnuraSet training split, 320 of the test split).
```
python audit/heldout_run.py --stage H00
python audit/heldout_run.py --stage H01 --encoder E
python audit/heldout_run.py --stage H02 --encoder perch2n
python audit/heldout_run.py --stage H06 --encoder E
python audit/heldout_run.py --stage H09 --encoder E
python audit/heldout_run.py --stage H07 --step VARIANTS
python audit/heldout_run.py --stage H07 --step SCORE --family F                                        # env anat_jax
python audit/heldout_run.py --stage H07 --step FROZEN
python audit/heldout_run.py --stage H07 --step ANALYZE --family perch_partial --family perch_full
python audit/heldout_run.py --stage H07 --step SCORE --family cnn                                      # env x2_torch
python audit/heldout_run.py --stage H07 --step ANALYZE --family cnn
```

| Stage | Where | CPUs / memory | Shards | After | Time |
|---|---|---|---|---|---|
| H00 | CPU | 4 / 32 GB | 1 | - | minutes |
| H01 `birdnet` | CPU | 24 / 96 GB | 2 | H00 | 0.1 h |
| H01, H02 `perch2n` | GPU | 8 / 64 GB | 2 | H00; H01 | 0.3 h, 1.5 h |
| H06 | CPU | 32 / 128 GB | 1 | H01, H02 | hours |
| H09 | CPU | 4 / 48 GB | 1 | H06 | < 0.5 h |
| H07 VARIANTS | CPU | 16 / 64 GB | 1 | H00 | 0.5 h, 82 GB of waveforms |
| H07 SCORE, Perch families | GPU | 16 / 96 GB | 1 each | VARIANTS | 6 h |
| H07 SCORE, CNN | GPU | 8 / 64 GB | 1 | VARIANTS | 0.6 h |
| H07 FROZEN, ANALYZE | CPU | 8 / 64 GB | 1 | H02; SCORE and FROZEN | < 0.5 h |

H00, H09 and H07 ANALYZE never overwrite their outputs: a stage whose outputs exist refuses to start. `--dry-run-adev`
runs the same stages on the development recordings (outputs in `heldout_dryrun_adev/`).

## 6 Analyses and figures of the paper

The commands are in [`paper/analysis/README.md`](../paper/analysis/README.md). Their outputs go to `$AUDIT_PAPER_OUT`.
Then:
```
python paper/figures/collect_data.py                      # writes the figure tables to $AUDIT_PAPER_OUT/figures/data
python paper/figures/make_figures.py --data $AUDIT_PAPER_OUT/figures/data --out figures_out
```
Fig. 1 needs the spectrograms of one modified recording, which `paper/analysis/example_spectra.py` exports.
`make_figures.py` without `--data` draws from the tables stored in `paper/figures/data/`.
