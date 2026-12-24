# Script behind every table and figure

"S" numbers refer to Online Resource 1. Scripts without a folder are in this folder; `dev_*` are in `experiments/`. `H01`
to `H09` are the stages of `audit/heldout_run.py`; other short names are explained in
[`docs/STAGES.md`](../../docs/STAGES.md).

## Main text

| Item | Script | Output |
|---|---|---|
| Fig. 1 | `example_spectra.py`, `paper/figures/make_figures.py concept` | `example_spectra/ex00.npz`; the masks are drawn for illustration |
| Table 1 | H01, H06, H09 | `heldout/<encoder>/inputs/injection_h5.csv` |
| Table 2 | selection rule of Table S25 applied to Tables S6-S11 | |
| Fig. 2 | `masking.py --set adev --stage ANALYZE` | `masking/results_<model>.csv` |
| Table 3 | `replacement_context.py` | `fill_contrasts.csv`, `context_split.csv` |
| Fig. 3, Table 4 | `masking.py --set heldout`, `agreement_tables.py` | `agreement_tables/s2_*.csv` |
| Fig. 4a | `split_half.py` | `split_half/split_half_vs_half.csv`, `split_half_vs_direct.csv` |
| Fig. 4b | `masking_folds.py`, `masking_folds_analyze.py` | `masking_folds/stats_<encoder>.csv` |
| Fig. 5 | `band_combinations.py`, `band_combinations_analyze.py`, `shapley_summary.py` | `band_combinations/shapley_contexts.csv` |
| Table 5 | `gradients.py`, `gradients_analyze.py` | `gradients/` |

## Online Resource 1

| Item | Script |
|---|---|
| Table S3 | `dev_band/analysis.py`, `dev_band/posthoc_contrast.py` |
| Table S4 | H01, H06, H09 |
| Table S5 | `dev_rev/ft_rev.py`, `dev_rev/cnn_rev.py` (`ANALYZE`), `dev_rev/ft_atest.py`, H07 |
| Tables S6, S7 | `dev_band/run_band.py`, `dev_band/analysis.py`; recordings without target species: `dev_band/confirm_transplant.py` |
| Tables S8, S9, S13 | `dev_rev/freq_xai.py`; Integrated Gradients of Perch 2.0: `dev_band/ig_flax.py`, `dev_rev/dose_xai.py` |
| Tables S10-S12 | `dev_rev/dose_xai.py` |
| Table S14 | `replacement_context.py` |
| Tables S15, S16 | `masking.py --set adev` |
| Tables S17-S20, Fig. S1 | `agreement_tables.py` |
| Table S21 | `masking_noclip.py`, `masking_noclip_analyze.py` |
| Tables S22-S24 | `split_half.py` |
| Tables S26-S28 | `band_combinations_analyze.py`, `shapley_summary.py`, `context_export.py`, `context_size_analyze.py` |
| Tables S29, S30 | `gradients_analyze.py` |
| Tables S31, S32 | `within_species.py` |
| Table S33 | `masking_folds.py`, `masking_folds_analyze.py`; classifiers: `dev_rev/heads_rev.py` |

Tables S1, S2 and S25 list recording counts, settings and the selection rule of Table 2. Table 6 of the article sorts
questions by the comparison that answers them and contains no results.

## Commands

Run them from the root of the repository, after steps 1 to 5 of [`docs/REPRODUCE.md`](../../docs/REPRODUCE.md). All
outputs go to `$AUDIT_PAPER_OUT`. `E` = `birdnet`, `perch2n`; `T` = `perch_ft_partial`, `perch_ft_full` (GPU, environment
`anat_jax`); `M` = all four; `perch2n` needs a GPU in the first block.

**Random masks and direct removal** (`--set adev` for the development recordings, `--set heldout` for the held-out ones):
```
python paper/analysis/masking.py --stage EMB --set heldout --model E --shard 0 --nshards 1 --workers 8
python paper/analysis/masking.py --stage FN --set heldout --model T
python paper/analysis/masking.py --stage ANALYZE --set heldout
python paper/analysis/masking.py --stage EMB --set adev --model E --shard 0 --nshards 1 --workers 8
python paper/analysis/masking.py --stage FN --set adev --model T
python paper/analysis/masking.py --stage ANALYZE --set adev
python paper/analysis/agreement_tables.py
python paper/analysis/split_half.py
```

**BirdNET scores without clipping.**
```
python paper/analysis/masking_noclip.py --set heldout --workers 8
python paper/analysis/masking_noclip_analyze.py
```

**All combinations of the lower bands, and masks grouped by the number of bands they keep.** The last three commands of
the block also run with `birdnet_noclip` in place of `M`:
```
python paper/analysis/band_combinations.py --model M
python paper/analysis/band_combinations_analyze.py M
python paper/analysis/context_export.py M
python paper/analysis/context_size_analyze.py M
python paper/analysis/shapley_summary.py
```
`shapley_summary.py` runs once, after all models.

**Gradients** (environment `anat_jax`; not available for BirdNET), **agreement within species, and replacement:**
```
python paper/analysis/gradients.py --model perch2n                                  # also perch_ft_partial, perch_ft_full
python paper/analysis/gradients_analyze.py perch2n                                  # also perch_ft_partial, perch_ft_full
python paper/analysis/within_species.py birdnet,perch2n,perch_ft_partial,perch_ft_full
python paper/analysis/replacement_context.py embed fills context --workers 8
```

**Donors withheld from training** (after the fold classifiers of step 1 of `docs/REPRODUCE.md` and the blocks above):
```
python paper/analysis/masking_folds.py --stage HEADS --model E
python paper/analysis/masking_folds.py --stage EMB --model E --shard 0 --nshards 1 --workers 8
python paper/analysis/masking_folds_analyze.py --model E
```

Random seeds are fixed in the scripts (20261121 for bootstrap and masks, 20261222 for the primary split of the masks).
