# Names used in the code

**Recordings**

| Name | Recordings |
|---|---|
| FNJV | 732 archive recordings of 15 species; the only training data |
| A-dev | 446 AnuraSet recordings with target species, used for development; the attribution methods use a fixed subset of 100 |
| target-free (`confirm`, `tf437`) | 437 development recordings without target species |
| A-rep (`arep`) | 190 recordings of the AnuraSet training split, kept for the held-out evaluation |
| `test` | 320 recordings of the official AnuraSet test split with target species |
| `test_tf` | 218 recordings of the test split without target species; only listed, not scored |

The held-out evaluation pools A-rep and `test` (510 recordings, `pooled`); the masking analysis uses a fixed random subset
of 250 of them.

**Models**

| Name | Model |
|---|---|
| `birdnet`, `perch2n` | BirdNET V2.4 and Perch 2.0 (native 5-s input), frozen, with linear classifiers |
| `perch_partial` = `perch_ft_partial` | Perch 2.0 with the last two blocks fine-tuned |
| `perch_full` = `perch_ft_full` | Perch 2.0 with all encoder layers fine-tuned |
| `cnn` = `cnn_scratch` | EfficientNet-B0 trained from scratch |
| `birdnet_noclip` | BirdNET scores without clipping |

**Training conditions ("arms").** Ten seeds each.

| Name | Training audio |
|---|---|
| `full` | archive audio as it is ("unfiltered") |
| `bm10` | content above 10 kHz removed as in the AnuraSet snippets ("band-matched") |
| `plant_m10`, `plant_m20`, `plant_m30` | band-matched audio with an artificial cue at 11.5-14.5 kHz, at -10, -20 or -30 dB, in seven species |

U1 = the linear classifiers of BirdNET and Perch 2.0 (`experiments/dev_used`); U1n = the same with the native input of
Perch 2.0. `best_micro` and `last` name the training epoch: best micro-F1 on A-dev, or the last epoch.

`fold_<arm>_f<k>` = classifiers trained without recordist fold `k` (`experiments/dev_rev/heads_rev.py`). For a donor of
fold `k` they are the `withheld` classifiers, the other four are `seen`. `count` (`expmatch`) = the same with equal numbers
of training files per species in every fold.

**Bands.** `H` = 10 kHz up to the highest frequency of the encoder. `B1` to `B4` = 0-2, 2-4, 4-7 and 7-10 kHz. The random
masks use 32 bands of 0.5 kHz.

**Modified recordings.** `clean_shap_31` = the intact recording (all five bands present); the number is the sum of 1, 2, 4,
8 and 16 for the bands B1 to B4 and H that are kept. `clean_tp_fnjv_r0` = the recording with band H of an archive file of
donor round 0. `tp_pr` = the same with randomised phases, `fnjvplant` = the donor carries the artificial cue.

**Quantities.** `F` = importance of band H from the 500 random masks (FreqRISE regression). `A` = direct removal: score of
the intact input minus the score of the same input without band H. `igS`, `gxi` and `igR` = Integrated Gradients from
silence, gradient x input, and Integrated Gradients from the recording without H.

**Score rules.** K1 = probability clipped at 1e-6 and a pooling offset of 1e-8 (main analysis); K2 = no clipping; K4 =
neither clipping nor offset.

**Stages of the held-out evaluation** (`audit/heldout_run.py`)

| Stage | Content |
|---|---|
| H00 | recordings and donors |
| H01 | embeddings of the intact recordings and of the recordings with the artificial cue |
| H02 | embeddings of the recordings with an exchanged high band |
| H06 | scores of the linear classifiers |
| H07 | scores and statistics of the fine-tuned models and the CNN (`--step VARIANTS`, `SCORE`, `FROZEN`, `ANALYZE`) |
| H09 | response of the linear classifiers to the artificial cue |

The stage numbers are names and have gaps.
