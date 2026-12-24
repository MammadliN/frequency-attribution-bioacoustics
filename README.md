# What Does a Frequency Attribution Explain? Matching Explanations to Interventions in Bioacoustics

Code for the paper of the same title.

Frequency attributions score how much each band of a recording contributes to the output of a classifier. This repository
tests whether such a score agrees with what happens when the band is really removed. Frog-call classifiers are built on
BirdNET V2.4 and Perch 2.0 (frozen or fine-tuned), together with a CNN trained from scratch. The sound above 10 kHz of an
archive recording is inserted into field recordings, and random frequency masks, Shapley values and gradient methods are
compared with the removal of the same band from the same inputs.

Authors: Novruz Mammadli ([ORCID 0000-0003-2886-0080](https://orcid.org/0000-0003-2886-0080)),
Thiago S. Gouvêa ([ORCID 0000-0002-0727-5838](https://orcid.org/0000-0002-0727-5838)),
Daniel Sonntag ([ORCID 0000-0002-8857-8709](https://orcid.org/0000-0002-8857-8709)).
German Research Center for Artificial Intelligence (DFKI), Oldenburg, and University of Oldenburg, Germany.

## Where to find what

| Question | File |
|---|---|
| Which script makes Table 4 or Fig. 3? | [`paper/analysis/README.md`](paper/analysis/README.md) |
| How do I rerun everything, in which order? | [`docs/REPRODUCE.md`](docs/REPRODUCE.md) |
| What do short names such as `bm10`, `A-dev` or `H07` mean? | [`docs/STAGES.md`](docs/STAGES.md) |
| How do I redraw the figures without any audio? | [below](#redraw-the-figures) |

| Folder | Contents |
|---|---|
| `paper/` | analyses, figures and the small result tables behind the figures |
| `experiments/dev_rev/` | fine-tuned Perch 2.0, the CNN, and the attribution methods on the development recordings |
| `experiments/dev_band/` | band removal and transplants on the development recordings; Integrated Gradients of Perch 2.0 |
| `experiments/dev_used/` | embeddings and linear classifiers of the frozen encoders |
| `experiments/native_input/` | Flax version of Perch 2.0 and the CNN architecture |
| `audit/` | held-out evaluation (`heldout_run.py`), statistics (`stats.py`), split membership (`splits.py`), tests |
| `pamwsl/` | library: audio loading, BirdNET and Perch 2.0 embedders, classifiers, metrics, paths |
| `configs/` | paths, species list, example environment, parameters of the held-out evaluation |
| `slurm/`, `toaster/` | launchers for a Slurm cluster and for a GPU server without a scheduler |
| `requirements/` | Python environments |

## Data

- **AnuraSet** (field recordings, public): Cañas et al. 2023, *Scientific Data*,
  [doi:10.1038/s41597-023-02666-2](https://doi.org/10.1038/s41597-023-02666-2); data
  [doi:10.5281/zenodo.8056090](https://doi.org/10.5281/zenodo.8056090).
- **FNJV** (Fonoteca Neotropical Jacques Vielliard, archive recordings): not redistributable; access is granted by the
  archive on request.
- **Encoders**: BirdNET V2.4 and Perch 2.0 come from their official sources (`configs/paths.yaml`).

No audio, embeddings or model weights are part of this repository. `paper/figures/data/` holds the values behind the
figures without archive file names. The table that assigns the recordists to groups
(`experiments/dev_rev/recordist_groups.csv`) is derived from their names and is available from the corresponding author of
the paper on request.

## Quick start

Python 3.12 on Linux. The tests run on synthetic data in about a minute on a CPU:

```
python -m venv env && . env/bin/activate
pip install -r requirements/pamwsl_cpu.txt
bash tests/run_all_tests.sh python
```

### Redraw the figures

```
pip install -r requirements/figures.txt
python paper/figures/make_figures.py --out figures_out
```

This draws every figure except Fig. 1, which shows spectrograms with the high band of an archive recording
(`docs/REPRODUCE.md`, step 6).

### Rerun the study

With the recordings and the encoders in place, follow [`docs/REPRODUCE.md`](docs/REPRODUCE.md).

## Licence and citation

MIT (`LICENSE`). Please cite the paper (`CITATION.cff`). The library folder `pamwsl/` and a part of the scripts in
`experiments/` are shared with the code of the manuscript *A Familiar Shortcut? High-Frequency Cues in Anuran Call
Classification*.
