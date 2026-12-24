# Tables behind the figures

`make_figures.py` reads these files. They hold only the rows and columns that the figures show and were written by
`collect_data.py`. All values are in logits.

| File | Figure | Contents |
|---|---|---|
| `dev_results_<model>.csv` | 2 | species tracking and mean response on the development inputs, by masking, removal and transplant |
| `units_<model>_<readout>.csv` | 3, S1 | masking and removal for each of the 500 held-out inputs (field recording, donor round, donor species) |
| `s2_F_A_by_model_rule.csv` | 3 | difference between masking and removal in species tracking |
| `s2_unit_agreement.csv` | 3, S1 | correlation between masking and removal over the 369 eligible inputs and median size of their difference |
| `split_half_vs_half.csv`, `split_half_vs_direct.csv` | 4a | correlation between the two halves of the masks, and of each half with removal |
| `withheld_<encoder>.csv` | 4b | the same correlations for classifiers that omit one archive fold, for donors seen in training and withheld |
| `shapley_contexts.csv` | 5 | correlation of removal with the effect of the high band when fewer lower bands are present |

Fig. 1 also needs `example_ex00.npz`, spectrograms with the high band of an archive recording, which are not part of the
repository (`paper/analysis/example_spectra.py`).
