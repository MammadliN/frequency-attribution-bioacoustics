# Analyses and figures of the paper

| Folder | Contents |
|---|---|
| `analysis/` | the analyses; its [README](analysis/README.md) lists the script behind every table and figure |
| `figures/` | `make_figures.py` draws the figures, `collect_data.py` collects their tables, [`data/`](figures/data/README.md) holds the tables |
| `common/` | folders (`locations.py`) and shared loaders (`tp_common.py`) |

The scripts read the outputs of `audit/` and `experiments/` ([`docs/REPRODUCE.md`](../docs/REPRODUCE.md)), leave them
unchanged and write below `$AUDIT_PAPER_OUT` (`configs/environment.example.sh`, section "paper").
