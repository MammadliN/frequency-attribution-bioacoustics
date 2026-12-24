# Test-run parameters

Parameters read by the test-run stages (audit/heldout_run.py, audit/stats.py).

```audit-params
{
 "R": 5,
 "B": 2000,
 "boot_seed": 20261121,
 "donor_seed": "20261130-c15-heldout-donors",
 "encoders": ["birdnet", "perch2n"],
 "sets": ["arep", "test"],
 "n_expected": {"arep": 190, "test": 320, "test_tf": 218},
 "heads": {
  "u_arms": ["full", "bl22", "null", "bm10", "lp12", "lp14", "plant_m30", "plant_m20", "plant_m10"],
  "losses": ["bce", "asl"],
  "seeds": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
  "checkpoints": ["best_micro", "last"]
 },
 "h07": {
  "families": ["perch_partial", "perch_full", "cnn"],
  "seeds": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
  "checkpoints": ["best_micro", "last"],
  "primary_checkpoint": "best_micro",
  "frozen_seeds": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
  "reference_ck_frozen": "best_micro",
  "species_list": ["DENMIN", "BOARAN", "DENNAN", "LEPFUS", "PHYALB", "PHYCUV", "PHYNAT", "BOAFAB", "BOABIS", "LEPPOD",
                   "LEPLAT", "SPHSUR", "SCIPER", "PITAZU"],
  "planted_kept": ["DENNAN", "PHYALB", "PHYNAT", "BOABIS", "LEPPOD", "SPHSUR"],
  "min_donor_pairs": 20,
  "seed_boot_seed": "20261130-c15-heldout-seeds"
 }
}
```
