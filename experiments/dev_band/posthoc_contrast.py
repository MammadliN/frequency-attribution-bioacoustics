#!/usr/bin/env python
"""Head-learned band use as a contrast
between heads trained WITH the band (`full`; positive control `plant_m20`) and heads trained WITHOUT it (`bm10`),
on the same variants, recordings and donors (paired bootstrap over recordings, seeds averaged).

Why: transplanted H content also moves the `bm10` heads (never trained on H) and
that species tracking occurs for them too, i.e. part of every single-head effect is the encoder carrying species
information in H, which any head reads. The question "did training with the band make the head use it?" is the
difference full - bm10.

  python experiments/dev_band/posthoc_contrast.py --encoder birdnet
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import analysis as A  # noqa: E402
import run_band as R  # noqa: E402


class Diff(A.Data):
    """Data whose z(var, arm, ...) for arm 'X-minus-bm10' returns z_X - z_bm10 (same seed index)."""

    def z(self, var, arm, loss, ck):
        if arm.endswith("-minus-bm10"):
            a = arm[: -len("-minus-bm10")]
            return super().z(var, a, loss, ck) - super().z(var, "bm10", loss, ck)
        return super().z(var, arm, loss, ck)

    def groups(self):
        return [(f"{a}-minus-bm10", loss, "best_micro") for a in ("full", self.ctx.cfg["pc_heads"])
                for loss in self.ctx.cfg["losses"]]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    a = ap.parse_args()
    ctx = R.Ctx(argparse.Namespace(encoder=a.encoder, config=a.config))
    D = Diff(ctx)
    out = ctx.root / "analysis" / "posthoc"
    out.mkdir(parents=True, exist_ok=True)
    tr = A.tracking(D)
    tr.to_csv(out / "tracking_minus_bm10.csv", index=False)
    de = A.deletion(D)
    de.to_csv(out / "deletion_minus_bm10.csv", index=False)
    K = len(ctx.cfg["edges_hz"])
    rows = []
    for recip in ("clean", "cue"):
        for arm, loss, ck in D.groups():
            V = np.stack([D.z(f"{recip}_shap_{m:02d}", arm, loss, ck) for m in range(2 ** K)])
            phi = A.B.shapley_from_table(V).mean(2)
            rows += A.species_rows(D, phi[-1], {"recip": recip, "band": "H", "arm": arm, "loss": loss, "ck": ck})
    pd.DataFrame(rows).to_csv(out / "shapley_H_minus_bm10.csv", index=False)
    ctx.log("POSTHOC full/plant - bm10 contrasts written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
