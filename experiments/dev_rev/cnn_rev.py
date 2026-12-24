#!/usr/bin/env python
"""Development study: spectrogram CNN trained FROM SCRATCH on FNJV training audio.

    python experiments/dev_rev/cnn_rev.py --stages TRAIN,SCORE --family cnn     (GPU, env x2_torch)
    python experiments/dev_rev/cnn_rev.py --stages ANALYZE --family cnn         (CPU)
    (PREP / VARIANTS / PARITY are the same stages as in ft_rev.py and may be run from either script.)

Model: native_input/anat_cnn.build("efficientnet_b0", "H0") unchanged (imported): torchaudio MelSpectrogram at 32 kHz,
n_fft 1024, hop 320, 128 mel bands 20-16,000 Hz (HTK mel, power 2), log(clamp 1e-6) / 10, bilinear resize to
224 x 448, 3 channels, torchvision EfficientNet-B0 with random initialisation (weights=None); its 42-class head is
replaced by one linear layer 1280 -> 15 (instance logits), then lin pooling over the native 5-s windows.
Input: the same 32 kHz native 5-s windows as Perch, so the network sees up to 16 kHz (18 of the 128 mel
bands lie above 10 kHz; computed in selfcheck_ft.py). Mel, not linear: the anat_cnn front end and Perch's
front end are both mel, so the CNN differs from Perch in training (from scratch), not in the input representation.
Recipe: config_ft.yaml `recipe.cnn`. Everything else: ft_common.py.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, Mapping

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ft_common as F  # noqa: E402

CNN_FAMILIES = ("cnn",)
BACKBONE = "efficientnet_b0"


def build_cnn(n_classes: int):
    """anat_cnn pipeline (front end + EfficientNet-B0, random init) with a linear 1280 -> n_classes head."""
    from torch import nn

    import anat_cnn as K

    m = K.build(BACKBONE, "H0")
    m.head = nn.Linear(1280, n_classes)
    return m


def make_engine(ctx: "F.FTContext", family: str, fam: Mapping[str, Any], seed: int, device=None):
    import torch

    if family not in CNN_FAMILIES:
        raise SystemExit(f"cnn_rev.py trains {CNN_FAMILIES}, not {family}")
    torch.manual_seed(F.derive_seed(int(ctx.cfg["seed_base"]), "init", seed))
    m = build_cnn(ctx.C)
    return F.TorchMILEngine(m, m.encoder.parameters(), m.head.parameters(), fam["recipe"], family, device=device)


def cnn_handle(ckpt: Path, meta: Mapping[str, Any]) -> Dict[str, Any]:
    """The load_handle() of a CNN checkpoint (see ft_common.load_handle)."""
    import torch

    dev = os.environ.get("REFFT_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    m = build_cnn(int(meta["n_classes"]))
    m.load_state_dict(torch.load(Path(ckpt) / meta["weights"], map_location="cpu", weights_only=True), strict=True)
    m = m.to(dev).eval()
    bs = int(meta.get("recipe", {}).get("score_batch", 128))

    def score_fn(x):
        x = np.ascontiguousarray(x, np.float32)
        out = []
        with torch.no_grad():
            for i in range(0, len(x), bs):
                out.append(m(torch.from_numpy(x[i:i + bs]).to(dev)).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, int(meta["n_classes"])), np.float32)

    def frontend(x):
        """log-mel / 10 [B, 128, frames] (before the resize), as torch tensor on the model device."""
        xt = torch.as_tensor(np.ascontiguousarray(x, np.float32), device=dev)
        return torch.log(m.encoder.mel(xt).clamp_min(1e-6)) / 10

    def score_from_frontend(S):
        """differentiable: S [B, 128, frames] (torch) -> instance logits [B, 15] (the rest of Local.forward)."""
        z = torch.nn.functional.interpolate(S[:, None], size=(224, 448), mode="bilinear",
                                            align_corners=False).repeat(1, 3, 1, 1)
        return m.head(m.encoder.backbone(z))

    return {"score_fn": score_fn, "sr": F.SR, "window_samples": F.WIN, "species": meta.get("species"),
            "meta": dict(meta), "framework": "torch", "module": m, "frontend": frontend,
            "score_from_frontend": score_from_frontend, "device": dev}


def main(argv=None) -> int:
    return F.driver(argv, CNN_FAMILIES, make_engine, lambda d: F.load_model(d)[0], __doc__)


if __name__ == "__main__":
    sys.exit(main())
