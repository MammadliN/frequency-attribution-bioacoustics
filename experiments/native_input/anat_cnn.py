"""CNN architecture used from scratch in cnn_rev.py.

log-mel (torchaudio MelSpectrogram 32 kHz, n_fft 1024, hop 320, 128 mel, 20-16000 Hz, power 2),
log(clamp 1e-6) / 10, bilinear resize to 224 x 448, repeated to 3 channels, torchvision efficientnet_b0 /
resnet152 (classifier / fc = identity), head H0-H3 (Linear, LayerNorm, GELU, Dropout). Native 5-s input, no padding.
"""

from __future__ import annotations

SR = 32000
HEADS = ("H0", "H1", "H2", "H3")


def build(name: str, head: str):
    import torch
    import torchaudio
    import torchvision.models as tv
    from torch import nn

    class Local(nn.Module):
        def __init__(self):
            super().__init__()
            self.mel = torchaudio.transforms.MelSpectrogram(sample_rate=SR, n_fft=1024, hop_length=320, n_mels=128,
                                                            f_min=20, f_max=16000, power=2)
            self.backbone = getattr(tv, name)(weights=None)
            if name == "resnet152":
                self.backbone.fc = nn.Identity()
            else:
                self.backbone.classifier = nn.Identity()

        def forward(self, x):
            x = torch.log(self.mel(x).clamp_min(1e-6)) / 10
            x = nn.functional.interpolate(x[:, None], size=(224, 448), mode="bilinear", align_corners=False).repeat(1, 3, 1, 1)
            return self.backbone(x)

    class Head(nn.Sequential):
        def __init__(self, dim):
            widths, layers = [512, 256, 128][:HEADS.index(head)], []
            for w in widths:
                layers += [nn.Linear(dim, w), nn.LayerNorm(w), nn.GELU(), nn.Dropout(0.3)]
                dim = w
            super().__init__(*layers, nn.Linear(dim, 42))

    class Pipe(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = Local()
            self.head = Head(2048 if name == "resnet152" else 1280)

        def forward(self, x):
            return self.head(self.encoder(x))

    return Pipe()
