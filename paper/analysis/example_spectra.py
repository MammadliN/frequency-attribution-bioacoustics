"""Export log spectrograms of a few held-out transplants (recipient, donor, modified input) for the design figure."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import numpy as np
import tp_common as X
SR = 48000
out = X.OUT / "example_spectra"; out.mkdir(parents=True, exist_ok=True)
X.heldout_access()
don = X.donors("heldout", [0, 1, 2, 3, 4])
rows = don[don.donor_species.isin(["DENMIN", "DENNAN", "BOAFAB", "LEPLAT"])].copy()
rng = np.random.default_rng(1)
rows = rows.iloc[rng.permutation(len(rows))]
def spec(x):
    n, h = 1024, 256
    w = np.hanning(n)
    f = np.lib.stride_tricks.sliding_window_view(x, n)[::h] * w
    return (20 * np.log10(np.abs(np.fft.rfft(f, axis=1)) / w.sum() * 2 + 1e-9)).T.astype(np.float32)
meta, k = [], 0
for r in rows.itertuples():
    if k >= 14: break
    d = X.mono(r.donor_path, r.donor_key, SR)
    if len(d) < 20 * SR: continue
    x = X.mono(X.audio_path(r.key), r.key, SR)
    tp = X.transplant(x, d, SR)
    y = tp["tp"]
    n = min(len(x), len(y)); dd = np.resize(d[: 60 * SR], n)
    # 6 s excerpt with the strongest donor energy above 10 kHz
    F = spec(dd); f = np.fft.rfftfreq(1024, 1 / SR); e = (10 ** (F[(f > 10500) & (f < 16000)] / 10)).sum(0)
    L = int(6 * SR / 256); c = np.convolve(e, np.ones(L), "valid"); s = int(c.argmax()) * 256
    a, b = s, s + 6 * SR
    if b > n: a, b = n - 6 * SR, n
    np.savez_compressed(out / f"ex{k:02d}.npz", rec=spec(x[a:b]), don=spec(dd[a:b]), mod=spec(y[a:b]), f=f)
    meta.append(dict(ex=k, key=r.key, donor_key=r.donor_key, donor_species=r.donor_species, start_s=a / SR, gain=float(tp["gain"]), rho_d=float(tp["rho_d"])))
    k += 1
json.dump(meta, open(out / "meta.json", "w"), indent=1); print(meta)
