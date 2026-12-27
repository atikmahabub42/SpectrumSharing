#!/usr/bin/env python3
"""
make_synthetic_session.py -- tiny SYNTHETIC stand-in for the PSD tier of the Fireworks dataset
===============================================================================================
Writes a session folder in the layout of the IEEE DataPort release:
  session_meta.json, sweeps_synth0_000000.csv, psd_synth0_000000.f16   (1024 float16 bins per dwell)
Seven bands with the tile plan and revisit pattern of the real campaign. Occupancy is a two-state Markov chain
per sub-channel (with a rise of the occupancy in U-NII-3, as in the real record); occupied sub-channels carry
6.5-25 dB of excess power in Gaussian noise. The file exists only to smoke-test the code: its numbers say
NOTHING about the real data. Never report results obtained from it.

usage:  python tests/make_synthetic_session.py [OUT_DIR] [--seed 7]
"""
import argparse
import csv
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("out", nargs="?", default=os.path.join("data", "synthetic_session"))
ap.add_argument("--seed", type=int, default=7)
a = ap.parse_args()
rng = np.random.default_rng(a.seed)
os.makedirs(a.out, exist_ok=True)

FS, NBIN, C, GAIN = 25e6, 1024, 32, 60.0
T0, STEP, SWEEPS = 1786067210.0, 15.9, 171
# band: (f_lo, f_hi, tiles, visited every n sweeps, occupancy at the start, occupancy at the end)
BANDS = {"ISM_2400": (2400e6, 2483.5e6, 5, 1, 0.40, 0.55), "UNII_1": (5150e6, 5250e6, 5, 1, 0.05, 0.05),
         "UNII_2A_DFS": (5250e6, 5350e6, 5, 2, 0.003, 0.003), "UNII_2C_DFS": (5470e6, 5725e6, 13, 4, 0.03, 0.05),
         "UNII_3_5800": (5725e6, 5850e6, 7, 1, 0.10, 0.55), "UNII_4_ITS": (5850e6, 5925e6, 4, 4, 0.02, 0.10),
         "UNII_5_6E_EDGE": (5925e6, 5995e6, 4, 2, 0.003, 0.003)}


def occupancy(T, p0, p1, stay=0.8):
    """Two-state Markov chain per sub-channel; the stationary occupancy moves from p0 to p1 over the record."""
    off = rng.normal(0, 0.7, C)
    on = np.zeros((T, C), bool); s = rng.random(C) < p0
    for k in range(T):
        p = p0 + (p1 - p0) * k / max(T - 1, 1)
        pi = 1 / (1 + np.exp(-(np.log(p / (1 - p)) + off)))
        u = rng.random(C)
        s = np.where(s, u < stay + (1 - stay) * pi, u < (1 - stay) * pi)
        on[k] = s
    return on


rows, psd, sw_of_band = [], [], {}
for b, (lo, hi, nt, every, p0, p1) in BANDS.items():
    sweeps = np.arange(0, SWEEPS, every); on = occupancy(len(sweeps), p0, p1)
    snr = rng.uniform(6.5, 25.0, (len(sweeps), C)); edges = np.linspace(lo, hi, C + 1)
    width = (hi - lo) / nt
    for i, s in enumerate(sweeps):
        for t in range(nt):
            f_lo, f_hi = lo + t * width, lo + (t + 1) * width; ctr = (f_lo + f_hi) / 2
            utc = T0 + s * STEP + (list(BANDS).index(b) * 7 + t) * 0.35
            bf = ctr + (np.arange(NBIN) - NBIN / 2) * FS / NBIN
            c = np.clip(np.searchsorted(edges, bf, "right") - 1, 0, C - 1)
            p = -60.0 + rng.normal(0, 1.0, NBIN)
            inside = (bf >= lo) & (bf <= hi)
            p = np.where(inside & on[i, c], 10 * np.log10(10 ** (p / 10) + 10 ** ((-60.0 + snr[i, c]) / 10)), p)
            rows.append({"sweep": int(s), "tile_idx": t, "utc_start": f"{utc:.6f}", "utc_end": f"{utc + 0.3:.6f}", "band_name": b,
                         "tile_name": f"{b}_t{t:02d}", "center_hz": ctr, "f_lo_hz": f_lo, "f_hi_hz": f_hi, "samp_rate_hz": FS,
                         "gain_db": GAIN, "duty_cycle": float(on[i].mean()), "n_bursts": int(on[i].sum()), "psd_row": len(psd), "simulated": 0})
            psd.append(p.astype(np.float16))

rows.sort(key=lambda r: float(r["utc_start"]))
order = [r["psd_row"] for r in rows]
for k, r in enumerate(rows):
    r["psd_row"] = k
np.stack([psd[i] for i in order]).tofile(os.path.join(a.out, "psd_synth0_000000.f16"))
with open(os.path.join(a.out, "sweeps_synth0_000000.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
json.dump({"config": {"psd_nfft": 2048, "psd_bins": NBIN, "max_samp_rate": FS}, "synthetic": True},
          open(os.path.join(a.out, "session_meta.json"), "w"), indent=1)
print(f"synthetic session written to {a.out}: {len(rows)} dwells")
