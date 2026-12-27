#!/usr/bin/env python3
r"""
dyspan_forecasting.py -- STEP 1 of 2: data, occupancy labels and occupancy forecasting (GEM) of
  "Forecast and Share: Lightweight Occupancy Prediction and Adaptive Spectrum Sharing on Real-World RF Measurements"
(no sensing stage, no federated learning). STEP 2 is dyspan_sharing.py.
==================================================================================================
DATA      PSD sweeps of the Fireworks dataset: session folder (sweeps_*.csv + psd_*.f16) or the exported .h5.
          Each band is divided into C = 32 contiguous, non-overlapping sub-channels of equal width.
          PSD bins (24.4 kHz) are averaged in the LINEAR domain inside a sub-channel, then converted to dB.
LABELS    s = PSD - L - N,  occupied if s > eta (6 dB).
          N  10th percentile per sub-channel over the TRAINING period only, then frozen.
          L  receiver noise level of the dwell (the gain of the previous tile was often still active);
             its gain table is estimated on the TRAINING period only as well.
          --labels defined switches L off (the literal definition s = PSD - N).
SPLIT     chronological per band: 65 / 15 / 20 % of the windows; W + H = 8 windows removed at each border.
4-FOLD    blocked cross-validation in addition: every quarter of the record is the test block once, the 15 % of the windows before
          it (cyclic) are the validation block, the rest is training, 8 windows removed at every border. N, L, the statistics,
          the learning rate and the stopping epoch are obtained again inside each fold; every fold has its own seeds. The
          reported value is the mean over folds x seeds. (A shuffled K-fold would leak: neighbouring windows share sweeps.
          Blocked folds also train on sweeps later than the test block, so the chronological split stays the causal test.)
MODELS    GEM and its ablations (best single expert, uniform mixture, static gate, no drift correction);
          N-HiTS, SpectrumFM, iTransformer, PatchTST, Bi-ConvLSTM, persistence, historical rate.
          All learned models: binary cross-entropy, AdamW, batch 32, learning rate and stopping by validation loss, 5 seeds.

USAGE     python dyspan_forecasting.py                        # everything; finished units are cached and resumed
          python dyspan_forecasting.py --stage data,verify    # stages: data | verify | forecast | cv | window | reduced | tables
          python dyspan_forecasting.py --data DIR_OR_H5 --out DIR --labels corrected|defined --device cpu|cuda
          python dyspan_forecasting.py --quick                # smoke test (few epochs and seeds), results in <out>_quick
OUTPUT    bands_overview.csv (all seven bands: why two are left out, occupancy train / test / change), subchannels.csv,
          forecast.csv, forecast_per_band.csv, gem_gate.csv (sigma(psi_b), mean expert weights), window_study.csv,
          cv_forecast.csv (every fold), cv_forecast_summary.csv (mean of the 4 folds), reduced_data.csv (every model; figures reduced_data.pdf and reduced_data_all_models.pdf), eta_forecast.csv, cost_forecast.csv, strength_percentiles.csv (received strength given occupancy), strength_persistence.csv and strength_prediction.csv (is the latest strength informative?), tables/*.tex, figures/*.pdf
          sharing_input_eta*.npz, sharing_input_fold*.npz  -> read by dyspan_sharing.py
"""
from __future__ import annotations
import argparse, copy, csv, glob, hashlib, json, math, os, sys, time
from typing import Dict
import numpy as np
try:
    import torch, torch.nn as nn, torch.nn.functional as F
except ImportError:
    sys.exit("PyTorch is required:  pip install torch")

HERE = os.path.dirname(os.path.abspath(__file__))
# where the dataset is looked for when --data is not given: $DYSPAN_DATA, then ./data/fireworks_rf_dataset, ./data, the current folder
DATA_CANDIDATES = [p for p in (os.environ.get("DYSPAN_DATA", ""), os.path.join(HERE, "data", "fireworks_rf_dataset"),
                               os.path.join(HERE, "data"), os.getcwd()) if p]
ALL_BANDS = ["ISM_2400", "UNII_1", "UNII_2A_DFS", "UNII_2C_DFS", "UNII_3_5800", "UNII_4_ITS", "UNII_5_6E_EDGE"]
NAME = {"ISM_2400": "2.4 GHz ISM", "UNII_1": "U-NII-1", "UNII_2A_DFS": "U-NII-2A", "UNII_2C_DFS": "U-NII-2C", "UNII_3_5800": "U-NII-3",
        "UNII_4_ITS": "U-NII-4", "UNII_5_6E_EDGE": "Lower 6 GHz"}
CONFIG: Dict = {
    "data": "", "out": os.path.join(HERE, "dyspan_forecasting_results"), "device": "auto", "seed": 20260807,
    # ---- data and labels
    "bands": ["ISM_2400", "UNII_1", "UNII_2A_DFS", "UNII_3_5800", "UNII_5_6E_EDGE"],     # candidates; U-NII-2C / U-NII-4: 43 sweeps only
    "labels": "corrected", "min_occ": 0.02,      # bands with less training occupancy carry no PU activity to forecast
    "C": 32, "W": 6, "H": 2, "noise_q": 0.10, "eta_db": 6.0, "val_frac": 0.15, "test_frac": 0.20, "max_gap": 3.0,
    # ---- forecasting
    "models": ["nhits", "spectrumfm", "itransformer", "patchtst", "biconvlstm", "gem"],
    "ablations": ["gem_nodrift", "gem_static"], "calibration_check": ["nhits", "spectrumfm"], "seeds": [0, 1, 2, 3, 4], "lrs": [3e-4, 1e-3, 3e-3],
    "epochs": 300, "patience": 30, "batch": 32, "wd": 1e-4, "d_model": 64, "dropout": 0.1, "fm_pretrain": 10,
    "m0": 2.0, "m1": 4.0, "boot": 2000,
    # training-data efficiency: contiguous block of 25 / 50 % of the training windows per band (100 % = full run); validation set unchanged
    "fractions": [0.25, 0.50], "reduced_models": ["gem", "nhits", "spectrumfm", "itransformer", "patchtst", "biconvlstm"], "reduced_ssl": False, "ssl_weight": 0.5,
    "window_sweep": [4, 6, 8, 10, 12], "horizon_sweep": [1, 2, 3, 4], "window_models": ["gem", "nhits"],
    "folds": 4, "cv_lr_seeds": [0, 1],                          # blocked K-fold; learning rate of a fold from its validation block (two seeds), then all seeds
    "eta_sweep": [3.0, 9.0], "sweep_seeds": [0, 1, 2],          # labels at other thresholds: GEM and N-HiTS retrained, exported for the sharing step
}
QUICK = {"epochs": 3, "patience": 2, "seeds": [0, 1], "lrs": [1e-3], "fractions": [0.5], "eta_sweep": [9.0], "sweep_seeds": [0], "boot": 50, "fm_pretrain": 1,
         "window_sweep": [4, 6], "horizon_sweep": [2, 3], "folds": 2, "cv_lr_seeds": [0]}
LABEL = {"nhits": "N-HiTS", "spectrumfm": "SpectrumFM", "itransformer": "iTransformer", "patchtst": "PatchTST",
         "biconvlstm": "Bi-ConvLSTM", "gem": "GEM", "gem_nodrift": "GEM w/o drift", "gem_static": "GEM, static weights",
         "persistence": "Persistence", "window_mean": "Window mean", "hist_rate": "Historical rate",
         "best_expert": "Best single expert", "uniform": "Uniform mixture"}
EXPERTS = ["persistence", "window mean", "EWMA", "neighborhood mean", "drift-corrected prior", "neighborhood prior",
           "load-scaled prior", "band load", "Markov"]
_LOG = None


def log(m=""):
    print(m, flush=True)
    if _LOG:
        _LOG.write(m + "\n"); _LOG.flush()


def seed_all(*parts) -> int:
    s = int(hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:8], 16) % (2 ** 31 - 1)
    np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
    return s


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)


# ==========================================================================
#                      DATA, LABELS, SPLIT  (Sec. III)
# ==========================================================================
def find_data(cfg):
    for p in ([cfg["data"]] if cfg["data"] else DATA_CANDIDATES):
        if os.path.isfile(p) and p.endswith(".h5"):
            return p
        if os.path.isdir(p):
            if glob.glob(os.path.join(p, "sweeps_*.csv")):
                return p
            h = sorted(glob.glob(os.path.join(p, "*.h5")))
            if h:
                return h[0]
    sys.exit("PSD data not found. Pass the session folder (sweeps_*.csv, psd_*.f16) or the .h5 with --data.")


def load_dwells(path):
    """One row per dwell (tile visit): band, sweep, time, tile limits and its Welch PSD."""
    if path.endswith(".h5"):
        import h5py
        with h5py.File(path, "r") as f:
            g = f["sweeps"]; n = g["sweep"].shape[0]
            num = lambda k: np.asarray(g[k][()], float)[:n]
            d = {"sweep": num("sweep"), "utc": num("utc_start"), "ctr": num("center_hz"), "rate": num("samp_rate_hz"),
                 "lo": num("f_lo_hz"), "hi": num("f_hi_hz"), "sim": num("simulated"), "duty": num("duty_cycle"), "bursts": num("n_bursts"), "gain": num("gain_db"),
                 "band": np.array([x.decode() if isinstance(x, bytes) else str(x) for x in g["band_name"][()]])[:n],
                 "row": np.asarray(f["psd"]["row_index"][()], int)[:n]}
            R = np.asarray(f["psd"]["psd_db"][()], np.float32)
    else:
        rows, R, off = [], [], 0
        for cp in sorted(glob.glob(os.path.join(path, "sweeps_*.csv"))):
            key = os.path.basename(cp)[7:-4]
            raw = np.fromfile(os.path.join(path, f"psd_{key}.f16"), np.float16).reshape(-1, 1024).astype(np.float32)
            with open(cp, newline="") as fh:
                for r in csv.DictReader(fh):
                    r["psd_row"] = int(float(r["psd_row"])) + off; rows.append(r)
            R.append(raw); off += len(raw)
        num = lambda k: np.array([float(r[k] or "nan") for r in rows])
        d = {"sweep": num("sweep"), "utc": num("utc_start"), "ctr": num("center_hz"), "rate": num("samp_rate_hz"),
             "lo": num("f_lo_hz"), "hi": num("f_hi_hz"), "sim": num("simulated"), "duty": num("duty_cycle"), "bursts": num("n_bursts"), "gain": num("gain_db"),
             "band": np.array([r["band_name"] for r in rows]), "row": np.array([r["psd_row"] for r in rows])}
        R = np.concatenate(R)
    if d.pop("sim").sum() > 0:
        sys.exit("simulated dwells in the data: refused")
    return d, R

def split_windows(t, cfg, fold=None):
    """Start indices of the train / val / test windows of one band (sweep times t) and the sweeps they cover.
    fold=None: chronological split; fold=k: blocked K-fold with the k-th part of the record as test block."""
    L = cfg["W"] + cfg["H"]; T = len(t); dt = np.diff(t); seg = np.r_[0, np.cumsum(dt > cfg["max_gap"] * np.median(dt))]
    st = np.arange(T - L + 1); st = st[seg[st] == seg[st + L - 1]]                # no window across a recording gap
    m = len(st); nte, nva = int(round(cfg["test_frac"] * m)), int(round(cfg["val_frac"] * m)); ntr = m - nte - nva - 2 * L
    if fold is None:
        ix = {"tr": st[:ntr], "va": st[ntr + L:ntr + L + nva], "te": st[ntr + nva + 2 * L:]}
    else:
        far = lambda a, b: a[np.abs(a[:, None] - b[None]).min(1) > L]                       # at least W + H windows away from b
        te = np.array_split(st, cfg["folds"])[fold]; i = int(np.searchsorted(st, te[0])); before = np.roll(st, -i)[::-1]          # windows before the test block, cyclic
        va = np.sort(before[np.abs(before[:, None] - te[None]).min(1) > L][:nva]); ix = {"tr": far(far(st, te), va), "va": va, "te": te}
    return ix, {k: np.unique((s[:, None] + np.arange(L)).ravel()) for k, s in ix.items()}, seg


def training_dwells(d, cfg, fold=None):
    """Dwells recorded in the training period of their own band."""
    tr = np.zeros(len(d["utc"]), bool)
    for b in np.unique(d["band"]):
        m = np.flatnonzero(d["band"] == b); sw, si = np.unique(d["sweep"][m], return_inverse=True)
        t = np.bincount(si, weights=d["utc"][m]) / np.bincount(si); o = np.argsort(t)
        tr[m] = np.isin(si, o[split_windows(t[o], cfg, fold)[1]["tr"]])
    return tr


def receiver_level(d, R, tr):
    """Noise level [dB] of every dwell. A dwell is recorded with the gain of its own tile, with the gain that
    was still active from the previous tile, or with both one after the other. Its noise level therefore lies
    between the levels of the two settings: the 5 % quietest PSD bins of the 25 MHz capture estimate it, and the
    estimate is limited to that interval, so a signal that fills the capture is not mistaken for noise.
    tr: dwells of the training period. The levels of the gain settings are estimated on these only and then kept."""
    o = np.argsort(d["utc"]); g = d["gain"]; gp = g.copy(); gp[o[1:]] = g[o[:-1]]
    q = np.array([np.quantile(R[i][24:-24], .05) for i in d["row"]]); tile = np.round(d["ctr"] / 1e3).astype(np.int64)
    cand = {}
    for t in np.unique(tile):
        for p in np.unique(gp[tile == t]):
            i = (tile == t) & (gp == p) & tr
            if i.sum() >= 10:                                                       # lower state of each (previous, own) gain pair
                a, b = sorted((float(p), float(g[i][0]))); lo = np.quantile(q[i], .1); cand.setdefault(a, []).append(lo)
                if b - a <= 1.1:
                    cand.setdefault(b, []).append(lo)
    k = sorted(x for x in cand if x >= 44); L = np.maximum.accumulate([np.median(cand[x]) for x in k])
    lev = np.empty(len(q))
    for t in np.unique(tile):
        i = np.flatnonzero(tile == t); own = np.quantile(q[i][tr[i]] if tr[i].any() else q[i], .1)      # low gains: converter noise, per tile (no training dwells: only in bands a fold does not use)
        f = lambda x: np.where(x >= 44, np.interp(x, k, L), own)
        a, b = f(np.minimum(g[i], gp[i])), f(np.maximum(g[i], gp[i])); lev[i] = np.clip(q[i], np.minimum(a, b), np.maximum(a, b))
    return lev, dict(zip(k, L)), gp


def band_psd(d, R, band, C):
    """-> P[T, C] in dB (linear mean of the PSD bins of a sub-channel), time[T], edges[C + 1].
    d["lev"]: receiver level of the dwell, subtracted (0 for the PSD as recorded)."""
    m = d["band"] == band
    x = {k: v[m] for k, v in d.items()}
    edges = np.linspace(x["lo"].min(), x["hi"].max(), C + 1)
    sw, si = np.unique(x["sweep"], return_inverse=True)
    P = np.full((len(sw), C), np.nan)
    t = np.bincount(si, weights=x["utc"]) / np.bincount(si)
    for i in range(len(si)):
        row = R[x["row"][i]] - x["lev"][i]
        bf = x["ctr"][i] + (np.arange(row.size) - row.size / 2) * x["rate"][i] / row.size
        k = (bf >= x["lo"][i]) & (bf <= x["hi"][i]) & np.isfinite(row)
        c = np.searchsorted(edges, bf[k], "right") - 1
        ok = (c >= 0) & (c < C)
        s = np.bincount(c[ok], weights=10 ** (row[k][ok].astype(float) / 10), minlength=C)
        n = np.bincount(c[ok], minlength=C)
        with np.errstate(divide="ignore", invalid="ignore"):
            P[si[i]] = np.fmax(P[si[i]], np.where(n > 0, 10 * np.log10(s / np.maximum(n, 1) + 1e-20), np.nan))
    for c in range(C):
        bad = ~np.isfinite(P[:, c])
        if bad.any():
            P[bad, c] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), P[~bad, c])
    o = np.argsort(t)
    return P[o].astype(np.float32), t[o], edges

_RAW: Dict = {}


def raw(cfg, fold=None):
    """Dwells, PSD rows, receiver levels (from the training part of the split or fold) and the sub-channel PSD of all bands (cached)."""
    src = (find_data(cfg), fold)
    if src not in _RAW:
        d, R = load_dwells(src[0]); d["train"] = training_dwells(d, cfg, fold); d["lev"], table, d["gain_prev"] = receiver_level(d, R, d["train"])
        _RAW[src] = {"d": d, "R": R, "table": table, "P": {m: {b: band_psd({**d, "lev": d["lev"] * (m == "corrected")}, R, b, cfg["C"]) for b in ALL_BANDS} for m in ("corrected", "defined")}}
    return _RAW[src]


def label(P, trs, cfg, eta):
    """Eq. (1)-(2). N is computed from the training sweeps trs only and is not updated afterwards."""
    N = np.quantile(P[trs], cfg["noise_q"], axis=0); E = (P - N).astype(np.float32)
    return N, E, (E > eta).astype(np.float32)


def windows(E, Y, ix, W, H, eta, si):
    w = {}
    for k, s in ix.items():
        i, o = s[:, None] + np.arange(W), s[:, None] + W + np.arange(H)
        w[k] = {"Xb": Y[i], "Xe": np.clip((E[i] - eta) / 10, -2, 4).astype(np.float32), "Y": Y[o], "Eo": E[o], "Ei": E[i], "start": s, "sid": np.full(len(s), si)}
    return w


def build_data(cfg, eta=None, labels=None, bands=None, fold=None):
    """bands=None: the bands used in the experiments (training occupancy of at least min_occ at eta_db)."""
    eta = cfg["eta_db"] if eta is None else eta; labels = labels or cfg["labels"]; D = {}
    for b in bands or cfg["bands"]:
        P, t, edges = raw(cfg, fold)["P"][labels][b]; ix, cov, seg = split_windows(t, cfg, fold); N, E, Y = label(P, cov["tr"], cfg, eta)
        if bands is None and (E[cov["tr"]] > cfg["eta_db"]).mean() < cfg["min_occ"]:      # no PU activity in this band
            continue
        D[b] = {"P": P, "t": t, "edges": edges, "N": N, "E": E, "Y": Y, "trs": cov["tr"], "vas": cov["va"], "tes": cov["te"], "seg": seg, "sid": len(D),
                "w": windows(E, Y, ix, cfg["W"], cfg["H"], eta, len(D))}
    return D


def sweep_stats(Y, idx):
    """Counts of Eq. (4) and of the transitions over the given sweeps (each sweep once)."""
    idx = np.sort(idx); y = Y[idx]
    a, b = y[:-1], y[1:]
    adj = (np.diff(idx) == 1)[:, None]
    return {"occ": y.sum(0), "cnt": np.full(y.shape[1], float(len(y))), "t01": ((1 - a) * b * adj).sum(0),
            "n0": ((1 - a) * adj).sum(0), "t10": (a * (1 - b) * adj).sum(0), "n1": (a * adj).sum(0)}

def stage_data(cfg, out):
    r0 = raw(cfg); dw = r0["d"]; use = build_data(cfg); clock = lambda u: time.strftime("%H:%M:%S", time.gmtime(u - 4 * 3600)); rows, sub = [], []      # EDT
    log(f"\n[data] {find_data(cfg)}\n  receiver noise level by gain setting, training period (dB): " + ", ".join(f"{k:g}: {v:.1f}" for k, v in r0["table"].items()))
    A = {lab: build_data(cfg, labels=lab, bands=ALL_BANDS) for lab in ("corrected", "defined")}
    log(f"  {'band':<16s}{'range (MHz)':<16s}{'tiles':>5s}{'sweeps':>7s}{'step s':>7s}  windows      occupancy train -> test (change)      as recorded, without L")
    for b, d in A["corrected"].items():
        q = A["defined"][b]; m = dw["band"] == b; tiles = np.unique(dw["ctr"][m]); f0, f1 = d["edges"][[0, -1]] / 1e6; bw = (f1 - f0) / cfg["C"]; st = d["w"]; E, Y = d["E"], d["Y"]
        n = [len(st[k]["start"]) for k in ("tr", "va", "te")]; o = lambda x, k: float(x["Y"][x[k]].mean()); ea = E[Y > .5]
        if b in use: why = "used"
        elif b not in cfg["bands"]: why = "too few observations"
        else: why = "training occupancy below 2 %"
        r = {"band": b, "status": why, "f_lo_MHz": f0, "f_hi_MHz": f1, "tiles": len(tiles), "tile_width_MHz": float(np.median((dw["hi"] - dw["lo"])[m])) / 1e6, "swept_share_of_band": len(tiles) * float(np.median((dw["hi"] - dw["lo"])[m])) / 1e6 / (f1 - f0),
             "sweeps": len(d["t"]), "median_revisit_s": float(np.median(np.diff(d["t"]))), "windows_train": n[0], "windows_val": n[1], "windows_test": n[2],
             "subchannel_width_MHz": bw, "psd_bins_per_subchannel": bw * 1e6 / (25e6 / 1024), "train_from": clock(d["t"][d["trs"][0]]), "train_to": clock(d["t"][d["trs"][-1]]),
             "val_from": clock(d["t"][d["vas"][0]]), "val_to": clock(d["t"][d["vas"][-1]]), "test_from": clock(d["t"][d["tes"][0]]), "test_to": clock(d["t"][d["tes"][-1]]),
             "occ_train": o(d, "trs"), "occ_val": o(d, "vas"), "occ_test": o(d, "tes"), "occ_change": o(d, "tes") - o(d, "trs"), "occ_all": float(Y.mean()),
             "occ_train_as_recorded": o(q, "trs"), "occ_test_as_recorded": o(q, "tes"), "occ_change_as_recorded": o(q, "tes") - o(q, "trs"),
             "strength_p5_db": np.quantile(ea, .05) if ea.size else "", "strength_p50_db": np.median(ea) if ea.size else "", "strength_p95_db": np.quantile(ea, .95) if ea.size else ""}
        rows.append(r); sub += [{"band": b, "subchannel": c + 1, "f_lo_MHz": d["edges"][c] / 1e6, "f_hi_MHz": d["edges"][c + 1] / 1e6, "noise_floor_N_db": d["N"][c], "occ_train": Y[d["trs"], c].mean(), "occ_test": Y[d["tes"], c].mean()} for c in range(cfg["C"])]
        log(f"  {b:<16s}{f0:.1f}-{f1:<9.1f}{len(tiles):>5d}{r['sweeps']:>7d}{r['median_revisit_s']:>7.1f}  {n[0]:>3d}/{n[1]:>2d}/{n[2]:>2d}   {100 * r['occ_train']:5.1f} -> {100 * r['occ_test']:5.1f} % ({100 * r['occ_change']:+5.1f})   "
            f"{100 * r['occ_train_as_recorded']:5.1f} -> {100 * r['occ_test_as_recorded']:5.1f} % ({100 * r['occ_change_as_recorded']:+5.1f})   {why}")
    write_csv(os.path.join(out, "bands_overview.csv"), rows); write_csv(os.path.join(out, "subchannels.csv"), sub)
    e = np.concatenate([d["E"][d["Y"] > .5] for d in use.values()]); n = [sum(len(d["w"][k]["start"]) for d in use.values()) for k in ("tr", "va", "te")]
    log(f"  used {list(use)}: windows {n[0]}/{n[1]}/{n[2]}, test predictions {n[2] * cfg['H'] * cfg['C']}, occupied cells p5/p50/p95 {np.quantile(e, .05):.1f}/{np.median(e):.1f}/{np.quantile(e, .95):.1f} dB")


def stage_verify(cfg, out):
    """Proof that nothing from the validation or test period enters N, the gain table or the training labels:
    the later PSDs are replaced by noise 15 dB higher and everything is computed again."""
    log("\n[verify]"); r0 = raw(cfg); d = {k: v.copy() for k, v in r0["d"].items()}; R = r0["R"].copy(); A = build_data(cfg, bands=ALL_BANDS); ok = []
    late = ~d["train"]; R[d["row"][late]] = R[d["row"][late]] + 15 + np.random.default_rng(0).normal(0, 3, (late.sum(), R.shape[1])).astype(np.float32)
    lev, table, _ = receiver_level(d, R, d["train"]); same = all(table[k] == r0["table"][k] for k in table); ok.append(same); log(f"  gain table unchanged by validation / test data: {same}")
    d["lev"] = lev
    for b, x in A.items():
        P, t, _ = band_psd(d, R, b, cfg["C"]); N, E, Y = label(P, split_windows(t, cfg)[1]["tr"], cfg, cfg["eta_db"])
        a = bool(np.array_equal(N, x["N"]) and np.array_equal(Y[x["trs"]], x["Y"][x["trs"]])); ov = [len(np.intersect1d(x[i], x[j])) for i, j in (("trs", "vas"), ("trs", "tes"), ("vas", "tes"))]
        ok += [a, sum(ov) == 0]; log(f"  {b:<16s} N and training labels unchanged: {a}   sweeps shared by train/val, train/test, val/test: {ov}   N is one value per sub-channel: {x['N'].shape}")
    log("  RESULT: " + ("PASS" if all(ok) else "FAIL")); return all(ok)


# ==========================================================================
#                              FORECASTERS  (Sec. IV)
# ==========================================================================
def lg(p):
    return torch.logit(p.clamp(1e-3, 1 - 1e-3))


def smooth(a, k):
    sh = a.shape
    x = F.pad(a.reshape(-1, 1, sh[-1]), (k // 2, k // 2), mode="replicate")
    return F.avg_pool1d(x, k, stride=1).reshape(sh)


class GEM(nn.Module):
    """Gated Expert Mixture. drift=False sets delta = 0 in Eq. (5)-(6); gate='static' removes the
    context MLP (only the band/horizon biases lambda of Eq. (8) are learned)."""
    GAIN = 20.0

    def __init__(self, cfg, S, stats, drift=True, gate="mlp"):
        super().__init__()
        W, H, C, d = cfg["W"], cfg["H"], cfg["C"], cfg["d_model"]
        self.W, self.H, self.C, self.drift = W, H, C, drift
        def shrunk(num, den, m0):                                                   # Eq. (4)
            num, den = torch.tensor(np.stack(num), dtype=torch.float32), torch.tensor(np.stack(den), dtype=torch.float32)
            r = (num.sum(1, keepdim=True) + .5) / (den.sum(1, keepdim=True) + 1.)
            return ((num + m0 * r) / (den + m0)).clamp(.01, .99), r.clamp(.01, .99)
        g = lambda k: [s[k] for s in stats]
        mu, r = shrunk(g("occ"), g("cnt"), cfg["m0"])
        a, _ = shrunk(g("t01"), g("n0"), cfg["m1"]); b, _ = shrunk(g("t10"), g("n1"), cfg["m1"])
        for n, v in (("mu", mu), ("r", r), ("a", a), ("b", b)):
            self.register_buffer(n, v)
        w = .5 ** torch.arange(W - 1, -1, -1).float(); self.register_buffer("ew", w / w.sum())
        self.psi = nn.Parameter(torch.zeros(S))
        self.lam = nn.Parameter(torch.zeros(S, H, 9))
        self.mlp = None
        if gate == "mlp":
            self.mlp = nn.Sequential(nn.Linear(16, d), nn.GELU(), nn.Dropout(cfg["dropout"]), nn.Linear(d, H * 9))
            nn.init.zeros_(self.mlp[-1].weight); nn.init.zeros_(self.mlp[-1].bias)
        self.bias = nn.Parameter(torch.zeros(S, H, C)); self.logA = nn.Parameter(torch.zeros(S))   # Eq. (9)

    def experts(self, xb, sid):
        B, W, C = xb.shape
        load = ((xb.sum((1, 2)) + .5) / (W * C + 1.))[:, None]; r = self.r[sid]
        delta = torch.sigmoid(self.psi * self.GAIN)[sid][:, None] * (lg(load) - lg(r)) if self.drift else torch.zeros_like(load)
        mu = torch.sigmoid(lg(self.mu[sid]) + delta)
        a = torch.sigmoid(lg(self.a[sid]) + delta); b = torch.sigmoid(lg(self.b[sid]) - delta)
        last, wm = xb[:, -1], (xb.sum(1) + .5) / (W + 1.)
        p, ch = last, []
        for _ in range(self.H):                                                    # Eq. (7)
            p = a * (1 - p) + (1 - b) * p; ch.append(p)
        rep = lambda v: v[:, None].expand(-1, self.H, -1)
        ex = torch.stack([rep(last), rep(wm), rep(torch.einsum("w,bwc->bc", self.ew, xb)), rep(smooth(wm, 5)), rep(mu),
                          rep(smooth(mu, 5)), rep((mu * (load / r).clamp(.25, 4.)).clamp(.01, .99)),
                          rep(load.expand(-1, C)), torch.stack(ch, 1)], -1).clamp(.02, .98)
        return ex, mu, load                                                        # [B,H,C,9]

    def context(self, xb, xe, mu, load):
        W, C = self.W, self.C
        ks = [k for k in (1, 2, 4) if k <= W]
        f = [xb[:, -k:].mean(1) for k in ks] + [xe[:, -k:].mean(1) for k in ks]
        f.append(torch.cumprod((xb == xb[:, -1:]).flip(1).float(), 1).sum(1) / W)
        f.append((xb[:, 1:] - xb[:, :-1]).abs().mean(1)); f.append(xe.std(1, unbiased=False))
        last, wm = xb[:, -1], xb.mean(1)
        f += [mu, mu - wm, smooth(last, 3), smooth(last, 7), smooth(wm, 5), load.expand(-1, C),
              last.mean(1, keepdim=True).expand(-1, C)]
        return torch.stack(f, -1)                                                  # 16 features

    def forward(self, xb, xe, sid, return_gate=False):
        ex, mu, load = self.experts(xb, sid)
        g = (self.lam * self.GAIN)[sid][:, :, None, :]                             # Eq. (8)
        if self.mlp is not None:
            g = g + self.mlp(self.context(xb, xe, mu, load)).reshape(len(xb), self.C, self.H, 9).permute(0, 2, 1, 3)
        al = torch.softmax(g.expand_as(ex), -1)
        z = lg((al * ex).sum(-1)) * torch.exp(self.logA[sid])[:, None, None] + self.bias[sid]
        return (z, al) if return_gate else z


class NHiTS(nn.Module):
    """Challu et al., AAAI 2023."""
    def __init__(self, W, H, C, d=64, drop=.1, pools=(4, 2, 1)):
        super().__init__(); self.W, self.H, self.C, self.pools = W, H, C, pools
        self.blocks = nn.ModuleList()
        for p in pools:
            wp = max(1, W // p)
            self.blocks.append(nn.Sequential(nn.Linear(wp * C, 4 * d), nn.ReLU(), nn.Dropout(drop), nn.Linear(4 * d, 4 * d),
                                             nn.ReLU(), nn.Linear(4 * d, (wp + H) * C)))

    def forward(self, x):
        B = len(x); res, out = x, 0.
        for p, blk in zip(self.pools, self.blocks):
            xp = res.permute(0, 2, 1); xp = F.avg_pool1d(xp, p, stride=p) if p > 1 else xp; wp = xp.shape[-1]
            h = blk(xp.permute(0, 2, 1).reshape(B, -1))
            back = h[:, :wp * self.C].reshape(B, wp, self.C)
            res = res - F.interpolate(back.permute(0, 2, 1), size=self.W, mode="linear", align_corners=False).permute(0, 2, 1)
            out = out + h[:, wp * self.C:].reshape(B, self.H, self.C)
        return out


def _encoder(d, drop, layers=2):
    return nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=drop, batch_first=True, norm_first=True),
                                 layers, enable_nested_tensor=False)


class PatchTST(nn.Module):
    """Nie et al., ICLR 2023. Patch length 3, stride 1 (the 6-sweep window is shorter than the usual patches)."""
    def __init__(self, W, H, C, d=64, drop=.1, patch=3, stride=1):
        super().__init__(); self.H = H
        self.register_buffer("idx", torch.arange(patch)[None] + stride * torch.arange((W - patch) // stride + 1)[:, None])
        n = len(self.idx); self.emb = nn.Linear(patch, d); self.pos = nn.Parameter(torch.zeros(1, n, d))
        self.tr = _encoder(d, drop); self.head = nn.Linear(n * d, H)

    def forward(self, x):
        B, W, C = x.shape; z = x.permute(0, 2, 1).reshape(B * C, W)
        return self.head(self.tr(self.emb(z[:, self.idx]) + self.pos).reshape(B * C, -1)).reshape(B, C, self.H).permute(0, 2, 1)


class ITransformer(nn.Module):
    """Liu et al., ICLR 2024."""
    def __init__(self, W, H, C, d=64, drop=.1):
        super().__init__(); self.emb = nn.Linear(W, d); self.tr = _encoder(d, drop); self.head = nn.Linear(d, H)

    def forward(self, x):
        return self.head(self.tr(self.emb(x.permute(0, 2, 1)))).permute(0, 2, 1)


class _Conf(nn.Module):
    def __init__(self, d, drop):
        super().__init__(); self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.att = nn.MultiheadAttention(d, 4, dropout=drop, batch_first=True)
        self.dw, self.pw = nn.Conv1d(d, d, 5, padding=2, groups=d), nn.Conv1d(d, d, 1)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * d, d))

    def forward(self, z):
        h = self.n1(z); z = z + self.att(h, h, h, need_weights=False)[0]
        z = z + self.pw(F.gelu(self.dw(self.n2(z).transpose(1, 2)))).transpose(1, 2)
        return z + self.ff(self.n3(z))


class SpectrumFM(nn.Module):
    """Liu et al., GLOBECOM 2025: conv + attention encoder, masked / next-slot pre-training on the
    training inputs of this dataset only (no external corpus), then fine-tuning."""
    def __init__(self, W, H, C, d=64, drop=.1, layers=3):
        super().__init__(); self.H, self.C = H, C
        self.stem = nn.Sequential(nn.Conv1d(C, d, 3, padding=1), nn.GELU(), nn.Conv1d(d, d, 3, padding=1))
        self.pos, self.tok = nn.Parameter(torch.zeros(1, W, d)), nn.Parameter(torch.zeros(1, 1, d))
        self.blocks = nn.ModuleList([_Conf(d, drop) for _ in range(layers)]); self.norm = nn.LayerNorm(d)
        self.recon, self.head = nn.Linear(d, C), nn.Linear(2 * d, H * C)

    def encode(self, x, mask=None):
        z = self.stem(x.transpose(1, 2)).transpose(1, 2)
        if mask is not None:
            z = torch.where(mask[..., None], self.tok.expand_as(z), z)
        z = z + self.pos
        for b in self.blocks:
            z = b(z)
        return self.norm(z)

    def forward(self, x):
        z = self.encode(x)
        return self.head(torch.cat([z.mean(1), z[:, -1]], -1)).reshape(-1, self.H, self.C)

    def pretrain_loss(self, x):
        m = torch.rand(x.shape[:2], device=x.device) < .3; m[:, -1] = True
        l = F.binary_cross_entropy_with_logits(self.recon(self.encode(x, m)), x, reduction="none").mean(-1)
        return (l * m).sum() / m.sum()


class _Cell(nn.Module):
    def __init__(self, cin, h):
        super().__init__(); self.conv = nn.Conv1d(cin + h, 4 * h, 3, padding=1)

    def forward(self, x, h, c):
        i, f, o, g = self.conv(torch.cat([x, h], 1)).chunk(4, 1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        return torch.sigmoid(o) * torch.tanh(c), c


class BiConvLSTM(nn.Module):
    """Wang et al., Sensors 2024: bidirectional ConvLSTM encoder, ConvLSTM decoder."""
    def __init__(self, W, H, C, d=64, drop=.1, h=16):
        super().__init__(); self.H, self.h = H, h
        self.fw, self.bw, self.dec, self.out = _Cell(1, h), _Cell(1, h), _Cell(1, 2 * h), nn.Conv1d(2 * h, 1, 1)

    def forward(self, x):
        B, W, C = x.shape; z = lambda: x.new_zeros(B, self.h, C)
        hf, cf, hb, cb = z(), z(), z(), z()
        for t in range(W):
            hf, cf = self.fw(x[:, t:t + 1], hf, cf); hb, cb = self.bw(x[:, W - 1 - t:W - t], hb, cb)
        h, c, inp, o = torch.cat([hf, hb], 1), torch.cat([cf, cb], 1), x[:, -1:], []
        for _ in range(self.H):
            h, c = self.dec(inp, h, c); y = self.out(h); o.append(y); inp = torch.sigmoid(y)
        return torch.cat(o, 1)


class Wrap(nn.Module):
    """Baselines see the binary occupancy window, as published. sideinfo=True adds the per-band scale and
    per-(band, horizon, sub-channel) bias that GEM has (fairness check)."""
    def __init__(self, m, cfg, S, sideinfo=False):
        super().__init__(); self.m, self.side = m, sideinfo
        if sideinfo:
            self.bias = nn.Parameter(torch.zeros(S, cfg["H"], cfg["C"])); self.logA = nn.Parameter(torch.zeros(S))

    def forward(self, xb, xe, sid):
        z = self.m(xb)
        return z * torch.exp(self.logA[sid])[:, None, None] + self.bias[sid] if self.side else z


NETS = {"nhits": NHiTS, "spectrumfm": SpectrumFM, "itransformer": ITransformer, "patchtst": PatchTST, "biconvlstm": BiConvLSTM}


def make_model(name, cfg, S, stats):
    if name.startswith("gem"):
        return GEM(cfg, S, stats, drift=name != "gem_nodrift", gate="static" if name == "gem_static" else "mlp")
    side = name.endswith("+cal"); base = name[:-4] if side else name
    return Wrap(NETS[base](cfg["W"], cfg["H"], cfg["C"], cfg["d_model"], cfg["dropout"]), cfg, S, side)


def tensors(D, split, dev, sel=None):
    o = {}
    for k in ("Xb", "Xe", "Y", "sid"):
        a = np.concatenate([d["w"][split][k][sel[b] if sel is not None else slice(None)] for b, d in D.items()])
        o[k] = torch.as_tensor(a, dtype=torch.long if k == "sid" else torch.float32, device=dev)
    return o


@torch.no_grad()
def predict(model, T):
    model.eval()
    return torch.sigmoid(model(T["Xb"], T["Xe"], T["sid"])).cpu().numpy()


def fit(model, Ttr, Tva, cfg, lr, seed, Tun=None, pseudo=None):
    """AdamW + early stopping on the validation loss. Tun / pseudo: windows without targets and their
    soft pseudo-labels (semi-supervised training)."""
    rng = np.random.default_rng(seed)
    n = len(Ttr["Y"]); bs = cfg["batch"]
    if isinstance(model, Wrap) and isinstance(model.m, SpectrumFM):                 # self-supervised pre-training
        X = Ttr["Xb"] if Tun is None else torch.cat([Ttr["Xb"], Tun["Xb"]])
        op = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=cfg["wd"])
        for _ in range(cfg["fm_pretrain"]):
            model.train(); pm = rng.permutation(len(X))
            for a in range(0, len(X), bs):
                op.zero_grad(); model.m.pretrain_loss(X[pm[a:a + bs]]).backward(); op.step()
    struct = [p for k, p in model.named_parameters() if k in ("psi", "lam", "bias", "logA")]
    ids = {id(p) for p in struct}
    op = torch.optim.AdamW([{"params": [p for p in model.parameters() if id(p) not in ids], "weight_decay": cfg["wd"]},
                            {"params": struct, "weight_decay": 0.}], lr=lr)
    best, state, bad, ep = 1e9, None, 0, 0
    steps = max(1, math.ceil(n / bs)) if Tun is None else max(1, math.ceil((n + len(Tun["Y"])) / bs))
    for ep in range(1, cfg["epochs"] + 1):
        model.train(); pm = rng.permutation(n)
        for s in range(steps):
            j = pm[s * bs:(s + 1) * bs] if Tun is None else rng.integers(0, n, min(bs, n))
            loss = F.binary_cross_entropy_with_logits(model(Ttr["Xb"][j], Ttr["Xe"][j], Ttr["sid"][j]), Ttr["Y"][j])
            if Tun is not None:
                u = rng.integers(0, len(Tun["Y"]), bs)
                loss = loss + cfg["ssl_weight"] * F.binary_cross_entropy_with_logits(
                    model(Tun["Xb"][u], Tun["Xe"][u], Tun["sid"][u]), pseudo[u])
            op.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.); op.step()
        model.eval()
        with torch.no_grad():
            v = float(F.binary_cross_entropy_with_logits(model(Tva["Xb"], Tva["Xe"], Tva["sid"]), Tva["Y"]))
        if v < best - 1e-5:
            best, bad, state = v, 0, copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    model.load_state_dict(state)
    return best, ep


def auroc(y, p):
    from_rank = lambda q: np.unique(q, return_inverse=True, return_counts=True)
    y = y.ravel() > .5; p = p.ravel()
    _, inv, cnt = from_rank(p)
    end = np.cumsum(cnt); r = (end - (cnt - 1) / 2.)[inv]
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2.) / (n1 * n0))


def metrics(y, p):
    c = p >= .5; t = y > .5
    tp = (c & t).sum()
    return {"auroc": auroc(y, p), "brier": float(np.mean((p - y) ** 2)), "accuracy": float((c == t).mean()),
            "f1": float(2 * tp / max(c.sum() + t.sum(), 1))}


# ---------------------------------------------------------------- cached units
class Store:
    """Finished units: <out>/parts_<fingerprint of the settings>/<name>.npz"""
    FC = ("seed", "bands", "labels", "min_occ", "C", "W", "H", "noise_q", "eta_db", "val_frac", "test_frac", "max_gap", "epochs", "patience", "batch", "wd",
          "d_model", "dropout", "fm_pretrain", "m0", "m1", "ssl_weight")

    def __init__(self, cfg, out):
        fp = hashlib.sha1(json.dumps({k: cfg[k] for k in self.FC}, default=str).encode()).hexdigest()[:8]
        self.dir = os.path.join(out, "parts_" + fp); os.makedirs(self.dir, exist_ok=True)

    def get(self, name, fn):
        p = os.path.join(self.dir, name.replace("+", "_") + ".npz")
        if os.path.isfile(p):
            with np.load(p) as z:
                return {k: z[k] for k in z.files}
        t0 = time.time(); r = fn()
        tmp = p[:-4] + f".tmp{os.getpid()}.npz"; np.savez_compressed(tmp, **r); os.replace(tmp, p)
        log(f"    {name:<46s} {time.time() - t0:6.1f} s")
        return r


def block_selection(D, frac, seed):
    """Per band a contiguous block with frac of the training windows (a shorter record); position by seed."""
    lab, un = {}, {}
    rng = np.random.default_rng(1000 + seed)
    for b, d in D.items():
        n = len(d["w"]["tr"]["start"]); m = max(2, int(round(frac * n))); a = int(rng.integers(0, n - m + 1))
        lab[b] = np.arange(a, a + m); un[b] = np.r_[0:a, a + m:n]
    return lab, un


def stats_for(D, cfg, sel=None):
    L = cfg["W"] + cfg["H"]
    return [sweep_stats(d["Y"], d["trs"] if sel is None else
                        np.unique((d["w"]["tr"]["start"][sel[b]][:, None] + np.arange(L)).ravel())) for b, d in D.items()]


def input_stats(D, cfg, lab, un):
    """Semi-supervised statistics: labelled windows in full, the other windows by their INPUT sweeps only."""
    o = []
    for b, d in D.items():
        s = d["w"]["tr"]["start"]
        a = (s[lab[b]][:, None] + np.arange(cfg["W"] + cfg["H"])).ravel(); u = (s[un[b]][:, None] + np.arange(cfg["W"])).ravel()
        o.append(sweep_stats(d["Y"], np.unique(np.r_[a, u])))
    return o


def train_unit(name, lr, seed, D, cfg, dev, frac=1.0, ssl=False):
    S = len(D); tag = seed_all(cfg["seed"], name, seed, frac, ssl)
    Tva, Tte, Tfull = tensors(D, "va", dev), tensors(D, "te", dev), tensors(D, "tr", dev)
    if frac >= 1:
        Ttr, st, Tun, ps = Tfull, stats_for(D, cfg), None, None
    else:
        lab, un = block_selection(D, frac, seed)
        Ttr, st, Tun, ps = tensors(D, "tr", dev, lab), stats_for(D, cfg, lab), None, None
        if ssl:
            seed_all(cfg["seed"], name, seed, frac, False)
            teacher = make_model(name, cfg, S, st).to(dev); fit(teacher, Ttr, Tva, cfg, lr, tag)
            Tun = tensors(D, "tr", dev, un); ps = torch.as_tensor(predict(teacher, Tun), device=dev)
            st = input_stats(D, cfg, lab, un); seed_all(cfg["seed"], name, seed, frac, True)
    m = make_model(name, cfg, S, st).to(dev)
    t0 = time.time(); v, ep = fit(m, Ttr, Tva, cfg, lr, tag, Tun, ps)
    r = {"te": predict(m, Tte), "va": predict(m, Tva), "tr": predict(m, Tfull), "val_bce": v, "epochs": ep, "s": time.time() - t0}
    if name.startswith("gem"):
        with torch.no_grad():
            m.eval(); _, al = m(Tte["Xb"], Tte["Xe"], Tte["sid"], return_gate=True)
        r["gate"] = np.stack([al[Tte["sid"] == s].mean((0, 2)).cpu().numpy() for s in range(S)])      # [S,H,9]
        r["drift"] = torch.sigmoid(m.psi * m.GAIN).detach().cpu().numpy()
    return r


def analytic(D, cfg, dev):
    """Persistence, 6-sweep mean, training-period rate, and the nine experts without any training."""
    T = {k: tensors(D, k, dev) for k in ("tr", "va", "te")}
    m = GEM(cfg, len(D), stats_for(D, cfg)).to(dev).eval()
    raw = torch.as_tensor(np.stack([d["Y"][d["trs"]].mean(0) for d in D.values()]), dtype=torch.float32, device=dev)
    o = {}
    with torch.no_grad():
        for k, t in T.items():
            H = cfg["H"]; rep = lambda v: v[:, None].expand(-1, H, -1).cpu().numpy()
            o[f"persistence_{k}"] = rep(t["Xb"][:, -1]); o[f"window_mean_{k}"] = rep(t["Xb"].mean(1)); o[f"hist_rate_{k}"] = rep(raw[t["sid"]])
            ex, _, _ = m.experts(t["Xb"], t["sid"]); o[f"experts_{k}"] = ex.cpu().numpy(); o[f"uniform_{k}"] = ex.mean(-1).cpu().numpy()
    return o


def best_lr(st, name, D, cfg, dev, pre=""):
    r = {lr: [st.get(f"{pre}fc_{name}_lr{lr:g}_s{s}", lambda: train_unit(name, lr, s, D, cfg, dev)) for s in cfg["seeds"]]
         for lr in cfg["lrs"]}
    lr = min(r, key=lambda k: np.mean([float(x["val_bce"]) for x in r[k]]))
    return lr, r[lr]


def boot_diff(D, y, pa, pb, cfg, block=5):
    """95 % CI of metric(a) - metric(b), moving blocks of test windows within each band; pa/pb: lists over seeds."""
    rng = np.random.default_rng(1); sid = np.concatenate([np.full(len(d["w"]["te"]["start"]), d["sid"]) for d in D.values()])
    ix = [np.flatnonzero(sid == s) for s in range(len(D))]
    pa, pb = np.stack(pa), np.stack(pb); A, B = [], []
    for _ in range(cfg["boot"] // 4):
        j = np.concatenate([np.concatenate([i[a:a + block] for a in rng.integers(0, len(i) - block + 1, math.ceil(len(i) / block))])[:len(i)] for i in ix])
        k = rng.integers(0, len(pa)); q = rng.integers(0, len(pb))
        A.append(auroc(y[j], pa[k][j]) - auroc(y[j], pb[q][j]))
        B.append(np.mean((pa[k][j] - y[j]) ** 2) - np.mean((pb[q][j] - y[j]) ** 2))
    return np.quantile(A, [.025, .975]), np.quantile(B, [.025, .975])

def forecast_all(cfg, st, dev, D, names=None):
    """-> {name: list of dicts(te, va, tr)} for every forecaster, and the selected learning rates."""
    an = analytic(D, cfg, dev); o = {k: [{"te": an[f"{k}_te"], "tr": an[f"{k}_tr"], "va": an[f"{k}_va"]}] for k in
                                     ("persistence", "window_mean", "hist_rate", "uniform")}
    yv = np.concatenate([d["w"]["va"]["Y"] for d in D.values()])
    e = int(np.argmin([np.mean((an["experts_va"][..., i] - yv) ** 2) for i in range(9)]))
    o["best_expert"] = [{k: an[f"experts_{k}"][..., e] for k in ("te", "tr", "va")}]
    lrs = {"best_expert": EXPERTS[e]}
    for n in names or cfg["models"] + cfg["ablations"]:
        lrs[n], o[n] = best_lr(st, n, D, cfg, dev)
    return o, lrs


def stage_forecast(cfg, st, dev, out):
    D = build_data(cfg); y = np.concatenate([d["w"]["te"]["Y"] for d in D.values()])
    log("\n[forecast] training"); fc, lrs = forecast_all(cfg, st, dev, D)
    for n in cfg["calibration_check"]:                                               # fairness check: same calibration as GEM
        if n in cfg["models"]:
            lrs[n + "+cal"], fc[n + "+cal"] = best_lr(st, n + "+cal", D, cfg, dev)
    sid = np.concatenate([np.full(len(d["w"]["te"]["start"]), d["sid"]) for d in D.values()])
    rows, band = [], []
    ref = fc["gem"]
    for n, rs in fc.items():
        M = [metrics(y, r["te"]) for r in rs]
        r = {"model": n, "label": LABEL.get(n, LABEL.get(n[:-4], n) + " + calibration"), "selected": lrs.get(n, ""), "runs": len(rs)}
        for k in M[0]:
            r[k] = np.mean([m[k] for m in M]); r[k + "_std"] = np.std([m[k] for m in M])
        r["auroc_band_mean"] = np.mean([[auroc(y[sid == s_], x["te"][sid == s_]) for s_ in range(len(D))] for x in rs])
        for h in range(cfg["H"]):
            r[f"auroc_h{h + 1}"] = np.mean([auroc(y[:, h], x["te"][:, h]) for x in rs])
        r["epochs"] = np.mean([float(x["epochs"]) for x in rs]) if "epochs" in rs[0] else ""
        r["val_bce"] = np.mean([float(x["val_bce"]) for x in rs]) if "val_bce" in rs[0] else ""
        if n != "gem":
            a, b = boot_diff(D, y, [x["te"] for x in ref], [x["te"] for x in rs], cfg)
            r.update(gem_minus_auroc_lo=a[0], gem_minus_auroc_hi=a[1], gem_minus_brier_lo=b[0], gem_minus_brier_hi=b[1])
        rows.append(r)
        for b, d in D.items():
            k = sid == d["sid"]
            band.append({"model": n, "band": b, "auroc": np.mean([auroc(y[k], x["te"][k]) for x in rs]),
                         "brier": np.mean([np.mean((x["te"][k] - y[k]) ** 2) for x in rs])})
    write_csv(os.path.join(out, "forecast.csv"), rows); write_csv(os.path.join(out, "forecast_per_band.csv"), band)
    g = np.mean([r["gate"] for r in ref], 0)
    write_csv(os.path.join(out, "gem_gate.csv"), [{"band": b, "horizon": h + 1, "drift_strength": np.mean([r["drift"][i] for r in ref]),
              **{EXPERTS[e]: g[i, h, e] for e in range(9)}} for i, b in enumerate(D) for h in range(cfg["H"])])
    log(f"  {'model':<26s} AUROC          Brier          epochs  selected")
    for r in rows:
        log(f"  {r['label']:<26s} {r['auroc']:.3f} ({r['auroc_std']:.3f})  {r['brier']:.3f} ({r['brier_std']:.3f})  {r['epochs'] or 0:6.0f}  {r['selected']}")


def stage_reduced(cfg, st, dev, out):
    D = build_data(cfg); y = np.concatenate([d["w"]["te"]["Y"] for d in D.values()]); rows = []
    log("\n[reduced training data]")
    for n in cfg["reduced_models"]:
        lr, full = best_lr(st, n, D, cfg, dev)
        for fr in cfg["fractions"] + [1.0]:
            for ssl in ((False, True) if fr < 1 and cfg["reduced_ssl"] else (False,)):
                rs = full if fr >= 1 else [st.get(f"red_{n}_f{fr:g}_{'ssl' if ssl else 'sup'}_s{s}",
                                                  lambda: train_unit(n, lr, s, D, cfg, dev, fr, ssl)) for s in cfg["seeds"]]
                M = [metrics(y, r["te"]) for r in rs]
                rows.append({"model": n, "label": LABEL[n], "fraction": fr, "training": "semi-supervised" if ssl else "supervised",
                             "windows": sum(max(2, int(round(fr * len(d["w"]["tr"]["start"])))) for d in D.values()) if fr < 1 else sum(len(d["w"]["tr"]["start"]) for d in D.values()),
                             **{k: np.mean([m[k] for m in M]) for k in M[0]}, **{k + "_std": np.std([m[k] for m in M]) for k in M[0]}, **{k + "_min": np.min([m[k] for m in M]) for k in M[0]}, **{k + "_max": np.max([m[k] for m in M]) for k in M[0]}})
    for fr in cfg["fractions"] + [1.0]:                                             # historical rate from the same block
        M = []
        for s in cfg["seeds"]:
            sel = block_selection(D, fr, s)[0] if fr < 1 else None
            q = [(x["occ"] / x["cnt"]) for x in stats_for(D, cfg, sel)]
            M.append(metrics(y, np.concatenate([np.broadcast_to(q[i], d["w"]["te"]["Y"].shape) for i, d in enumerate(D.values())])))
        rows.append({"model": "hist_rate", "label": LABEL["hist_rate"], "fraction": fr, "training": "supervised", "windows": "",
                     **{k: np.mean([m[k] for m in M]) for k in M[0]}, **{k + "_std": np.std([m[k] for m in M]) for k in M[0]}, **{k + "_min": np.min([m[k] for m in M]) for k in M[0]}, **{k + "_max": np.max([m[k] for m in M]) for k in M[0]}})
    an = analytic(D, cfg, dev)                                                      # persistence and window mean need no training data
    for q in ("persistence", "window_mean"):
        M = metrics(y, an[f"{q}_te"])
        for fr in cfg["fractions"] + [1.0]:
            rows.append({"model": q, "label": LABEL[q], "fraction": fr, "training": "supervised", "windows": "", **M, **{k + "_std": 0. for k in M},
                         **{k + "_min": M[k] for k in M}, **{k + "_max": M[k] for k in M}})
    write_csv(os.path.join(out, "reduced_data.csv"), rows)
    for r in rows:
        log(f"  {r['label']:<16s} {100 * r['fraction']:4.0f}%  {r['training']:<16s} AUROC {r['auroc']:.3f} ({r['auroc_std']:.3f})  Brier {r['brier']:.3f}")

def stage_cv(cfg, st, dev, out):
    """Blocked K-fold: mean over folds x seeds for every model of the forecasting table."""
    K = cfg["folds"]; used = list(build_data(cfg)); names = cfg["models"] + cfg["ablations"]; rows = []; log(f"\n[{K}-fold] blocked cross-validation, bands {used}, {K} folds x {len(cfg['seeds'])} seeds")
    for k in range(K):
        c = dict(cfg, seed=cfg["seed"] + 1000 * (k + 1)); D = build_data(c, bands=used, fold=k); y = np.concatenate([d["w"]["te"]["Y"] for d in D.values()]); f, lrs = {}, {}
        d0 = next(iter(D.values())); hm = lambda i: time.strftime("%H:%M", time.gmtime(d0["t"][i] - 4 * 3600)); n = [sum(len(d["w"][q]["start"]) for d in D.values()) for q in ("tr", "va", "te")]
        shared = sum(len(np.intersect1d(d[a], d[b])) for d in D.values() for a, b in (("trs", "vas"), ("trs", "tes"), ("vas", "tes"))); assert shared == 0 and min(len(d["w"]["tr"]["start"]) for d in D.values()) > 0, "folds share sweeps"
        log(f"  fold {k + 1}: test {hm(d0['tes'][0])}-{hm(d0['tes'][-1])}, windows {n[0]}/{n[1]}/{n[2]}, occupancy train/test " + ", ".join(f"{b} {100 * d['Y'][d['trs']].mean():.0f}/{100 * d['Y'][d['tes']].mean():.0f} %" for b, d in D.items()))
        an = analytic(D, c, dev); yv = np.concatenate([d["w"]["va"]["Y"] for d in D.values()]); e = int(np.argmin([np.mean((an["experts_va"][..., i] - yv) ** 2) for i in range(9)]))
        for q in ("persistence", "window_mean", "hist_rate", "uniform"):
            f[q] = [{s: an[f"{q}_{s}"] for s in ("tr", "va", "te")}]
        f["best_expert"] = [{s: an[f"experts_{s}"][..., e] for s in ("tr", "va", "te")}]; lrs["best_expert"] = EXPERTS[e]; get = lambda m, lr, s: st.get(f"cv{k}_{m}_lr{lr:g}_s{s}", lambda: train_unit(m, lr, s, D, c, dev))
        for m in names:
            lrs[m] = min(cfg["lrs"], key=lambda lr: np.mean([float(get(m, lr, s)["val_bce"]) for s in cfg["cv_lr_seeds"]])); f[m] = [get(m, lrs[m], s) for s in cfg["seeds"]]
        for m, rs in f.items():
            for i, r in enumerate(rs):
                rows.append({"model": m, "label": LABEL[m], "fold": k + 1, "seed": i, "selected": lrs.get(m, ""), **metrics(y, r["te"])})
        export(os.path.join(out, f"sharing_input_fold{k + 1}.npz"), cfg, D, {q: f[q] for q in ("gem", "nhits", "persistence", "hist_rate", "uniform")}, cfg["eta_db"], out)
    S = []; log(f"  {'model':<22s} AUROC mean (std folds, std seeds)   Brier mean (std folds)     AUROC of folds 1..{K}")
    for m in ["persistence", "window_mean", "hist_rate"] + [x for x in cfg["models"] if x != "gem"] + ["best_expert", "uniform", "gem_static", "gem_nodrift", "gem"]:
        q = [r for r in rows if r["model"] == m]
        if q:
            g = {x: np.array([np.mean([r[x] for r in q if r["fold"] == k + 1]) for k in range(K)]) for x in ("auroc", "brier", "accuracy", "f1")}; sd = np.mean([np.std([r["auroc"] for r in q if r["fold"] == k + 1]) for k in range(K)])
            S.append({"model": m, "label": LABEL[m], "folds": K, "runs": len(q), **{x: v.mean() for x, v in g.items()}, "auroc_std_folds": g["auroc"].std(), "auroc_std_seeds": sd, "brier_std_folds": g["brier"].std(), **{f"auroc_fold{k + 1}": g["auroc"][k] for k in range(K)}, **{f"brier_fold{k + 1}": g["brier"][k] for k in range(K)}})
            log(f"  {LABEL[m]:<22s} {S[-1]['auroc']:.3f} ({S[-1]['auroc_std_folds']:.3f}, {sd:.3f})              {S[-1]['brier']:.3f} ({S[-1]['brier_std_folds']:.3f})              " + " ".join(f"{v:.3f}" for v in g["auroc"]))
    write_csv(os.path.join(out, "cv_forecast.csv"), rows); write_csv(os.path.join(out, "cv_forecast_summary.csv"), S)


def stage_window(cfg, st, dev, out):
    """Choice of W and H. Every setting is trained and evaluated on the SAME forecast origins (last observed sweep), so the
    numbers differ only through W or H. The choice is made on the validation period; the test columns are for information."""
    log("\n[window study]  AUROC / Brier on the validation period, mean over the seeds"); D0 = build_data(cfg); Wm, Hm = max(cfg["window_sweep"] + [cfg["W"]]), max(cfg["horizon_sweep"] + [cfg["H"]]); rows = []
    grid = [(w, cfg["H"]) for w in cfg["window_sweep"]] + [(cfg["W"], h) for h in cfg["horizon_sweep"] if h != cfg["H"]]
    for W, H in grid:
        c = dict(cfg, W=W, H=H); D = {}
        for b, d in D0.items():
            ix = {}
            for k in ("tr", "va", "te"):
                a = d["w"][k]["start"] + cfg["W"] - 1; a = a[(a - Wm + 1 >= 0) & (a + Hm < len(d["t"]))]; a = a[d["seg"][a - Wm + 1] == d["seg"][a + Hm]]; ix[k] = a - W + 1
            D[b] = {**d, "w": windows(d["E"], d["Y"], ix, W, H, cfg["eta_db"], d["sid"])}
        for n in cfg["window_models"]:
            lr = best_lr(st, n, D0, cfg, dev)[0]; rs = [st.get(f"win_{n}_W{W}_H{H}_s{s}", lambda: train_unit(n, lr, s, D, c, dev)) for s in cfg["seeds"]]; r = {"model": n, "W": W, "H": H, "windows_train": sum(len(d["w"]["tr"]["start"]) for d in D.values())}
            for k, lab in (("va", "val"), ("te", "test")):
                y = np.concatenate([d["w"][k]["Y"] for d in D.values()]); M = [metrics(y, x[k]) for x in rs]
                r.update({f"{lab}_auroc": np.mean([m["auroc"] for m in M]), f"{lab}_auroc_std": np.std([m["auroc"] for m in M]), f"{lab}_brier": np.mean([m["brier"] for m in M]), **{f"{lab}_auroc_h{h + 1}": np.mean([auroc(y[:, h], x[k][:, h]) for x in rs]) for h in range(H)}})
            rows.append(r); log(f"  W = {W:2d}  H = {H}  {LABEL[n]:<8s} val {r['val_auroc']:.3f} / {r['val_brier']:.3f}   test {r['test_auroc']:.3f} / {r['test_brier']:.3f}   val AUROC by horizon " + " ".join(f"{r[f'val_auroc_h{h + 1}']:.3f}" for h in range(H)))
    write_csv(os.path.join(out, "window_study.csv"), rows)


# ==========================================================================
#                      FLOPs (element-wise operations included) AND LATENCY
# ==========================================================================
def count_ops(fn):
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils.flop_counter import FlopCounterMode
    EL = {"add", "sub", "mul", "div", "neg", "log2", "log", "log1p", "log10", "exp", "exp2", "pow", "sigmoid", "logit", "clamp", "clamp_min", "tanh",
          "relu", "gelu", "maximum", "minimum", "abs", "sqrt", "reciprocal", "rsub", "softmax", "lt", "gt", "le", "ge", "eq", "where", "special_expit"}
    RED = {"sum", "mean", "cumsum", "cumprod", "max", "std", "scatter_add", "avg_pool1d", "avg_pool2d"}

    class M(TorchDispatchMode):
        n = 0

        def __torch_dispatch__(self, f, types, args=(), kw=None):
            r = f(*args, **(kw or {})); k = f.name().split("::")[1].split(".")[0].rstrip("_")
            if k in EL and torch.is_tensor(r):
                M.n += r.numel()
            elif k in RED and torch.is_tensor(args[0]):
                M.n += args[0].numel()
            return r
    M.n = 0
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        with M():
            fn()
    return (fc.get_total_flops() + M.n) / 1e6, fc.get_total_flops() / 1e6


def latency_ms(fn, n=15):
    with torch.no_grad():
        for _ in range(3):
            fn()
        x = []
        for _ in range(n):
            t = time.perf_counter(); fn(); x.append(time.perf_counter() - t)
    return 1e3 * float(np.median(x))

def stage_cost(cfg, out):
    D = build_data(cfg); cpu = torch.device("cpu"); rows = []; T = tensors(D, "te", cpu)
    log("\n[cost]  one input window (32 sub-channels, H horizons): MFLOPs incl. element-wise operations (matrix products only), CPU latency")
    for n in cfg["models"]:
        m = make_model(n, cfg, len(D), stats_for(D, cfg)).eval(); one = [T[k][:1] for k in ("Xb", "Xe", "sid")]
        m.train(); [setattr(x, "p", 0.) for x in m.modules() if isinstance(x, nn.Dropout)]
        full, mat = count_ops(lambda: m(*one)); m.eval()
        rows.append({"model": n, "label": LABEL[n], "params": sum(p.numel() for p in m.parameters()), "mflops": full, "mflops_matrix_only": mat, "cpu_ms": latency_ms(lambda: m(*one))})
        if n == "gem" and m.mlp is not None:                                        # split: experts | context features | gate network | mixture
            xb, xe, sid = one; ex, mu, load = m.experts(xb, sid); ctx = m.context(xb, xe, mu, load)
            e_, c_, g_ = (count_ops(fn)[0] for fn in (lambda: m.experts(xb, sid), lambda: m.context(xb, xe, mu, load), lambda: m.mlp(ctx)))
            rows[-1].update(mflops_analytical_experts=e_, mflops_input_features=c_, mflops_gate_network=g_, mflops_mixture_calibration=full - e_ - c_ - g_)
        r = rows[-1]; log(f"  {r['label']:<14s} params {r['params']:>8,d}   {full:8.3f} ({mat:8.3f})   {r['cpu_ms']:6.2f} ms")
    write_csv(os.path.join(out, "cost_forecast.csv"), rows)


# ==========================================================================
#                      EXPORT FOR dyspan_sharing.py
# ==========================================================================
def export(path, cfg, D, f, eta, out):
    """Labels, excess power, split and forecasts of one split in one file for dyspan_sharing.py."""
    cost = {r["model"]: float(r["mflops"]) for r in read_csv(os.path.join(out, "cost_forecast.csv"))}
    o = {"meta": json.dumps({"bands": list(D), "W": cfg["W"], "H": cfg["H"], "C": cfg["C"], "eta": eta, "labels": cfg["labels"], "mflops_gem": cost["gem"], "mflops_nhits": cost["nhits"], "seeds": {k: len(v) for k, v in f.items()}})}
    for b, d in D.items():
        o.update({f"{b}/{k}": d[k] for k in ("E", "Y", "t", "trs", "vas", "tes")}); o.update({f"{b}/start_{k}": d["w"][k]["start"] for k in ("tr", "va", "te")})
    for n, rs in f.items():
        for i, r in enumerate(rs):
            o.update({f"fc/{n}/{i}/{k}": np.asarray(r[k], np.float32) for k in ("tr", "va", "te")})
    np.savez_compressed(path, **o)


def stage_export(cfg, st, dev, out):
    """sharing_input_eta<eta>.npz: labels, excess power, split and the forecasts of every seed for all periods."""
    log("\n[export] input of dyspan_sharing.py"); D0 = build_data(cfg); fc0, lrs = forecast_all(cfg, st, dev, D0, ("gem", "nhits")); rows = []
    for eta in [cfg["eta_db"]] + [e for e in cfg["eta_sweep"] if e != cfg["eta_db"]]:
        D = build_data(cfg, eta); y = np.concatenate([d["w"]["te"]["Y"] for d in D.values()])
        if eta == cfg["eta_db"]:
            f = {k: fc0[k] for k in ("gem", "nhits", "persistence", "window_mean", "hist_rate", "uniform")}
        else:
            f = {n: [st.get(f"eta{eta:g}_{n}_s{s}", lambda: train_unit(n, lrs[n], s, D, cfg, dev)) for s in cfg["sweep_seeds"]] for n in ("gem", "nhits")}
        p = os.path.join(out, f"sharing_input_eta{eta:g}.npz"); export(p, cfg, D, f, eta, out)
        k = cfg["sweep_seeds"]; rows.append({"eta_db": eta, "occ_train": np.mean([d["Y"][d["trs"]].mean() for d in D.values()]), "occ_test": np.mean([d["Y"][d["tes"]].mean() for d in D.values()]),
                                             **{f"auroc_{n}": np.mean([auroc(y, f[n][i]["te"]) for i in range(len(k))]) for n in ("gem", "nhits")}})
        log(f"  {p}   eta {eta:g} dB: AUROC GEM {rows[-1]['auroc_gem']:.3f}, N-HiTS {rows[-1]['auroc_nhits']:.3f}")
    write_csv(os.path.join(out, "eta_forecast.csv"), rows)


# ==========================================================================
#                               TABLES AND FIGURES
# ==========================================================================
def read_csv(p):
    with open(p, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _style():
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    fam = next((x for x in ("Times New Roman", "Liberation Serif", "DejaVu Serif") if any(q.name == x for q in font_manager.fontManager.ttflist)), "serif")
    plt.rcParams.update({"font.family": fam, "font.size": 7.5, "axes.labelsize": 8, "legend.fontsize": 6.6, "lines.linewidth": 1.1, "lines.markersize": 3.6, "axes.grid": True, "grid.alpha": .3,
                         "grid.linestyle": "--", "grid.linewidth": .5, "savefig.bbox": "tight", "savefig.pad_inches": .01, "pdf.fonttype": 42, "mathtext.fontset": "stix", "legend.handlelength": 1.8})

def _marks(a, d, y):
    """Dashed vertical lines at the chronological training / validation / test boundaries, with labels at height y."""
    t = (d["t"] - d["t0"]) / 60; e = [(t[d["trs"][-1]] + t[d["vas"][0]]) / 2, (t[d["vas"][-1]] + t[d["tes"][0]]) / 2]
    for x in e:
        a.axvline(x, color="k", ls="--", lw=.8, zorder=5)
    for x, lab in ((e[0] / 2, "Training"), (sum(e) / 2, "Val."), ((e[1] + t[-1]) / 2, "Test")):
        a.text(x, y, lab, ha="center", va="top", fontsize=6.2, zorder=6)


def _occupancy(a, D, hm, ticks, every=14):
    for (b, d), c, m in zip(D.items(), ("#1f77b4", "#2ca02c", "#d62728", "#9467bd", "#8c564b"), "osD^v"):
        t = (d["t"] - d["t0"]) / 60; y = 100 * d["Y"].mean(1); r = np.array([y[max(0, i - 4):i + 5].mean() for i in range(len(y))])
        a.plot(t, y, color=c, lw=.4, alpha=.35); a.plot(t, r, color=c, marker=m, markevery=every, label=NAME.get(b, b))
    a.set_ylim(0, 100); a.set_yticks([0, 25, 50, 75, 100]); a.set_xlim(0, 51.5); a.set_xticks(ticks); a.set_xticklabels([hm(v) for v in ticks]); a.set_ylabel("Occupancy rate (%)")


def _clock(D):
    """Local-time axis shared by all panels: bands with a common time origin, tick positions (min) and tick labels."""
    t0 = min(d["t"][0] for d in D.values())
    return {b: {**d, "t0": t0} for b, d in D.items()}, [0, 13, 26, 39, 51], lambda v: time.strftime("%H:%M", time.gmtime(t0 + v * 60 + 30 - 4 * 3600))


def _spectrum(fig, ax, cax, D, hm, ticks, long_label=False):
    for k, (a, (b, d)) in enumerate(zip(ax, D.items())):
        t = (d["t"] - d["t0"]) / 60; te = np.r_[t[0], (t[1:] + t[:-1]) / 2, t[-1]]
        im = a.pcolormesh(d["edges"] / 1e6, te, d["E"], vmin=0, vmax=25, cmap="viridis", rasterized=True); a.invert_yaxis(); a.grid(False)
        a.set_yticks(ticks); a.set_yticklabels([hm(v) for v in ticks] if k == 0 else []); a.set_xlabel(f"Frequency (MHz)\n({'abcdef'[k]}) {NAME.get(b, b)}")
        a.set_xticks(np.linspace(*np.round(d["edges"][[0, -1]] / 1e6 + [8, -8], -1), 3))
    ax[0].set_ylabel("Local time"); cb = fig.colorbar(im, cax=cax, extend="both" if long_label else "neither"); cax.tick_params(labelsize=6.5)
    if long_label:                                                                  # colour scale clipped to 0-25 dB: arrows mark the saturated values
        cb.set_label("Excess power (dB)", fontsize=7, labelpad=3)
    else:
        cax.set_title("dB", fontsize=6.5, pad=2)


def fig_dataset(D, plt, out):
    """dataset.pdf: excess power of the used bands + occupancy rate over time.  occupancy_over_time.pdf: the last panel alone (one column)."""
    D, ticks, hm = _clock(D); n = len(D); fig = plt.figure(figsize=(7.1, 1.75)); w = .555 / n; h, y0 = .64, .26
    ax = [fig.add_axes([.055 + k * w, y0, w - .022, h]) for k in range(n)] + [fig.add_axes([.72, y0, .275, h])]; _spectrum(fig, ax[:-1], fig.add_axes([.055 + n * w - .012, y0, .008, h]), D, hm, ticks)
    _occupancy(ax[-1], D, hm, ticks); ax[-1].set_xlabel(f"Local time\n({'abcdef'[n]}) Occupancy rate"); ax[-1].legend(loc="upper left", framealpha=.85, edgecolor="none", borderpad=.2); fig.savefig(os.path.join(out, "dataset.pdf"), dpi=300); plt.close(fig)
    fig, a = plt.subplots(figsize=(3.45, 1.55)); _occupancy(a, D, hm, ticks); a.set_xlabel("Local time"); a.legend(loc="lower center", bbox_to_anchor=(.5, 1.), ncol=n, frameon=False)
    fig.savefig(os.path.join(out, "occupancy_over_time.pdf")); fig.savefig(os.path.join(out, "occupancy_over_time.png"), dpi=300); plt.close(fig)


def _cdf(a, V, bands, used, eta, count=True):
    """Empirical CDF of s | y = 1 with markers at the 5th, 50th and 95th percentile. Dashed: bands left out of the experiments."""
    sty = {"ISM_2400": ("#1f77b4", "o"), "UNII_1": ("#2ca02c", "s"), "UNII_3_5800": ("#d62728", "D"), "UNII_2A_DFS": ("#9467bd", "^"), "UNII_5_6E_EDGE": ("#8c564b", "v")}; Q = (.05, .5, .95); H = []
    for b in bands:
        x = V[b]; c, m = sty[b]; ls = "-" if b in used else "--"; a.step(np.r_[x[0], x], np.arange(len(x) + 1) / len(x), where="post", color=c, ls=ls, lw=1.2)
        a.plot(np.quantile(x, Q), Q, ls="", color=c, marker=m, markerfacecolor="white", markersize=4.5, zorder=4); H += a.plot([], [], color=c, ls=ls, marker=m, markerfacecolor="white", label=NAME[b] + (f" (n = {len(x)})" if count else ""))
    a.axvline(eta, color="k", ls=":", lw=.9); a.text(eta - .5, .5, f"$\\eta$ = {eta:g} dB", rotation=90, ha="right", va="center", fontsize=6.8)
    a.set_xlim(2, 45); a.set_ylim(0, 1.02); a.set_yticks([.05, .25, .5, .75, .95]); a.set_yticklabels(["0.05", "0.25", "0.50", "0.75", "0.95"]); a.set_ylabel("Empirical CDF"); return H


def fig_combined(D, V, bands, used, eta, plt, path):
    """One two-column figure: (a)-(c) excess power, (d) occupancy rate over time with the chronological split, (e) CDF of the strength given occupancy."""
    D, ticks, hm = _clock(D); n = len(D); L = "abcdefgh"; fig = plt.figure(figsize=(7.1, 1.85)); w, h, y0 = .435 / n, .60, .25
    ax = [fig.add_axes([.052 + k * w, y0, w - .016, h]) for k in range(n)]; _spectrum(fig, ax, fig.add_axes([.052 + n * w - .009, y0, .007, h]), D, hm, ticks, True)
    for a, (b, d) in zip(ax, D.items()):
        f = np.round(d["edges"][[0, -1]] / 1e6 + [12, -12], -1); a.set_xticks(f); a.set_xlabel(a.get_xlabel().replace("Frequency (MHz)", "Freq. (MHz)"))
    o = fig.add_axes([.594, y0, .158, h]); _occupancy(o, D, hm, ticks, 24); _marks(o, next(iter(D.values())), 114); o.set_ylim(0, 117); o.set_xticks(ticks[::2]); o.set_xticklabels([hm(v) for v in ticks[::2]]); o.set_ylabel("Occupancy rate (%)", labelpad=1); o.set_xlabel(f"Local time\n({L[n]}) Occupancy rate")
    c = fig.add_axes([.815, y0, .172, h]); H = _cdf(c, V, bands, used, eta, count=False); c.set_xlim(0, 45); c.set_xticks([0, 10, 20, 30, 40]); c.set_ylabel("Empirical CDF", labelpad=1); c.set_xlabel(f"Excess power (dB)\n({L[n + 1]}) Conditional strength CDF")
    fig.legend(handles=H, loc="lower center", bbox_to_anchor=(.768, y0 + h + .005), ncol=len(H), frameon=False, columnspacing=.9, handletextpad=.35, handlelength=1.6); fig.savefig(path, dpi=300); plt.close(fig)


def strength_persistence(cfg, out):
    """Does the strength of an occupied sub-channel at sweep t say anything about its strength at a later sweep?
    (a) correlation of s_t and s_{t+k} for pairs of occupied sweeps of the same sub-channel, raw and after removing the
        training median of the sub-channel; share of pairs within 3 dB, compared with two independent draws of the same sub-channel.
    (b) one-sweep-ahead CRPS (dB) on the test pairs of three strength distributions built from the training period as in TIDE:
        8 training quantiles; TIDE's mixture with the 4 observation-conditioned atoms; s_t + 8 quantiles of the change."""
    D = build_data(cfg); rng = np.random.default_rng(cfg["seed"]); rows, pred = [], []
    lv8, lv4 = (np.arange(8) + .5) / 8, (np.arange(4) + .5) / 4
    def crps(x, w, y):
        return (w * np.abs(x - y[:, None])).sum(1) - .5 * (w[:, :, None] * w[:, None, :] * np.abs(x[:, :, None] - x[:, None, :])).sum((1, 2))
    def pairs(d, idx, k):
        S = set(idx.tolist()); a = np.array([i for i in idx if i + k in S], int); Y = d["Y"] > .5; ok = Y[a] & Y[a + k]; r, c = np.nonzero(ok)
        return d["E"][a][r, c], d["E"][a + k][r, c], c
    log("\n[strength persistence]  pairs of occupied sweeps of the same sub-channel")
    for b, d in D.items():
        E, Y, tr = d["E"], d["Y"] > .5, d["trs"]; Er, Yr = E[tr], Y[tr]
        med = np.array([np.median(Er[Yr[:, c], c]) if Yr[:, c].sum() >= 8 else np.nan for c in range(cfg["C"])])
        ind = np.concatenate([np.abs(rng.choice(Er[Yr[:, c], c], 500) - rng.choice(Er[Yr[:, c], c], 500)) <= 3 for c in range(cfg["C"]) if Yr[:, c].sum() > 3])
        for per, idx in (("training", tr), ("entire record", np.arange(len(d["t"])))):
            for k in (1, 2, 3, 6):
                x, y, c = pairs(d, idx, k); ok = ~np.isnan(med[c]); n = len(x)
                cor = lambda u, v: float(np.corrcoef(u, v)[0, 1]) if len(u) > 9 else float("nan"); rk = lambda u: np.argsort(np.argsort(u))
                rows.append({"band": b, "period": per, "lag_sweeps": k, "lag_s": k * float(np.median(np.diff(d["t"]))), "pairs": n, "pearson": cor(x, y), "spearman": cor(rk(x), rk(y)) if n > 9 else float("nan"),
                             "pearson_deviation_from_subchannel_median": cor(x[ok] - med[c[ok]], y[ok] - med[c[ok]]), "share_within_3db": float(np.mean(np.abs(y - x) <= 3)) if n else float("nan"), "share_within_3db_independent": float(ind.mean())})
                r = rows[-1]; log(f"  {b:<14s} {per:<13s} lag {k} ({r['lag_s']:3.0f} s)  n {n:5d}  r {r['pearson']:+.2f}  Spearman {r['spearman']:+.2f}  r of deviations {r['pearson_deviation_from_subchannel_median']:+.2f}  within 3 dB {r['share_within_3db']:.2f} (independent {r['share_within_3db_independent']:.2f})")
        H = np.stack([np.quantile(Er[Yr[:, c], c] if Yr[:, c].sum() >= 8 else Er[Yr], lv8) for c in range(cfg["C"])])
        a = tr[:-1][np.diff(tr) == 1]; ok = Y[a] & Y[a + 1]; dE = (E[a + 1] - E[a])[ok]; k3 = np.abs(dE) <= 3; p = float(k3.mean()); res = np.quantile(dE[k3], lv4); rall = np.quantile(dE, lv8)
        s0, s1, c = pairs(d, d["tes"], 1); n = len(s1)
        if n:
            r = {"band": b, "test_pairs": n, "persistence_weight_p": p, "crps_training_quantiles_db": crps(H[c], np.full((n, 8), 1 / 8), s1).mean(),
                 "crps_tide_mixture_db": crps(np.c_[H[c], s0[:, None] + res], np.c_[np.full((n, 8), (1 - p) / 8), np.full((n, 4), p / 4)], s1).mean(),
                 "crps_latest_plus_change_db": crps(s0[:, None] + rall, np.full((n, 8), 1 / 8), s1).mean(), "mae_persistence_db": float(np.abs(s1 - s0).mean())}
            pred.append(r); log(f"  {b:<14s} test CRPS (dB): training quantiles {r['crps_training_quantiles_db']:.2f} | TIDE mixture {r['crps_tide_mixture_db']:.2f} | latest + change {r['crps_latest_plus_change_db']:.2f} | persistence MAE {r['mae_persistence_db']:.2f}   (n {n}, p {p:.2f})")
    write_csv(os.path.join(out, "strength_persistence.csv"), rows); write_csv(os.path.join(out, "strength_prediction.csv"), pred)


def stage_strength(cfg, plt, out):
    """Empirical CDF of the received strength of occupied sub-channels, s | y = 1, per band, with the 5th, 50th and 95th percentile.
    strength_cdf.pdf: the bands of the experiments; strength_cdf_all_candidates.pdf: also the bands with (almost) no training occupancy.
    dataset_and_strength_cdf*.pdf: the same CDF as panel (e) next to the panels of dataset.pdf."""
    D = build_data(cfg, bands=cfg["bands"]); used = list(build_data(cfg)); Q = (.05, .5, .95); rows = []; V = {}
    for b, d in D.items():
        r = {"band": b, "used": b in used}
        for lab, i in (("", np.arange(len(d["t"]))), ("train_", d["trs"]), ("test_", d["tes"])):
            e = d["E"][i][d["Y"][i] > .5]; r[f"{lab}samples"] = len(e); r.update({f"{lab}p{int(100 * q)}_db": float(np.quantile(e, q)) if len(e) else "" for q in Q})
            if not lab:
                V[b] = np.sort(e); r.update({"p95_minus_p5_db": r["p95_db"] - r["p5_db"], "mean_db": e.mean(), "std_db": e.std()})
        rows.append(r); log(f"  s | y = 1  {b:<16s} n = {r['samples']:5d}   p5 / p50 / p95 = {r['p5_db']:.1f} / {r['p50_db']:.1f} / {r['p95_db']:.1f} dB")
    write_csv(os.path.join(out, "strength_percentiles.csv"), rows)
    with open(os.path.join(out, "tables", "tab_strength.tex"), "w") as fh:
        fh.write("% band & occupied samples & 5th & 50th & 95th percentile of s given y = 1 (dB)\n" + "".join(f"{NAME[r['band']].replace(' GHz', chr(92) + ',GHz')} & {r['samples']} & {r['p5_db']:.1f} & {r['p50_db']:.1f} & {r['p95_db']:.1f} \\\\\n" for r in rows))
    E = build_data(cfg)
    for name, bands in (("strength_cdf", used), ("strength_cdf_all_candidates", list(D))):
        fig, a = plt.subplots(figsize=(3.45, 1.75)); _cdf(a, V, bands, used, cfg["eta_db"]); a.set_xlabel("Excess power $s$ of occupied sub-channels (dB)"); a.legend(loc="lower right", frameon=False)
        fig.savefig(os.path.join(out, "figures", name + ".pdf")); plt.close(fig); fig_combined(E, V, bands, used, cfg["eta_db"], plt, os.path.join(out, "figures", name.replace("strength", "dataset_and_strength") + ".pdf"))



def _fig_reduced(R, models, st, plt, path, size, ncol, wspace):
    """AUROC and Brier score vs. share of training data; axes from 0 to 100 % and between multiples of the tick step around all bars."""
    fig, ax = plt.subplots(1, 2, figsize=size); fig.subplots_adjust(wspace=wspace)
    for a, k, lab, step in ((ax[0], "auroc", "AUROC", .05), (ax[1], "brier", "Brier score", .025)):
        ext = []
        for m in models:
            q = sorted((float(r["fraction"]), float(r[k]), float(r[k + "_std"])) for r in R if r["model"] == m)
            if q:
                c, mk = st[m]; a.errorbar([100 * x[0] for x in q], [x[1] for x in q], [x[2] for x in q], color=c, marker=mk, capsize=2, label=LABEL[m],
                                          zorder=4 if m == "gem" else 2, clip_on=False, ls="--" if m in ("hist_rate", "window_mean", "persistence") else "-")
                ext += [x[1] - x[2] for x in q] + [x[1] + x[2] for x in q]
        lo, hi = np.floor(min(ext) / step + 1e-9) * step, np.ceil(max(ext) / step - 1e-9) * step
        a.set_ylim(lo, hi); a.set_yticks(np.round(np.arange(lo, hi + step / 2, step), 3))
        a.yaxis.set_major_formatter(plt.FormatStrFormatter("%.2f" if step >= .05 else "%.3f"))
        a.set_xlim(0, 100); a.set_xticks([0, 25, 50, 75, 100])
        a.set_ylabel(lab, labelpad=1); a.set_xlabel(f"Training data (%)\n({'ab'[a is ax[1]]}) {lab}")
    h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=ncol, frameon=False, bbox_to_anchor=(.5, .93 if ncol <= 3 else .92), columnspacing=.8, handletextpad=.3)
    fig.savefig(path); plt.close(fig)

def stage_tables(cfg, out):
    T_, G_ = os.path.join(out, "tables"), os.path.join(out, "figures"); os.makedirs(T_, exist_ok=True); os.makedirs(G_, exist_ok=True); num = lambda v, n: f"{float(v):.{n}f}"; has = lambda n: os.path.isfile(os.path.join(out, n))
    if has("bands_overview.csv"):
        with open(os.path.join(T_, "tab_occupancy.tex"), "w") as fh:
            fh.write("% band & sweeps & training occupancy (%) & test occupancy (%) & change (points)\n" + "".join(f"{NAME[r['band']].replace(' GHz', chr(92) + ',GHz')} & {r['sweeps']} & {100 * float(r['occ_train']):.1f} & {100 * float(r['occ_test']):.1f} & ${100 * float(r['occ_change']):+.1f}$ \\\\\n" for r in read_csv(os.path.join(out, "bands_overview.csv"))))
    if has("forecast.csv") and has("cost_forecast.csv"):
        cost = {r["model"]: r for r in read_csv(os.path.join(out, "cost_forecast.csv"))}; f = {r["model"]: r for r in read_csv(os.path.join(out, "forecast.csv"))}; T = []
        for grp in (["persistence", "hist_rate", "nhits", "spectrumfm", "itransformer", "patchtst", "biconvlstm"], ["best_expert", "uniform", "gem_static", "gem_nodrift", "gem"]):
            for n in (x for x in grp if x in f):
                c = cost.get("gem" if n == "gem_nodrift" else n); p, m = (f"{float(c['params']) / 1e3:.1f}", num(c["mflops"], 2)) if c else ("--", "--"); q = LABEL[n] + (f" ({f[n]['selected']})" if n == "best_expert" else "")
                b = (lambda x: f"\\textbf{{{x}}}") if n == "gem" else (lambda x: x); T.append(f"{b(q)} & {num(f[n]['auroc'], 3)} & {num(f[n]['brier'], 3)} & {p} & {m} \\\\")
            T.append("\\midrule")
        open(os.path.join(T_, "tab_forecasting.tex"), "w").write("% method & AUROC & Brier & params (k) & MFLOPs\n" + "\n".join(T[:-1]) + "\n")
    if has("cv_forecast_summary.csv"):
        with open(os.path.join(T_, "tab_forecasting_4fold.tex"), "w") as fh:
            fh.write("% method & AUROC, mean of the folds (std over folds) & Brier (std over folds)\n" + "".join(f"{r['label']} & {float(r['auroc']):.3f} ({float(r['auroc_std_folds']):.3f}) & {float(r['brier']):.3f} ({float(r['brier_std_folds']):.3f}) \\\\\n" for r in read_csv(os.path.join(out, "cv_forecast_summary.csv"))))
    try:
        import matplotlib
        matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except ImportError:
        log("matplotlib missing: figures skipped"); return
    _style(); fig_dataset(build_data(cfg), plt, G_); stage_strength(cfg, plt, out); strength_persistence(cfg, out)
    st = {"gem": ("#d62728", "o"), "nhits": ("#1f77b4", "s"), "spectrumfm": ("#ff7f0e", "^"), "itransformer": ("#2ca02c", "D"), "patchtst": ("#9467bd", "v"), "biconvlstm": ("#8c564b", "P"), "hist_rate": ("#555555", "x"),
          "persistence": ("#17becf", "*"), "window_mean": ("#bcbd22", "h")}
    if has("window_study.csv"):
        R = read_csv(os.path.join(out, "window_study.csv")); fig, ax = plt.subplots(1, 2, figsize=(3.45, 1.3), sharey=True)
        for a, key, fix, val, lab in ((ax[0], "W", "H", cfg["H"], f"Window W (H = {cfg['H']})\n(a)"), (ax[1], "H", "W", cfg["W"], f"Horizon H (W = {cfg['W']})\n(b)")):
            for m in cfg["window_models"]:
                q = sorted((int(r[key]), float(r["val_auroc"]), float(r["val_auroc_std"])) for r in R if r["model"] == m and int(r[fix]) == val); a.errorbar([x[0] for x in q], [x[1] for x in q], [x[2] for x in q], color=st[m][0], marker=st[m][1], capsize=2, label=LABEL[m])
            a.set_xlabel(lab); a.set_xticks(sorted({int(r[key]) for r in R if int(r[fix]) == val}))
        ax[0].set_ylabel("Validation AUROC"); ax[0].legend(frameon=False); fig.subplots_adjust(wspace=.08); fig.savefig(os.path.join(G_, "window_study.pdf")); plt.close(fig)
    if has("reduced_data.csv"):                                                     # (a) AUROC and (b) Brier vs. share of training data, mean +- std over seeds
        R = [r for r in read_csv(os.path.join(out, "reduced_data.csv")) if r["training"] == "supervised"]
        _fig_reduced(R, ["gem", "nhits", "hist_rate"], st, plt, os.path.join(G_, "reduced_data.pdf"), (3.45, 1.45), 3, .5)
        allm = ["gem"] + [m for m in cfg["models"] if m != "gem"] + ["hist_rate", "window_mean", "persistence"]
        if len({r["model"] for r in R} & set(allm)) > 3:
            _fig_reduced(R, allm, st, plt, os.path.join(G_, "reduced_data_all_models.pdf"), (7.16, 2.4), 9, .2)
    log(f"\n[tables] {T_}  [figures] {G_}")


def main():
    global _LOG
    ap = argparse.ArgumentParser(); ap.add_argument("--data"); ap.add_argument("--out"); ap.add_argument("--device"); ap.add_argument("--labels", choices=["corrected", "defined"]); ap.add_argument("--quick", action="store_true")
    ap.add_argument("--stage", default="all", help="all or a comma list of data,verify,forecast,cv,window,reduced,tables"); a = ap.parse_args(); cfg = dict(CONFIG)
    if a.quick:
        cfg.update(QUICK); cfg["out"] += "_quick"
    for k in ("data", "out", "device", "labels"):
        if getattr(a, k):
            cfg[k] = getattr(a, k)
    if cfg["labels"] == "defined" and not a.out:
        cfg["out"] += "_labels_as_defined"
    out = cfg["out"]; os.makedirs(out, exist_ok=True); _LOG = open(os.path.join(out, "run_log.txt"), "a", encoding="utf-8")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu") if cfg["device"] == "auto" else torch.device(cfg["device"])
    log(f"\n==== {time.strftime('%Y-%m-%d %H:%M:%S')}  device {dev}  out {out}"); st = Store(cfg, out); S = ["data", "verify", "forecast", "cv", "window", "reduced", "tables"] if a.stage == "all" else a.stage.split(",")
    json.dump(cfg, open(os.path.join(out, "config_used.json"), "w"), indent=1, default=str)
    if "data" in S: stage_data(cfg, out)
    if "verify" in S and not stage_verify(cfg, out): sys.exit("leakage check failed")
    if "forecast" in S: stage_forecast(cfg, st, dev, out); stage_cost(cfg, out); stage_export(cfg, st, dev, out)
    if "cv" in S: stage_cv(cfg, st, dev, out)
    if "window" in S: stage_window(cfg, st, dev, out)
    if "reduced" in S: stage_reduced(cfg, st, dev, out)
    if "tables" in S: stage_tables(cfg, out)


if __name__ == "__main__":
    main()
