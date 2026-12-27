#!/usr/bin/env python3
r"""
dyspan_sharing.py -- STEP 2 of 2: adaptive spectrum sharing (TIDE) of
  "Forecast and Share: Lightweight Occupancy Prediction and Adaptive Spectrum Sharing on Real-World RF Measurements"
(no sensing stage, no federated learning).
==================================================================================================
INPUT     sharing_input_eta6.npz (and eta3 / eta9) written by dyspan_forecasting.py: labels, excess power, split and the
          GEM / N-HiTS forecasts of every seed. The raw PSD data are not needed here.
          sharing_input_fold1..4.npz (same script, stage cv): the four folds of the blocked cross-validation.
NETWORK   K = 48 SU links in 15 x 15 m; path-loss exponent 3, 4 dB shadowing, 40 dB SNR at 1 m; one PU receiver at the
          centre of the area, common to all sub-channels. 30 network realisations x all test slots, identical for every method.
          Gains are frequency-flat, constant over the test period of a realisation and known without error to the methods that
          use them: g_kk all; g_jk all except AdapShare (ranks links by g_kk); g_k^PU TIDE, matched-objective baseline, DQN-DSS. --stage sweeps also runs
          TIDE, the matched-objective baseline and BLAST with erroneous gains.
PU LINK   rho_PU = rho_SU 10^(Delta/10), Delta ~ N(0, (4 sqrt 2)^2 dB) per sub-channel, band and realisation. No method except the
          perfect-information reference knows Delta; TIDE knows its distribution (15 atoms), the matched-objective baseline assumes Delta = 0.
          Violation: y = 1, rho_PU >= gamma and rho_PU / (1 + I_PU) < gamma, gamma = 3 dB.
          Violation rate = violations / occupied sub-channels with a feasible PU link.
METHODS   LBT, BLAST, DQN-DSS, AdapShare, matched-objective baseline (same utility, gains, power set and planner as TIDE, but the
          GEM forecast as belief, one strength value and Delta = 0), TIDE and its ablations, perfect-information reference.
COST      FLOPs per decision by component: forecaster, per-sweep statistics (fusion, Markov counts, expert weights, strength
          atoms), atom combination, greedy allocation, local search; element-wise operations included.

USAGE     python dyspan_sharing.py                      # everything; finished units are cached and resumed
          python dyspan_sharing.py --stage share        # stages: share | cv | sweeps | sweeps_all | tables
          python dyspan_sharing.py --input DIR --out DIR --device cpu|cuda
          python dyspan_sharing.py --quick              # smoke test; reads dyspan_forecasting_results_quick
OUTPUT    sharing.csv, sharing_per_band.csv, cv_sharing.csv (every fold), cv_sharing_summary.csv (mean of the folds), cost_sharing.csv, sweeps.csv (mu, collision price, Delta, gain error, eta),
          sweeps_all.csv (every method),
          tables/tab_sharing_mu10.tex, tab_sharing_mu30.tex and their *_4fold.tex versions, figures/tradeoff_robustness.pdf, figures/tradeoff_robustness_all_methods.pdf
"""
from __future__ import annotations
import argparse, copy, csv, hashlib, json, math, os, sys, time
from typing import Dict
import numpy as np
try:
    import torch, torch.nn as nn, torch.nn.functional as F
except ImportError:
    sys.exit("PyTorch is required:  pip install torch")

HERE = os.path.dirname(os.path.abspath(__file__))
INPUT_CANDIDATES = [os.path.join(HERE, "dyspan_forecasting_results"), HERE, os.getcwd(), os.path.join(os.getcwd(), "dyspan_forecasting_results")]
CONFIG: Dict = {
    "input": "", "out": os.path.join(HERE, "dyspan_sharing_results"), "device": "auto", "seed": 20260807,      # eta, C, W, H come from the input file
    # ---- secondary network
    "K": 48, "area": 15.0, "dist": (2.0, 8.0), "pl_exp": 3.0, "shadow_db": 4.0, "snr_ref_db": 40.0,
    "n_real": 30, "gamma_db": 3.0, "table_mu": [10.0, 30.0], "levels": (0.03, 0.1, 0.3, 1.0), "passes": 2,
    # PU receiver: Delta = difference of two independent shadowing terms (sensor path, PU link)
    "delta_std": 4.0 * math.sqrt(2.0), "delta_atoms": 15,
    # ---- TIDE
    "w0": (0.7, 0.1, 0.1, 0.1), "share": 0.02, "kappa": 20.0, "q_atoms": 8, "r_atoms": 4,
    # ---- baselines
    "rl_seeds": [0, 1, 2], "dqn_episodes": 1200, "ppo_steps": 1500, "lbt_price": 2.0,
    "price_grid": [0.0, 1.0, 1.5, 2.0, 3.0, 5.0, 7.0, 10.0, 14.0, 20.0, 40.0],   # collision price of BLAST, selected on the validation slots for every mu
    "cv_seeds": 3, "cv_rl_seeds": [0],           # 4-fold: forecaster seeds and RL seeds per fold; every fold has its own networks, Delta and RL seed
    # ---- sweeps
    "mu_sweep": [0.0, 1.0, 2.0, 3.0, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 70.0, 100.0],
    # PU receiver SNR mismatch actually realised (the policies keep their own assumption): zero, random N(0, delta_std^2),
    # and a systematic offset (dB) on top of the random part
    "mismatch_offsets": [-9.0, -6.0, -3.0, 0.0, 3.0, 6.0, 9.0], "gain_error_sweep": [0.0, 3.0, 6.0], "eta_sweep": [3.0, 9.0], "sweep_seeds": [0, 1, 2], "boot": 2000,
    "weight_grid_step": 0.05,                    # validation-selected fixed expert weights: grid on the simplex
    # stage sweeps_all (figure with every method): the learned baselines are retrained for each mu of rl_mu_sweep
    "rl_mu_sweep": [0.0, 5.0, 10.0, 20.0, 30.0, 50.0, 100.0], "rl_sweep_seeds": [0],
}
QUICK = {"n_real": 2, "rl_seeds": [0], "dqn_episodes": 3, "ppo_steps": 10, "mu_sweep": [0.0, 10.0], "price_grid": [2.0, 7.0],
         "mismatch_offsets": [0.0, 6.0], "gain_error_sweep": [3.0], "eta_sweep": [9.0], "sweep_seeds": [0], "boot": 50, "cv_seeds": 1,
         "rl_mu_sweep": [10.0], "rl_sweep_seeds": [0]}
MATCHED, ORACLE, TIDE = "Matched-objective baseline", "Perfect-information reference", "TIDE + GEM"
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


def lg(p):
    return torch.logit(p.clamp(1e-3, 1 - 1e-3))


# ==========================================================================
#                      INPUT FROM dyspan_forecasting.py
# ==========================================================================
def find_input(cfg, eta="6"):
    for p in ([cfg["input"]] if cfg["input"] else INPUT_CANDIDATES):
        p = os.path.dirname(p) if p.endswith(".npz") else p; q = os.path.join(p, f"sharing_input_{eta if eta.startswith('fold') else 'eta' + eta}.npz")
        if os.path.isfile(q):
            return q
    return None


def load_input(path):
    """-> D {band: labels, excess power, split, windows}, forecasts {name: [ {tr, va, te} per seed ]}, meta, content hash."""
    with np.load(path) as z:
        z = {k: z[k] for k in z.files}
    meta = json.loads(str(z["meta"])); h = hashlib.sha1(); [h.update(k.encode() + np.ascontiguousarray(z[k]).tobytes()) for k in sorted(z) if k != "meta"]; D = {}
    for b in meta["bands"]:
        d = {k: z[f"{b}/{k}"] for k in ("E", "Y", "t", "trs", "vas", "tes")}; W, H = meta["W"], meta["H"]; w = {}
        for k in ("tr", "va", "te"):
            s = z[f"{b}/start_{k}"]; i, o = s[:, None] + np.arange(W), s[:, None] + W + np.arange(H)
            w[k] = {"Xb": d["Y"][i], "Ei": d["E"][i], "Y": d["Y"][o], "Eo": d["E"][o], "start": s, "sid": np.full(len(s), len(D))}
        D[b] = {**d, "w": w, "sid": len(D)}
    return D, {n: [{k: z[f"fc/{n}/{i}/{k}"] for k in ("tr", "va", "te")} for i in range(m)] for n, m in meta["seeds"].items()}, meta, h.hexdigest()[:8]


def sweep_stats(Y, idx):
    """Counts of Eq. (4) and of the transitions over the given sweeps (each sweep once)."""
    idx = np.sort(idx); y = Y[idx]
    a, b = y[:-1], y[1:]
    adj = (np.diff(idx) == 1)[:, None]
    return {"occ": y.sum(0), "cnt": np.full(y.shape[1], float(len(y))), "t01": ((1 - a) * b * adj).sum(0),
            "n0": ((1 - a) * adj).sum(0), "t10": (a * (1 - b) * adj).sum(0), "n1": (a * adj).sum(0)}


class Store:
    """Finished units: <out>/parts_<fingerprint of the settings and of the input>/<name>.npz"""
    KEYS = ("seed", "K", "area", "dist", "pl_exp", "shadow_db", "snr_ref_db", "n_real", "gamma_db", "levels", "passes", "delta_std", "delta_atoms", "w0",
            "share", "kappa", "q_atoms", "r_atoms", "dqn_episodes", "ppo_steps", "lbt_price")

    def __init__(self, cfg, out, content):
        fp = hashlib.sha1((json.dumps({k: cfg[k] for k in self.KEYS}, default=str) + content).encode()).hexdigest()[:8]
        self.dir = os.path.join(out, "parts_" + fp); os.makedirs(self.dir, exist_ok=True)

    def get(self, name, fn):
        p = os.path.join(self.dir, name + ".npz")
        if os.path.isfile(p):
            with np.load(p) as z:
                return {k: z[k] for k in z.files}
        t0 = time.time(); r = fn(); tmp = p[:-4] + f".tmp{os.getpid()}.npz"; np.savez_compressed(tmp, **r); os.replace(tmp, p); log(f"    {name:<46s} {time.time() - t0:6.1f} s")
        return r


# ==========================================================================
#                     SECONDARY NETWORK AND PU PROTECTION  (Sec. V-A)
# ==========================================================================
def topologies(rng, n, cfg):
    """G[n,K,K] tx j -> rx k, Gpu[n,K] tx k -> PU receiver at the centre of the area; noise power = 1."""
    K, A = cfg["K"], cfg["area"]
    tx = rng.uniform(0, A, (n, K, 2)); d = rng.uniform(*cfg["dist"], (n, K)); th = rng.uniform(0, 2 * np.pi, (n, K))
    rx = np.clip(tx + d[..., None] * np.stack([np.cos(th), np.sin(th)], -1), 0, A)
    gain = lambda D: 10 ** ((cfg["snr_ref_db"] - 10 * cfg["pl_exp"] * np.log10(np.maximum(D, .5)) + rng.normal(0, cfg["shadow_db"], D.shape)) / 10)
    G = gain(np.linalg.norm(tx[:, :, None] - rx[:, None], axis=-1)); Gpu = gain(np.linalg.norm(tx - A / 2, axis=-1))
    return G.astype(np.float32), Gpu.astype(np.float32)


def lin(e):
    return np.maximum(10. ** (np.asarray(e, float) / 10.) - 1., 0.).astype(np.float32)


def normal_atoms(n, std, mean=0.):
    """n equally likely atoms of N(mean, std^2) (quantile mid-points)."""
    if std == 0:
        return np.array([mean]), np.ones(1)
    from statistics import NormalDist
    return np.array([NormalDist(mean, std).inv_cdf((i + .5) / n) for i in range(n)]), np.full(n, 1. / n)


class Planner:
    """Maximises J of Eq. (24) by greedy placement (strongest direct gain first) and best-response passes.
    Every quantity is exact under the discrete model: own expected rate, rate removed from co-channel links,
    change of the expected violations. Batch of B independent slots."""

    def __init__(self, G, Gpu, q, X, w, n0, dl, dw, cfg, mu):
        self.G, self.Gpu, self.q, self.X, self.w, self.n0, self.mu, self.cfg = G, Gpu, q, X, w, n0, mu, cfg
        B, K, _ = G.shape; C = q.shape[1]; dev = G.device
        self.B, self.K, self.C, self.dev, self.ar = B, K, C, dev, torch.arange(B, device=dev)
        self.S = torch.diagonal(G, dim1=1, dim2=2); self.Gx = G * (1 - torch.eye(K, device=dev))
        gam = 10 ** (cfg["gamma_db"] / 10)
        rpu = (X[..., None] * (10 ** (dl / 10))).flatten(2); ww = (w[..., None] * dw).flatten(2)     # Eq. (21)
        ok = rpu >= gam                                                            # feasible PU link, Eq. (13)
        th = torch.where(ok, rpu / gam - 1, torch.full_like(rpu, 1e9)); ww = ww * ok
        th, o = th.sort(-1); self.th = th.contiguous()                             # violated iff I_PU > rho/gamma - 1
        self.cw = F.pad(torch.gather(ww, 2, o).cumsum(-1), (1, 0))
        self.ch = torch.full((B, K), C, device=dev); self.P = torch.zeros(B, K, device=dev)
        self.I = torch.zeros(B, K, C, device=dev); self.Ipu = torch.zeros(B, C, device=dev)
        self.lv = torch.tensor((0.,) + tuple(cfg["levels"]), device=dev)

    def vp(self, I):
        return self.q[..., None] * torch.gather(self.cw, 2, torch.searchsorted(self.th, I.contiguous()))

    @staticmethod
    def rate(S, I, q, n0, X, w):
        return (1 - q) * torch.log2(1 + S / (n0 + I)) + q * (w * torch.log2(1 + S[..., None] / (1 + X + I[..., None]))).sum(-1)

    def respond(self, k):
        lv, ar, C = self.lv, self.ar, self.C
        Sk, Ik = self.S[ar, k], self.I[ar, k]
        own = self.rate(Sk[:, None, None] * lv[1:], Ik[..., None].expand(-1, -1, len(lv) - 1), self.q[..., None], self.n0[..., None],
                        self.X[:, :, None], self.w[:, :, None])                    # Eq. (22)
        j = self.ch.clamp(max=C - 1); on = self.ch < C; b = ar[:, None]
        Ij = torch.gather(self.I, 2, j[..., None])
        r = self.rate((self.P * self.S)[..., None], Ij + self.G[ar, k][..., None] * lv, self.q[b, j][..., None], self.n0[b, j][..., None],
                      self.X[b, j][:, :, None], self.w[b, j][:, :, None])
        loss = (r[..., :1] - r[..., 1:]) * on[..., None]
        harm = torch.zeros_like(own).scatter_add_(1, j[..., None].expand_as(loss), loss)
        v = self.vp(self.Ipu[..., None] + self.Gpu[ar, k][:, None, None] * lv)     # Eq. (23)
        val = own - harm - self.mu * (v[..., 1:] - v[..., :1])
        best, i = val.flatten(1).max(1); c, l = i // (len(lv) - 1), i % (len(lv) - 1)
        self.set(k, c, lv[l + 1], best > 0)

    def set(self, k, c, p, m):
        b, k, c, p = self.ar[m], k[m], c[m], p[m]
        self.ch[b, k] = c; self.P[b, k] = p
        self.I[b, :, c] += p[:, None] * self.Gx[b, k]; self.Ipu[b, c] += p * self.Gpu[b, k]

    def clear(self, k):
        m = self.ch[self.ar, k] < self.C; b, kk = self.ar[m], k[m]; c, p = self.ch[b, kk], self.P[b, kk]
        self.I[b, :, c] = (self.I[b, :, c] - p[:, None] * self.Gx[b, kk]).clamp(min=0)
        self.Ipu[b, c] = (self.Ipu[b, c] - p * self.Gpu[b, kk]).clamp(min=0)
        self.ch[self.ar, k] = self.C; self.P[self.ar, k] = 0.

    def solve(self, passes):
        o = torch.argsort(-self.S, 1)
        for i in range(self.K):
            self.respond(o[:, i])
        for _ in range(passes):
            for i in range(self.K):
                self.clear(o[:, i]); self.respond(o[:, i])
        return self.ch, self.P


def outcome(ch, pw, y, rsu, rpu, G, Gpu, cfg, mu):
    """Realised rates (Eq. 10), PU violations (Eq. 13) and utility (Eq. 14)."""
    C = y.shape[1]; on = (ch < C) & (pw > 0); c = ch.clamp(max=C - 1); K = ch.shape[1]
    A = F.one_hot(c, C).float() * on[..., None]; p = pw * on
    I = ((A @ A.transpose(1, 2)) * (1 - torch.eye(K, device=G.device)) * p[..., None] * G).sum(1)
    r = torch.log2(1 + p * torch.diagonal(G, dim1=1, dim2=2) / (1 + torch.gather(rsu, 1, c) + I)) * on
    Ipu = torch.einsum("bkc,bk->bc", A, p * Gpu); gam = 10 ** (cfg["gamma_db"] / 10)
    busy = y > .5; feas = busy & (rpu >= gam); viol = feas & (rpu / (1 + Ipu) < gam); hit = A.sum(1) > 0
    sr = r.sum(1); nv = viol.float().sum(1)
    return {"utility": sr - mu * nv, "sum_rate": sr, "viol": nv, "protected": feas.float().sum(1), "busy": busy.float().sum(1),
            "hit_busy": (hit & busy).float().sum(1), "hit_idle": (hit & ~busy).float().sum(1), "idle": (~busy).float().sum(1),
            "active": on.float().sum(1)}


# ==========================================================================
#                       TIDE: BELIEFS AND STRENGTH ATOMS  (Sec. V-B, V-C)
# ==========================================================================
def fusion_fit(ph, y0, e0, y, eta, dev, steps=300):
    """Logistic fusion, 36 parameters per band: weights of the forecast logit, the sensed state, its
    margin and an offset, plus one bias per sub-channel."""
    t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=dev)
    f = lambda ph, y0, e0: torch.stack([lg(t(ph)), 2 * t(y0) - 1, ((t(e0) - eta) / 10).clamp(-2, 4), torch.ones_like(t(ph))], -1)
    w = torch.tensor([1., 0., 0., 0.], device=dev, requires_grad=True); b = torch.zeros(y.shape[1], device=dev, requires_grad=True)
    op = torch.optim.Adam([w, b], lr=.05); X, Y = f(ph, y0, e0), t(y)
    for _ in range(steps):
        op.zero_grad(); F.binary_cross_entropy_with_logits((X * w).sum(-1) + b, Y).backward(); op.step()
    return lambda ph, y0, e0: torch.sigmoid((f(ph, y0, e0) * w).sum(-1) + b).detach().cpu().numpy()


def _online(fused, fc_s, y0, a, b, cfg, mode, wt):
    """Experts 1-4 over a sequence of sweeps (chain starts from the training counts); mode tide: Eq. (17)-(18) weight updates."""
    k = cfg["kappa"]; n0, n1 = np.full(a.shape, k), np.full(a.shape, k); n01, n10 = k * a, k * b
    w0 = np.array(cfg["w0"]); out, Z, prev = [], [], None
    for n in range(len(y0)):
        y = y0[n]
        if n:                                                                       # one new sensed transition
            p = y0[n - 1]; n0 += 1 - p; n01 += (1 - p) * y; n1 += p; n10 += p * (1 - y)
            if mode == "tide":
                L = -(y[:, None] * np.log(prev) + (1 - y[:, None]) * np.log(1 - prev)).sum(0)
                v = wt * np.exp(-(L - L.min())); wt = (1 - cfg["share"]) * v / v.sum() + cfg["share"] * w0
        aa, bb = n01 / n0, n10 / n1
        mk, pi = aa * (1 - y) + (1 - bb) * y, aa / (aa + bb)
        prev = np.clip(np.stack([fused[n], fc_s[n], mk, pi], -1), 1e-4, 1 - 1e-4); Z.append(prev)
        out.append(prev[:, 2] if mode == "markov" else prev @ wt)
    return np.stack(out), np.stack(Z)


def simplex(step):
    n = int(round(1 / step)); g = [(i, j, k, n - i - j - k) for i in range(n + 1) for j in range(n + 1 - i) for k in range(n + 1 - i - j)]
    return np.array(g, float) / n


def beliefs(d, fc_tr, fc_te, cfg, dev, mode, eta, split="te", fc_va=None, fc_val=None):
    """Occupancy beliefs pi of the test slots (one sweep ahead), strictly causal.
    tide | fixed (weights stay at w0) | fixedval (fixed weights that minimise the log loss on the validation windows) |
    markov (online chain only) | offline (training chain, never updated) | forecast (the external forecast itself)
    fc_va given: the logistic fusion is fitted on the validation windows instead of the training windows.
    fc_val: external forecast of the validation windows (needed for fixedval).
    Order per sweep t: (1) observe y_t, (2) score the predictions issued at t-1, (3) update the counts and weights,
    (4) predict t+1; the allocation (5) and its evaluation at t+1 (6) follow in planner_policy / Scene.run."""
    w = d["w"]; y0, e0 = w[split]["Xb"][:, -1], w[split]["Ei"][:, -1]
    if mode == "forecast":
        return np.clip(fc_te, 0, 1)
    if mode == "oracle":
        return w[split]["Y"][:, 0]
    s = sweep_stats(d["Y"], d["trs"]); a = (s["t01"] + 1) / (s["n0"] + 2); b = (s["t10"] + 1) / (s["n1"] + 2)
    if mode == "offline":
        return a * (1 - y0) + (1 - b) * y0
    k = "tr" if fc_va is None else "va"; fk = fc_tr if fc_va is None else fc_va
    fused = fusion_fit(fk, w[k]["Xb"][:, -1], w[k]["Ei"][:, -1], w[k]["Y"][:, 0], eta, dev)(fc_te, y0, e0)
    wt = np.array(cfg["w0"], float)
    if mode == "fixedval":                                                          # weights chosen once on the validation period
        fv = fusion_fit(fk, w[k]["Xb"][:, -1], w[k]["Ei"][:, -1], w[k]["Y"][:, 0], eta, dev)(fc_val, w["va"]["Xb"][:, -1], w["va"]["Ei"][:, -1])
        _, Z = _online(fv, fc_val, w["va"]["Xb"][:, -1], a, b, cfg, "fixed", wt); y = w["va"]["Y"][:, 0][..., None]; G = simplex(cfg["weight_grid_step"])
        P = np.clip(Z @ G.T, 1e-4, 1 - 1e-4); wt = G[int(np.argmin(-(y * np.log(P) + (1 - y) * np.log(1 - P)).sum((0, 1))))]
        mode = "fixed"
    return _online(fused, fc_te, y0, a, b, cfg, mode, wt)[0]


def strength(d, cfg, mode, split="te"):
    """-> atoms rho_SU [N,C,A], weights [N,C,A], mean idle residual [C].  atoms | hist (8 training atoms) | point | histpoint | oracle"""
    E, Y, trs, te = d["E"], d["Y"], d["trs"], d["w"][split]; N, C = len(te["start"]), E.shape[1]
    r = lin(E[trs]); bz = Y[trs] > .5; Q, R = cfg["q_atoms"], cfg["r_atoms"]
    idle = np.array([r[~bz[:, c], c].mean() if (~bz[:, c]).any() else 0. for c in range(C)], np.float32)
    lv = (np.arange(Q) + .5) / Q
    X = np.stack([np.quantile(r[bz[:, c], c] if bz[:, c].sum() >= 8 else r[bz], lv) for c in range(C)])
    X = np.broadcast_to(X, (N, C, Q)); W = np.full((N, C, Q), 1. / Q)
    if mode == "oracle":
        return lin(te["Eo"][:, 0])[..., None], np.ones((N, C, 1)), idle
    if mode == "histpoint":                                                         # one representative value: training mean (linear)
        return (X * W).sum(-1, keepdims=True), np.ones((N, C, 1)), idle
    if mode != "hist":
        adj = np.flatnonzero(np.diff(trs) == 1); a, b = trs[adj], trs[adj] + 1
        dE = (E[b] - E[a])[(Y[a] * Y[b]) > .5]; k = np.abs(dE) <= 3.
        persist, res = (k.mean(), np.quantile(dE[k], (np.arange(R) + .5) / R)) if k.any() else (0., np.zeros(R))       # does the strength persist?
        y0, e0 = te["Xb"][:, -1], te["Ei"][:, -1]
        m = (persist * y0)[..., None]
        X = np.concatenate([X, lin(e0[..., None] + res)], -1); W = np.concatenate([W * (1 - m), np.repeat(m / R, R, -1)], -1)
    if mode == "point":
        return (X * W).sum(-1, keepdims=True), np.ones((N, C, 1)), idle
    return X, W, idle


class Scene:
    """Test slots of all bands x n_real network realisations (same for every method).
    gain_error: std [dB] of an independent log-normal error on every gain the methods are given; the outcome uses the true gains."""

    def __init__(self, D, cfg, dev, delta_std=None, delta_mean=0., split="te", gain_error=0.):
        self.D, self.cfg, self.dev, self.split = D, cfg, dev, split; R = cfg["n_real"]
        G, Gpu = topologies(np.random.default_rng(cfg["seed"] + (999 if split == "te" else 1999)), R, cfg)
        z = np.random.default_rng(cfg["seed"] + (998 if split == "te" else 1998)).normal(size=(R, len(D), cfg["C"]))
        std = cfg["delta_std"] if delta_std is None else delta_std
        y = np.concatenate([d["w"][split]["Y"][:, 0] for d in D.values()]); e = np.concatenate([d["w"][split]["Eo"][:, 0] for d in D.values()])
        self.sid = np.concatenate([np.full(len(d["w"][split]["start"]), d["sid"]) for d in D.values()]); self.N, self.R = len(y), R
        t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=dev)
        self.n = np.tile(np.arange(self.N), R); self.r = np.repeat(np.arange(R), self.N)            # slot, realisation
        self.y, self.rsu = t(y), t(lin(e)); self.G, self.Gpu = t(G), t(Gpu)
        q = np.random.default_rng(cfg["seed"] + 997); er = lambda x: x * 10 ** (gain_error * q.normal(size=x.shape) / 10)
        self.Gk, self.Gpuk = (t(er(G)), t(er(Gpu))) if gain_error else (self.G, self.Gpu)          # gains known to the methods
        self.delta = t(delta_mean + std * z)                                       # [R, band, C], constant over the test period

    def chunks(self, size):
        for a in range(0, len(self.n), size):
            n, r = self.n[a:a + size], self.r[a:a + size]
            rsu = self.rsu[n]; rpu = rsu * 10 ** (self.delta[r, self.sid[n]] / 10)  # Eq. (20)
            yield n, r, self.y[n], rsu, rpu, self.G[r], self.Gpu[r]

    def run(self, act, mu=None):
        mu = self.cfg["mu"] if mu is None else mu; o = []
        with torch.no_grad():
            for n, r, y, rsu, rpu, G, Gpu in self.chunks(1024 if self.dev.type == "cuda" else 330):
                ch, pw = act(n, r, self.Gk[r], self.Gpuk[r])
                o.append({k: v.cpu().numpy() for k, v in outcome(ch, pw, y, rsu, rpu, G, Gpu, self.cfg, mu).items()})
        return {k: np.concatenate([x[k] for x in o]).reshape(self.R, self.N) for k in o[0]}


def planner_policy(sc, fc, belief="tide", stren="atoms", delta="dist", mu=None, eta=None, passes=None, fusion="tr"):
    """belief: see beliefs(); stren: atoms (8 + 4) | hist (8 training atoms) | point (mean of the atoms, linear) | histpoint (mean of the
    8 training atoms, linear) | oracle; delta: dist (N(0, delta_std^2), 15 atoms) | zero (PU SNR = sensed strength) | oracle (realised)."""
    """fc: {'tr','te'} probabilities [n, H, C] over all bands in order."""
    cfg, dev = sc.cfg, sc.dev; mu = cfg["mu"] if mu is None else mu; eta = cfg["eta_db"] if eta is None else eta
    t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=dev)
    q, X, W, n0, i, j, v = [], [], [], [], 0, 0, 0
    for d in sc.D.values():
        a, b, c = len(d["w"]["tr"]["start"]), len(d["w"][sc.split]["start"]), len(d["w"]["va"]["start"])
        ft, fe = (None, None) if fc is None else (fc["tr"][i:i + a, 0], fc[sc.split][j:j + b, 0]); fv = fc["va"][v:v + c, 0] if fusion == "va" and fc is not None else None
        fvs = fc["va"][v:v + c, 0] if belief == "fixedval" else None
        q.append(beliefs(d, ft, fe, cfg, dev, belief, eta, sc.split, fv, fvs)); x, w, idle = strength(d, cfg, stren, sc.split)
        X.append(x); W.append(w); n0.append(np.broadcast_to(1 + idle, q[-1].shape)); i += a; j += b; v += c
    q, X, W, n0 = t(np.concatenate(q)), t(np.concatenate(X)), t(np.concatenate(W)), t(np.concatenate(n0))
    dl, dw = normal_atoms(cfg["delta_atoms"], cfg["delta_std"]) if delta == "dist" else normal_atoms(1, 0.)
    dl, dw = t(dl), t(dw); true_rsu = sc.rsu

    def act(n, r, G, Gpu):
        x = X[n]
        if stren == "oracle":                                                       # residual of idle channels known as well
            nn0 = 1 + true_rsu[n]
        else:
            nn0 = n0[n]
        if delta == "oracle":                                                       # one known Delta per (realisation, band, channel)
            P = Planner(G, Gpu, q[n], x, W[n], nn0, dl, dw, cfg, mu)
            dd = 10 ** (sc.delta[r, sc.sid[n]] / 10); gam = 10 ** (cfg["gamma_db"] / 10); rp = x * dd[..., None]
            ok = rp >= gam; th, o = torch.where(ok, rp / gam - 1, torch.full_like(rp, 1e9)).sort(-1)
            P.th = th.contiguous(); P.cw = F.pad(torch.gather(W[n] * ok, 2, o).cumsum(-1), (1, 0))
        else:
            P = Planner(G, Gpu, q[n], x, W[n], nn0, dl, dw, cfg, mu)
        return P.solve(cfg["passes"] if passes is None else passes)
    return act


# ==========================================================================
#                 BASELINES: LBT, BLAST AUCTION, DQN-DSS, AdapShare
# ==========================================================================
class Slot:
    """Slot batch for the baselines: forecast, mean interference of a busy / idle sub-channel, truth."""

    def __init__(self, ph, ib, ii, G, Gpu, y=None, rsu=None, rpu=None):
        self.ph, self.G, self.Gpu, self.y, self.rsu, self.rpu = ph, G, Gpu, y, rsu, rpu
        self.nh = ph * ib + (1 - ph) * ii; self.B, self.C = ph.shape; self.K = G.shape[1]; self.S = torch.diagonal(G, dim1=1, dim2=2)


def _r2(S, N, I):
    return torch.log2(1 + S / (N + I))


def greedy(s: Slot, lam, allowed=None):
    """Strongest link first, full power, largest marginal rate minus lam per expected collision."""
    B, K, C, dev = s.B, s.K, s.C, s.ph.device; ar = torch.arange(B, device=dev); o = torch.argsort(-s.S, 1)
    ch = torch.full((B, K), C, device=dev); A = torch.zeros(B, K, C, device=dev)
    I, N, q = torch.zeros(B, K, device=dev), torch.ones(B, K, device=dev), torch.zeros(B, K, device=dev)
    for i in range(K):
        k = o[:, i]; Ikc = torch.einsum("bjc,bj->bc", A, s.G[ar, :, k]); g = s.G[ar, k]
        own = (1 - s.ph) * _r2(s.S[ar, k][:, None], 1 + s.nh, Ikc) - lam * s.ph
        loss = q * (_r2(s.S, N, I) - _r2(s.S, N, I + g)) * (ch < C)
        v = own - torch.einsum("bjc,bj->bc", A, loss)
        if allowed is not None:
            v = v.masked_fill(~allowed, -1e9)
        best, c = v.max(1); m = best > 0; b, kk, cc = ar[m], k[m], c[m]
        I[b] += A[b, :, cc] * g[m]; ch[b, kk] = cc; A[b, kk, cc] = 1.; I[b, kk] = Ikc[b, cc]; N[b, kk] = 1 + s.nh[b, cc]; q[b, kk] = 1 - s.ph[b, cc]
    return ch, (ch < C).float()


def auction(s: Slot, lam):
    """Repeated sealed-bid auctions, one winner per sub-channel and round (market mechanism of BLAST, without its LLM agents)."""
    B, K, C, dev = s.B, s.K, s.C, s.ph.device
    ch = torch.full((B, K), C, device=dev); A = torch.zeros(B, K, C, device=dev); act = torch.ones(B, K, dtype=torch.bool, device=dev)
    I, N, q = torch.zeros(B, K, device=dev), torch.ones(B, K, device=dev), torch.zeros(B, K, device=dev)
    for _ in range(K):
        Ikc = torch.einsum("bjc,bjk->bkc", A, s.G)
        own = (1 - s.ph[:, None]) * _r2(s.S[..., None], 1 + s.nh[:, None], Ikc) - lam * s.ph[:, None]
        loss = q[:, None] * (_r2(s.S, N, I)[:, None] - _r2(s.S[:, None], N[:, None], I[:, None] + s.G)) * (ch < C)[:, None]
        bid, bc = (own - torch.einsum("bkj,bjc->bkc", loss, A)).max(-1); act = act & (bid > 0)
        if not act.any():
            break
        bm = torch.where(act[..., None] & (F.one_hot(bc, C) > 0), bid[..., None], torch.full_like(own, -1e9))
        w, k = bm.max(1); b, c = torch.nonzero(w > -1e8, as_tuple=True); k = k[b, c]
        new = torch.zeros_like(A); new[b, k, c] = 1.
        I = I + torch.einsum("bkc,bjc,bkj->bj", new, A, s.G); I[b, k] = Ikc[b, k, c]; N[b, k] = 1 + s.nh[b, c]; q[b, k] = 1 - s.ph[b, c]
        ch[b, k] = c; act[b, k] = False; A = A + new
    return ch, (ch < C).float()


class SeqEnv:
    """Links decide one after the other (strongest first): (sub-channel, power) or idle. State from the forecast only;
    reward = marginal change of the realised utility of Eq. (14)."""
    LV = (0.1, 0.3, 1.0)

    def __init__(self, s: Slot, cfg):
        self.s, self.cfg, self.i = s, cfg, 0; B, K, C, dev = s.B, s.K, s.C, s.ph.device; self.ar = torch.arange(B, device=dev)
        self.lv = torch.tensor(self.LV, device=dev); self.o = torch.argsort(-s.S, 1); z = lambda *n: torch.zeros(*n, device=dev)
        self.A, self.P, self.I, self.N, self.Ipu = z(B, K, C), z(B, K), z(B, K), torch.ones(B, K, device=dev), z(B, C); self.ch = torch.full((B, K), C, device=dev)

    def state(self):
        s, k, b = self.s, self.o[:, self.i], self.ar; d = lambda g: 10 * torch.log10(g + 1e-12)[:, None] / 40
        Ikc = torch.einsum("bjc,bj->bc", self.A, self.P * s.G[b, :, k])
        return torch.cat([d(s.S[b, k]), d(s.Gpu[b, k]), s.ph, torch.log1p(s.nh) / 3, torch.log1p(Ikc) / 3, torch.log1p(self.Ipu) / 3,
                          torch.full((s.B, 1), self.i / s.K, device=s.ph.device)], 1)

    def step(self, a, reward=True):
        s, C, b, nl = self.s, self.s.C, self.ar, len(self.LV); k = self.o[:, self.i]
        go = a < C * nl; c = (a // nl).clamp(max=C - 1); p = self.lv[a % nl] * go
        Ikc = torch.einsum("bjc,bj->bc", self.A, self.P * s.G[b, :, k])[b, c]; g = s.G[b, k]; on = self.A[b, :, c]; ipu = self.Ipu[b, c] + p * s.Gpu[b, k]
        R = None
        if reward:
            gam = 10 ** (self.cfg["gamma_db"] / 10); feas = (s.y[b, c] > .5) & (s.rpu[b, c] >= gam)
            harm = (on * (_r2(self.P * s.S, self.N, self.I) - _r2(self.P * s.S, self.N, self.I + p[:, None] * g))).sum(1)
            dv = (feas & (s.rpu[b, c] / (1 + ipu) < gam)).float() - (feas & (s.rpu[b, c] / (1 + self.Ipu[b, c]) < gam)).float()
            R = (_r2(p * s.S[b, k], 1 + s.rsu[b, c], Ikc) - harm - self.cfg["mu"] * dv) * go
        m = go; bb, kk, cc, pp = b[m], k[m], c[m], p[m]
        self.I[bb] += on[m] * pp[:, None] * g[m]; self.A[bb, kk, cc] = 1.; self.P[bb, kk] = pp; self.I[bb, kk] = Ikc[m]
        if s.rsu is not None:
            self.N[bb, kk] = 1 + s.rsu[bb, cc]
        self.Ipu[bb, cc] = ipu[m]; self.ch[bb, kk] = cc; self.i += 1
        return R, self.i >= s.K


def mlp(a, b, h, act=nn.ReLU):
    return nn.Sequential(nn.Linear(a, h), act(), nn.Linear(h, h), act(), nn.Linear(h, b))


def train_batch(D, fc, cfg, dev, rng, B):
    """Random training slots with fresh networks and PU receivers (never those of the test)."""
    if "pool" not in fc:
        y = np.concatenate([d["w"]["tr"]["Y"][:, 0] for d in D.values()]); e = np.concatenate([d["w"]["tr"]["Eo"][:, 0] for d in D.values()])
        fc["pool"] = (y, lin(e), np.concatenate([d["w"]["tr"]["sid"] for d in D.values()]), mean_inr(D))
    y, r, sid, (ib, ii) = fc["pool"]; j = rng.integers(0, len(y), B); G, Gpu = topologies(rng, B, cfg)
    t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=dev)
    rpu = r[j] * 10 ** (rng.normal(0, cfg["delta_std"], r[j].shape) / 10)
    return Slot(t(fc["tr"][j, 0]), t(ib[sid[j]]), t(ii[sid[j]]), t(G), t(Gpu), t(y[j]), t(r[j]), t(rpu))


def mean_inr(D):
    ib, ii = [], []
    for d in D.values():
        r, b = lin(d["E"][d["trs"]]), d["Y"][d["trs"]] > .5
        ib.append([r[b[:, c], c].mean() if b[:, c].any() else r[b].mean() for c in range(r.shape[1])])
        ii.append([r[~b[:, c], c].mean() if (~b[:, c]).any() else 0. for c in range(r.shape[1])])
    return np.array(ib, np.float32), np.array(ii, np.float32)


def train_dqn(D, fc, cfg, dev, seed):
    """DQN-DSS (Challita and Sandberg): double-buffer DQN, gamma 0.9, epsilon 1 -> 0.05, replay 2e5, target update every 200 steps.
    Rewards are scaled and the loss is quadratic: a Huber loss would estimate the median and ignore the rare penalty -mu."""
    rng = np.random.default_rng(seed_all(cfg["seed"], "dqn", seed)); C, nA = cfg["C"], cfg["C"] * len(SeqEnv.LV) + 1
    q = mlp(4 * C + 3, nA, 256).to(dev); tg = copy.deepcopy(q); op = torch.optim.Adam(q.parameters(), lr=1e-3); buf, n, up = None, 0, 0; cap = 200000
    for ep in range(cfg["dqn_episodes"]):
        eps = max(.05, 1 - .95 * ep / cfg["dqn_episodes"]); env = SeqEnv(train_batch(D, fc, cfg, dev, rng, 64), cfg); s, done = env.state(), False
        while not done:
            with torch.no_grad():
                a = q(s).argmax(1)
            a = torch.where(torch.as_tensor(rng.random(64) < eps, device=dev), torch.as_tensor(rng.integers(0, nA, 64), device=dev), a)
            r, done = env.step(a); s2 = s if done else env.state(); it = (s, a, r / max(10., cfg["mu"]), s2, torch.full_like(r, float(done)))
            if buf is None:
                buf = [torch.zeros((cap,) + x.shape[1:], dtype=x.dtype, device=dev) for x in it]
            j = (torch.arange(64, device=dev) + n) % cap
            for d_, x in zip(buf, it):
                d_[j] = x
            n += 64; s = s2
        for _ in range(16):
            j = torch.as_tensor(rng.integers(0, min(n, cap), 512), device=dev); S, A, R, S2, Z = [d_[j] for d_ in buf]
            with torch.no_grad():
                y = R + .9 * (1 - Z) * tg(S2).max(1).values
            op.zero_grad(); F.mse_loss(q(S).gather(1, A[:, None])[:, 0], y).backward(); nn.utils.clip_grad_norm_(q.parameters(), 1.); op.step(); up += 1
            if up % 200 == 0:
                tg.load_state_dict(q.state_dict())
    return q


def dqn_act(q, s, cfg):
    env = SeqEnv(s, cfg); done = False
    while not done:
        _, done = env.step(q(env.state()).argmax(1), reward=False)
    return env.ch, env.P


class AdapNet(nn.Module):
    def __init__(self, C, L=9):
        super().__init__(); self.L = L; self.body = nn.Sequential(nn.Linear(C + 3, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh())
        self.pi, self.v = nn.Linear(128, L), nn.Linear(128, 1)

    def forward(self, s):
        g = 10 * torch.log10(s.S + 1e-12) / 40
        z = self.body(torch.cat([torch.sort(s.ph, 1).values, s.nh.mean(1, keepdim=True) / 10, torch.full_like(g[:, :1], s.K / 64.), g.mean(1, keepdim=True)], 1))
        return self.pi(z), self.v(z)[:, 0]

    def alloc(self, s, lev):
        n = torch.round(lev.float() / (self.L - 1) * s.C).long(); rank = torch.argsort(torch.argsort(-s.S, 1), 1)
        ch = torch.gather(torch.argsort(s.ph, 1), 1, rank % n.clamp(min=1)[:, None]); ch = torch.where(n[:, None] > 0, ch, torch.full_like(ch, s.C))
        return ch, (ch < s.C).float()


def train_ppo(D, fc, cfg, dev, seed):
    """AdapShare (Gopal et al.): PPO agent that sets the share of sub-channels lent to the SUs."""
    rng = np.random.default_rng(seed_all(cfg["seed"], "ppo", seed)); net = AdapNet(cfg["C"]).to(dev); op = torch.optim.Adam(net.parameters(), lr=1e-3)
    for _ in range(cfg["ppo_steps"]):
        s = train_batch(D, fc, cfg, dev, rng, 128)
        with torch.no_grad():
            l, v = net(s); d = torch.distributions.Categorical(logits=l); a = d.sample(); lp = d.log_prob(a); ch, pw = net.alloc(s, a)
            r = outcome(ch, pw, s.y, s.rsu, s.rpu, s.G, s.Gpu, cfg, cfg["mu"])["utility"] / s.K; ad = r - v; ad = (ad - ad.mean()) / (ad.std() + 1e-6)
        for _ in range(4):
            l, v = net(s); d = torch.distributions.Categorical(logits=l); rt = torch.exp(d.log_prob(a) - lp)
            loss = -torch.min(rt * ad, rt.clamp(.8, 1.2) * ad).mean() + .5 * F.mse_loss(v, r) - .01 * d.entropy().mean()
            op.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); op.step()
    return net


def baseline_policy(sc, kind, fc=None, net=None, price=None):
    D, cfg, dev = sc.D, sc.cfg, sc.dev; ib, ii = mean_inr(D); t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=dev)
    ib, ii = t(ib[sc.sid]), t(ii[sc.sid]); y0 = t(np.concatenate([d["w"][sc.split]["Xb"][:, -1] for d in D.values()]))
    ph = y0 if kind == "lbt" else t(fc[sc.split][:, 0]); price = cfg["lbt_price"] if price is None else price

    def act(n, r, G, Gpu):
        s = Slot(ph[n], ib[n], ii[n], G, Gpu)
        if kind == "lbt":
            return greedy(s, cfg["lbt_price"], allowed=ph[n] < .5)
        if kind == "blast":
            return auction(s, price)
        if kind == "dqn":
            return dqn_act(net, s, cfg)
        return net.alloc(s, net(s)[0].argmax(1))
    return act


# ==========================================================================
#                      FLOPs (element-wise operations included) AND LATENCY
# ==========================================================================
def blast_price(cfg, st, dev, D, fc, tag=""):
    """Collision price of BLAST with the largest utility on the validation slots (other networks than in the test)."""
    sc = Scene(D, cfg, dev, split="va"); u = []
    for p in cfg["price_grid"]:
        r = st.get(f"va{tag}_blast{p:g}", lambda: sc.run(baseline_policy(sc, "blast", fc, price=p))); u.append((r["sum_rate"] - cfg["mu"] * r["viol"]).mean())
    return cfg["price_grid"][int(np.argmax(u))]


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


def online_step(cfg, belief="tide", stren="atoms"):
    """One decision's per-sweep statistics in torch, only to count them (the experiments run the same arithmetic in numpy):
    logistic fusion, online Markov counts, Hedge weights, the four expert probabilities and their mixture (Eqs. 15-18),
    and the 4 observation-conditioned strength atoms with their weights. Training quantiles, the fitted fusion weights and
    the Delta atoms are computed once offline and are not per-decision costs."""
    C, R, k = cfg["C"], cfg["r_atoms"], cfg["kappa"]; g = torch.Generator().manual_seed(0); u = lambda *sh: torch.rand(*sh, generator=g) * .8 + .1
    ph, e0, p, y = u(C), u(C) * 20, (u(C) > .5).float(), (u(C) > .5).float(); n0, n1, n01, n10 = u(C) * k, u(C) * k, u(C), u(C)
    prev, wt, w0, wf, bf, res, Xq = u(C, 4), torch.full((4,), .25), torch.tensor(cfg["w0"]), u(4), u(C), u(R) - .5, u(C, cfg["q_atoms"])

    def step():
        out = []
        if belief in ("tide", "fixed", "fixedval", "markov"):
            a0, a1, b01, b10 = n0 + (1 - p), n1 + p, n01 + (1 - p) * y, n10 + p * (1 - y)             # one new sensed transition
            aa, bb = b01 / a0, b10 / a1; mk = aa * (1 - y) + (1 - bb) * y; out.append(mk)
            if belief != "markov":
                w = wt
                if belief == "tide":                                                                    # Eqs. (17)-(18)
                    L = -(y[:, None] * torch.log(prev) + (1 - y[:, None]) * torch.log(1 - prev)).sum(0)
                    v = wt * torch.exp(-(L - L.min())); w = (1 - cfg["share"]) * v / v.sum() + cfg["share"] * w0
                pi = aa / (aa + bb)
                f = torch.stack([torch.logit(ph), 2 * p - 1, ((e0 - cfg["eta_db"]) / 10).clamp(-2, 4), torch.ones_like(ph)], -1)
                fused = torch.sigmoid((f * wf).sum(-1) + bf)
                out.append(torch.stack([fused, ph, mk, pi], -1).clamp(1e-4, 1 - 1e-4) @ w)
        if stren in ("atoms", "point"):                                                                 # observation-conditioned atoms
            X = (10 ** ((e0[:, None] + res) / 10) - 1).clamp_min(0); m = (.5 * p)[:, None]
            W = torch.cat([torch.full((C, cfg["q_atoms"]), 1. / cfg["q_atoms"]) * (1 - m), (m / R).expand(-1, R)], -1)
            if stren == "point":
                Xa = torch.cat([Xq, X], -1); out.append((Xa * W).sum(-1))
            out.append(W)
        return out
    return step


def stage_cost(cfg, out, D, fc, meta):
    """Cost of one decision (48 links, 32 sub-channels), CPU, batch 1, counted per component:
    forecaster (GEM: input features, analytical experts, gate network), per-sweep statistics (online_step),
    allocation (combination of the strength and Delta atoms, greedy placement, local-search passes)."""
    cpu = torch.device("cpu"); c = {**cfg, "n_real": 1, "mu": cfg["table_mu"][0]}; sc = Scene(D, c, cpu); f = fc["gem"][0]; n, r = np.array([5]), np.array([0]); q = mlp(4 * cfg["C"] + 3, 97, 256); a = AdapNet(cfg["C"]); rows = []
    gem, nh = meta["mflops_gem"], meta["mflops_nhits"]; MK = MATCHED_KW
    P = [("LBT", baseline_policy(sc, "lbt"), 0, 0., None), ("BLAST", baseline_policy(sc, "blast", f), 0, gem, None), ("DQN-DSS", baseline_policy(sc, "dqn", f, q), q, gem, None), ("AdapShare", baseline_policy(sc, "ppo", f, a), a, gem, None),
         (MATCHED, planner_policy(sc, f, **MK), 0, gem, (MK["belief"], MK["stren"])), ("TIDE w/ N-HiTS", planner_policy(sc, f), 0, nh, ("tide", "atoms")),
         ("TIDE w/ fixed weights", planner_policy(sc, f, belief="fixed"), 0, gem, ("fixed", "atoms")), ("TIDE w/ Markov only", planner_policy(sc, f, belief="markov"), 0, 0., ("markov", "atoms")),
         ("TIDE w/ point estimate", planner_policy(sc, f, stren="point"), 0, gem, ("tide", "point")), ("TIDE w/ training atoms only", planner_policy(sc, f, stren="hist"), 0, gem, ("tide", "hist")),
         ("TIDE w/o mismatch model", planner_policy(sc, f, delta="zero"), 0, gem, ("tide", "atoms")), (TIDE, planner_policy(sc, f), 0, gem, ("tide", "atoms"))]
    log("\n[cost]  MFLOPs per decision: forecaster + per-sweep statistics + allocation = total     CPU latency, batch 1")
    for lab, fn, par, fore, ol in P:
        g = lambda: fn(n, r, sc.G[r], sc.Gpu[r]); full, mat = count_ops(g)
        h = online_step(cfg, *ol) if ol else (lambda: None); on = count_ops(h)[0] if ol else 0.
        split = {}
        if ol:                                                                      # allocation = atom combination + greedy + local search
            kw = {MATCHED: MK, "TIDE w/ fixed weights": dict(belief="fixed"), "TIDE w/ Markov only": dict(belief="markov"), "TIDE w/ point estimate": dict(stren="point"),
                  "TIDE w/ training atoms only": dict(stren="hist"), "TIDE w/o mismatch model": dict(delta="zero")}.get(lab, {})
            g0 = planner_policy(sc, f, passes=0, **kw); greedy = count_ops(lambda: g0(n, r, sc.G[r], sc.Gpu[r]))[0]
            solve = Planner.solve; Planner.solve = lambda self, passes: (self.ch, self.P)
            try:
                setup = count_ops(lambda: g0(n, r, sc.G[r], sc.Gpu[r]))[0]
            finally:
                Planner.solve = solve
            split = {"mflops_atom_setup": setup, "mflops_greedy": greedy - setup, "mflops_local_search": full - greedy}
        rows.append({"method": lab, "params": sum(p.numel() for p in par.parameters()) if par else 0, "mflops_forecaster": fore, "mflops_online": on, "mflops_allocation": full,
                     "mflops_total": fore + on + full, **split, "mflops_matrix_products_only": mat, "cpu_ms_online": latency_ms(h) if ol else 0., "cpu_ms_allocation": latency_ms(g)})
        rows[-1]["cpu_ms"] = rows[-1]["cpu_ms_online"] + rows[-1]["cpu_ms_allocation"]
        log(f"  {lab:<28s} {fore:6.3f} + {on:7.4f} + {full:6.3f} = {fore + on + full:6.3f}   {rows[-1]['cpu_ms']:8.2f} ms")
    write_csv(os.path.join(out, "cost_sharing.csv"), rows)


# ==========================================================================
#                             SHARING EXPERIMENTS
# ==========================================================================
SUM = ("utility", "sum_rate", "viol", "protected", "busy", "hit_busy", "hit_idle", "idle", "active")


def summary(rs):
    """rs: list over seeds of {metric: [R, N]}."""
    m = {k: np.mean([r[k] for r in rs], 0) for k in SUM}; S = {k: v.sum() for k, v in m.items()}
    return {"utility": m["utility"].mean(), "utility_std_realisations": m["utility"].mean(1).std(), "utility_std_seeds": np.std([r["utility"].mean() for r in rs]),
            "sum_rate": m["sum_rate"].mean(), "violation_rate": S["viol"] / S["protected"], "violations_per_slot": m["viol"].mean(),
            "hit_rate": S["hit_busy"] / S["busy"], "idle_capture": S["hit_idle"] / S["idle"], "active_links": m["active"].mean()}


def boot_gain(a, b, sid, cfg, block=5):
    """95 % CI of the relative utility gain of a over b: resamples networks and blocks of slots within each band (paired)."""
    rng = np.random.default_rng(2); A, B = np.mean([r["utility"] for r in a], 0), np.mean([r["utility"] for r in b], 0); ix = [np.flatnonzero(sid == s) for s in np.unique(sid)]; g = []
    for _ in range(cfg["boot"]):
        j = np.concatenate([np.concatenate([i[x:x + block] for x in rng.integers(0, len(i) - block + 1, math.ceil(len(i) / block))])[:len(i)] for i in ix])
        r = rng.integers(0, len(A), len(A)); x, y = A[np.ix_(r, j)].mean(), B[np.ix_(r, j)].mean(); g.append(x / y - 1)
    return np.quantile(g, [.025, .975])


MATCHED_KW = dict(belief="forecast", stren="histpoint", delta="zero")


def share_runs(cfg, st, dev, D, fc, extra=True):
    """All methods at the penalty cfg["mu"]; the learned baselines are retrained for it. extra=False: only the methods of the table."""
    pre = f"mu{cfg['mu']:g}_"; sc = Scene(D, cfg, dev); run = lambda nm, f: st.get(pre + nm, lambda: sc.run(f())); price = blast_price(cfg, st, dev, D, fc["gem"][0]); log(f"    collision price of BLAST selected on validation: {price:g}")
    per = lambda nm, src, **k: [run(f"{nm}_{src}_s{i}", lambda: planner_policy(sc, fc[src][i], **k)) for i in range(len(fc[src]))]
    o = {"LBT": [run("lbt", lambda: baseline_policy(sc, "lbt"))], "BLAST": [run(f"blast{price:g}_s{i}", lambda: baseline_policy(sc, "blast", f, price=price)) for i, f in enumerate(fc["gem"])]}
    for lab, tr, kind in (("DQN-DSS", train_dqn, "dqn"), ("AdapShare", train_ppo, "ppo")):
        o[lab] = [run(f"{kind}_s{s}", lambda: baseline_policy(sc, kind, fc["gem"][s], tr(D, fc["gem"][s], cfg, dev, s).eval())) for s in cfg["rl_seeds"]]
    # matched objective: same utility, gains, power levels and planner as TIDE; GEM forecast, one point strength, nominal PU SNR
    o[MATCHED] = per("matchedgem", "gem", **MATCHED_KW)
    if extra:
        o["Planner w/ static Markov chain"] = [run("matched", lambda: planner_policy(sc, None, "offline", "hist"))]
    o["TIDE w/ N-HiTS"] = per("tide", "nhits")
    o["TIDE w/ fixed weights"] = per("tidefixedval", "gem", belief="fixedval")
    if extra:
        o["TIDE w/ fixed weights w0"] = per("tidefixed", "gem", belief="fixed")
    o["TIDE w/ Markov only"] = [run("tidemarkov", lambda: planner_policy(sc, fc["gem"][0], belief="markov"))]
    if extra:
        o["TIDE w/ forecast only"] = per("tideforecast", "gem", belief="forecast")
    o["TIDE w/ point estimate"] = per("tidepointunc", "gem", stren="point")                # mean strength (linear), PU SNR uncertainty kept
    o["TIDE w/o mismatch model"] = per("tidenomismatch", "gem", delta="zero")
    o["TIDE w/ training atoms only"] = per("tidehistatoms", "gem", stren="hist")          # without the 4 observation-conditioned atoms
    if extra:
        o["TIDE, fusion fitted on validation"] = per("tidevalfusion", "gem", fusion="va")
    o[TIDE] = per("tide", "gem")
    for s in ("persistence", "hist_rate", "uniform") if extra else ():
        o[f"TIDE w/ {s.replace('hist_rate', 'historical rate').replace('uniform', 'uniform mixture')}"] = per("tide", s)
    o["TIDE, known occupancy"] = [run("known_occupancy", lambda: planner_policy(sc, None, "oracle"))]
    if extra:
        o["TIDE, known occupancy and strength"] = [run("known_strength", lambda: planner_policy(sc, None, "oracle", "oracle"))]
    o[ORACLE] = [run("oracle_p2", lambda: planner_policy(sc, None, "oracle", "oracle", "oracle"))]          # same search as TIDE
    return o, sc


def stage_share(cfg, st, dev, out, D, fc, meta):
    rows, band = [], []
    for mu in cfg["table_mu"]:
        c = dict(cfg, mu=mu); log(f"\n[sharing] mu = {mu:g}"); o, sc = share_runs(c, st, dev, D, fc)
        ref = summary(o[ORACLE])["utility"]; T = summary(o[TIDE])["utility"]; part = []
        for k, rs in o.items():
            r = {"mu": mu, "method": k, "runs": len(rs), "slots": sc.N, "networks": sc.R, **summary(rs)}; r["gap_to_oracle"] = 1 - r["utility"] / ref
            if k != TIDE:
                r["tide_gain"] = T / r["utility"] - 1; r["tide_gain_lo"], r["tide_gain_hi"] = boot_gain(o[TIDE], rs, sc.sid, cfg)
            part.append(r); band += [{"mu": mu, "method": k, "band": b, **summary([{q: v[:, sc.sid == d["sid"]] for q, v in x.items()} for x in rs])} for b, d in D.items()]
        log(f"  {sc.N} test slots x {sc.R} networks\n  {'method':<36s} utility  SU rate  PU viol.%  gap to oracle %   gain of TIDE + GEM [95 % CI]")
        for r in part:
            log(f"  {r['method']:<36s} {r['utility']:7.1f} {r['sum_rate']:8.1f} {100 * r['violation_rate']:9.1f} {100 * r['gap_to_oracle']:12.1f}" + (f"        {100 * r['tide_gain']:+6.1f} [{100 * r['tide_gain_lo']:+.1f}, {100 * r['tide_gain_hi']:+.1f}]" if "tide_gain" in r else ""))
        rows += part
    write_csv(os.path.join(out, "sharing.csv"), rows); write_csv(os.path.join(out, "sharing_per_band.csv"), band); stage_cost(cfg, out, D, fc, meta)


def stage_cv(cfg, dev, out):
    """Blocked K-fold: the methods of the table on every fold (own forecasts, networks, Delta, RL seed), then the mean over the folds."""
    rows, k = [], 1
    while (p := find_input(cfg, f"fold{k}")) is not None:
        D, fc, meta, h = load_input(p); fc = {n: rs[:cfg["cv_seeds"]] for n, rs in fc.items()}
        for mu in cfg["table_mu"]:
            c = dict(cfg, mu=mu, seed=cfg["seed"] + 1000 * k, rl_seeds=cfg["cv_rl_seeds"]); log(f"\n[K-fold] fold {k}, mu = {mu:g}"); o, sc = share_runs(c, Store(c, out, h), dev, D, fc, extra=False); T = summary(o[TIDE])["utility"]
            for m, rs in o.items():
                r = summary(rs); rows.append({"mu": mu, "fold": k, "method": m, "slots": sc.N, "networks": sc.R, "runs": len(rs), **r, "tide_gain": T / r["utility"] - 1})
        k += 1
    if not rows:
        log("\n[K-fold] sharing_input_fold*.npz not found: skipped (run dyspan_forecasting.py --stage forecast,cv)"); return
    S = []
    for mu in cfg["table_mu"]:
        log(f"\n[K-fold] mu = {mu:g}, mean of {k - 1} folds\n  {'method':<28s} utility (std folds)   SU rate   PU viol.%   gain of TIDE + GEM in mean utility [lowest, highest fold]   folds won")
        ref = np.mean([r["utility"] for r in rows if r["mu"] == mu and r["method"] == TIDE])
        for m in dict.fromkeys(r["method"] for r in rows):
            q = [r for r in rows if r["mu"] == mu and r["method"] == m]; g = np.array([r["tide_gain"] for r in q]); a = lambda x: np.array([r[x] for r in q])
            S.append({"mu": mu, "method": m, "folds": len(q), "utility": a("utility").mean(), "utility_std_folds": a("utility").std(), "sum_rate": a("sum_rate").mean(), "sum_rate_std_folds": a("sum_rate").std(), "violation_rate": a("violation_rate").mean(), "violation_rate_std_folds": a("violation_rate").std(),
                      "tide_gain": ref / a("utility").mean() - 1, "tide_gain_min": g.min(), "tide_gain_max": g.max(), "folds_won_by_tide": int((g > 0).sum())}); r = S[-1]
            log(f"  {m:<28s} {r['utility']:7.1f} ({r['utility_std_folds']:4.1f}) {r['sum_rate']:12.1f} {100 * r['violation_rate']:9.1f}" + ("" if m == TIDE else f"        {100 * r['tide_gain']:+6.1f} [{100 * g.min():+.1f}, {100 * g.max():+.1f}]        {(g > 0).sum()}/{len(g)}"))
    write_csv(os.path.join(out, "cv_sharing.csv"), rows); write_csv(os.path.join(out, "cv_sharing_summary.csv"), S)


def stage_sweeps(cfg, st, dev, out, D, fc):
    """mu: rate-protection trade-off (BLAST: collision price). mismatch: realised PU receiver SNR mismatch zero, random, or with a
    systematic offset; every method sees the same realisation. gain_error: error on the known gains. eta: other labelling thresholds."""
    S = [i for i in cfg["sweep_seeds"] if i < len(fc["gem"])]; rows = []; add = lambda sw, mu, x, m, rs: rows.append({"sweep": sw, "mu": mu, "x": x, "method": m, **summary(rs)})
    V = {TIDE: ("tide", dict()), "TIDE w/o mismatch model": ("tidenomis", dict(delta="zero")), MATCHED: ("matchedgem", MATCHED_KW)}
    pol = lambda sc_, kw, i, **k: planner_policy(sc_, fc["gem"][i], **kw, **k)
    log("\n[sweep] utility penalty mu; collision price of BLAST"); c = dict(cfg, mu=cfg["table_mu"][0]); sc = Scene(D, c, dev)
    for mu in cfg["mu_sweep"]:
        for m, (tag, kw) in V.items():
            add("mu", mu, mu, m, [st.get(f"sw_mu{mu:g}_{tag}_s{i}", lambda: sc.run(pol(sc, kw, i, mu=mu), mu)) for i in S])
    for p in cfg["price_grid"]:
        add("price", c["mu"], p, "BLAST", [st.get(f"sw_price{p:g}_s{i}", lambda: sc.run(baseline_policy(sc, "blast", fc["gem"][i], price=p))) for i in S])
    log("\n[sweep] realised PU receiver SNR mismatch (TIDE keeps assuming N(0, delta_std^2), TIDE w/o mismatch model assumes 0) and gain error")
    grid = [("mismatch", "zero", dict(delta_std=0.)), ("mismatch", "random", dict())] + [("mismatch", f"{o:+g}", dict(delta_mean=o)) for o in cfg["mismatch_offsets"] if o != 0] + \
           [("gain_error", f"{e:g}", dict(gain_error=e)) for e in cfg["gain_error_sweep"]]
    for mu in cfg["table_mu"]:
        c = dict(cfg, mu=mu); pr = blast_price(c, st, dev, D, fc["gem"][0])
        for sw, x, kw in grid:
            s2 = Scene(D, c, dev, **kw); pre = f"sw_{sw}{x}_mu{mu:g}_"
            for m, (tag, k2) in V.items():
                add(sw, mu, x, m, [st.get(f"{pre}{tag}_s{i}", lambda: s2.run(pol(s2, k2, i))) for i in S])
            add(sw, mu, x, ORACLE, [st.get(f"{pre}oracle_p2", lambda: s2.run(planner_policy(s2, None, "oracle", "oracle", "oracle")))])
            add(sw, mu, x, "LBT", [st.get(f"{pre}lbt", lambda: s2.run(baseline_policy(s2, "lbt")))]); add(sw, mu, x, "BLAST", [st.get(f"{pre}blast{pr:g}_s{i}", lambda: s2.run(baseline_policy(s2, "blast", fc["gem"][i], price=pr))) for i in S])
    log("\n[sweep] occupancy threshold eta (labels, GEM and N-HiTS retrained by dyspan_forecasting.py)")
    for eta in sorted(set(cfg["eta_sweep"] + [cfg["eta_db"]])):
        p = find_input(cfg, f"{eta:g}")
        if p is None:
            log(f"  sharing_input_eta{eta:g}.npz not found: skipped"); continue
        De, fe, me, h = load_input(p); se = st if eta == cfg["eta_db"] else Store(cfg, out, h)
        for mu in cfg["table_mu"]:
            c = dict(cfg, mu=mu, eta_db=eta); s3 = Scene(De, c, dev); pr = blast_price(c, se, dev, De, fe["gem"][0]); pre = f"mu{mu:g}_"
            add("eta", mu, eta, TIDE, [se.get(f"{pre}tide_gem_s{i}", lambda: s3.run(planner_policy(s3, fe["gem"][i]))) for i in S]); add("eta", mu, eta, MATCHED, [se.get(f"{pre}matchedgem_gem_s{i}", lambda: s3.run(planner_policy(s3, fe["gem"][i], **MATCHED_KW))) for i in S])
            add("eta", mu, eta, "LBT", [se.get(f"{pre}lbt", lambda: s3.run(baseline_policy(s3, "lbt")))]); add("eta", mu, eta, "BLAST", [se.get(f"{pre}blast{pr:g}_s{i}", lambda: s3.run(baseline_policy(s3, "blast", fe["gem"][i], price=pr))) for i in S])
    write_csv(os.path.join(out, "sweeps.csv"), rows)
    for r in rows:
        log(f"  {r['sweep']:<10s} mu {r['mu']:4g}  x {str(r['x']):>6s}  {r['method']:<30s} utility {r['utility']:7.1f}  SU rate {r['sum_rate']:6.1f}  PU viol. {100 * r['violation_rate']:5.1f}%")


ALL_ABL = {"TIDE w/ N-HiTS": ("tide", "nhits", {}), "TIDE w/ fixed weights": ("tidefixedval", "gem", dict(belief="fixedval")),
           "TIDE w/ Markov only": ("tidemarkov", "gem", dict(belief="markov")), "TIDE w/ point estimate": ("tidepointunc", "gem", dict(stren="point")),
           "TIDE w/ training atoms only": ("tidehistatoms", "gem", dict(stren="hist"))}


def stage_sweeps_all(cfg, st, dev, out, D, fc):
    """Trade-off over mu and PU SNR mismatch (at the largest table mu) for the methods not in stage sweeps: the TIDE ablations and the
    learned baselines DQN-DSS and AdapShare (retrained for each mu of rl_mu_sweep, seeds rl_sweep_seeds). -> sweeps_all.csv"""
    S = [i for i in cfg["sweep_seeds"] if i < len(fc["gem"])]; hi = cfg["table_mu"][-1]; rows = []
    add = lambda sw, mu, x, m, rs: rows.append({"sweep": sw, "mu": mu, "x": x, "method": m, **summary(rs)})
    grid = [("zero", dict(delta_std=0.)), ("random", dict())] + [(f"{o:+g}", dict(delta_mean=o)) for o in cfg["mismatch_offsets"] if o != 0]
    log("\n[sweep, all methods] TIDE ablations over mu and PU SNR mismatch"); sc = Scene(D, dict(cfg, mu=cfg["table_mu"][0]), dev)
    for m, (tag, src, kw) in ALL_ABL.items():
        seeds = [0] if kw.get("belief") == "markov" else [i for i in S if i < len(fc[src])]
        for mu in cfg["mu_sweep"]:
            add("mu", mu, mu, m, [st.get(f"sw_mu{mu:g}_{tag}_{src}_s{i}", lambda: sc.run(planner_policy(sc, fc[src][i], mu=mu, **kw), mu)) for i in seeds])
        c = dict(cfg, mu=hi)
        for x, k2 in grid:
            s2 = Scene(D, c, dev, **k2); add("mismatch", hi, x, m, [st.get(f"sw_mismatch{x}_mu{hi:g}_{tag}_{src}_s{i}", lambda: s2.run(planner_policy(s2, fc[src][i], **kw))) for i in seeds])
    log("[sweep, all methods] DQN-DSS and AdapShare, retrained for every mu")
    for lab, tr, kind in (("DQN-DSS", train_dqn, "dqn"), ("AdapShare", train_ppo, "ppo")):
        for mu in sorted(set(cfg["rl_mu_sweep"]) | {hi}):
            c = dict(cfg, mu=mu); sc = Scene(D, c, dev); net = {}
            pol = lambda s_, i: baseline_policy(s_, kind, fc["gem"][i], (net[i] if i in net else net.setdefault(i, tr(D, fc["gem"][i], c, dev, i).eval())))
            add("mu", mu, mu, lab, [st.get(f"mu{mu:g}_{kind}_s{i}", lambda: sc.run(pol(sc, i))) for i in cfg["rl_sweep_seeds"]])
            if mu == hi:
                for x, k2 in grid:
                    s2 = Scene(D, c, dev, **k2); add("mismatch", hi, x, lab, [st.get(f"sw_mismatch{x}_mu{hi:g}_{kind}_s{i}", lambda: s2.run(pol(s2, i))) for i in cfg["rl_sweep_seeds"]])
    write_csv(os.path.join(out, "sweeps_all.csv"), rows)
    for r in rows:
        log(f"  {r['sweep']:<9s} mu {r['mu']:4g}  x {str(r['x']):>6s}  {r['method']:<30s} utility {r['utility']:7.1f}  SU rate {r['sum_rate']:6.1f}  PU viol. {100 * r['violation_rate']:5.1f}%")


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


def stage_tables(cfg, out):
    T_, G_ = os.path.join(out, "tables"), os.path.join(out, "figures"); os.makedirs(T_, exist_ok=True); os.makedirs(G_, exist_ok=True)
    allr = read_csv(os.path.join(out, "sharing.csv")); cost = {r["method"]: r for r in read_csv(os.path.join(out, "cost_sharing.csv"))}
    for mu in cfg["table_mu"]:
        x = {r["method"]: r for r in allr if float(r["mu"]) == mu}; T = []
        for grp in (["LBT", "BLAST", "DQN-DSS", "AdapShare", MATCHED], ["TIDE w/ N-HiTS", "TIDE w/ fixed weights", "TIDE w/ Markov only", "TIDE w/ point estimate", "TIDE w/ training atoms only", "TIDE w/o mismatch model", TIDE], ["TIDE, known occupancy", ORACLE]):
            for n in grp:
                if n not in x:
                    continue
                r = x[n]; T.append((f"\\textbf{{{n}}}" if n == TIDE else n) + f" & {float(r['utility']):.1f} & {float(r['sum_rate']):.1f} & {100 * float(r['violation_rate']):.1f} & " + (f"{float(cost[n]['mflops_total']):.1f}" if n in cost else "--") + " \\\\")
            T.append("\\midrule")
        open(os.path.join(T_, f"tab_sharing_mu{mu:g}.tex"), "w").write("% method & utility & SU rate & PU viol. (%) & MFLOPs per decision (forecaster and all strength / mismatch atoms included)\n" + "\n".join(T[:-1]) + "\n")
    if os.path.isfile(os.path.join(out, "cv_sharing_summary.csv")):
        for mu in cfg["table_mu"]:
            with open(os.path.join(T_, f"tab_sharing_mu{mu:g}_4fold.tex"), "w") as fh:
                fh.write("% method & utility (std over folds) & SU rate & PU viol. (%), mean of the folds\n" + "".join(f"{r['method']} & {float(r['utility']):.1f} ({float(r['utility_std_folds']):.1f}) & {float(r['sum_rate']):.1f} & {100 * float(r['violation_rate']):.1f} \\\\\n" for r in read_csv(os.path.join(out, "cv_sharing_summary.csv")) if float(r["mu"]) == mu))
    if not os.path.isfile(os.path.join(out, "sweeps.csv")):
        return
    try:
        import matplotlib
        matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except ImportError:
        log("matplotlib missing: figures skipped"); return
    _style(); R = read_csv(os.path.join(out, "sweeps.csv")); lo, hi = cfg["table_mu"][0], cfg["table_mu"][-1]
    for mu in cfg["table_mu"]:                                                      # SU rate / violation rate under every mismatch condition
        with open(os.path.join(T_, f"tab_mismatch_mu{mu:g}.tex"), "w") as fh:
            fh.write(f"% realised mismatch, then per method (TIDE w/o mismatch model, TIDE, matched objective, perfect information): utility & SU rate & PU viol. (%), mu = {mu:g}\n")
            for x in ["zero", "random"] + [f"{o:+g}" for o in cfg["mismatch_offsets"] if o != 0]:
                q = {r["method"]: r for r in R if r["sweep"] == "mismatch" and r["x"] == x and float(r["mu"]) == mu}
                fh.write(x + "".join(f" & {float(q[m]['utility']):.1f} & {float(q[m]['sum_rate']):.1f} & {100 * float(q[m]['violation_rate']):.1f}" for m in ("TIDE w/o mismatch model", TIDE, MATCHED, ORACLE) if m in q) + " \\\\\n")
    fig, ax = plt.subplots(1, 2, figsize=(3.45, 1.45), gridspec_kw={"width_ratios": [1.2, 1]}); fig.subplots_adjust(wspace=.4)
    sty = {TIDE: ("#d62728", "o", "-"), "TIDE w/o mismatch model": ("#e377c2", "v", "-"), MATCHED: ("#1f77b4", "s", "-"), "BLAST": ("#ff7f0e", "^", "-"), "LBT": ("#2ca02c", "D", ""), ORACLE: ("#000000", "*", "--")}
    short = {MATCHED: "Matched objective", "TIDE w/o mismatch model": "TIDE w/o SNR uncertainty", ORACLE: "Perfect information"}
    for m, (c, k, ls) in sty.items():
        if m == ORACLE:
            continue
        q = sorted((float(r["x"]), 100 * float(r["violation_rate"]), float(r["sum_rate"])) for r in R if r["sweep"] == ("price" if m == "BLAST" else "mu") and r["method"] == m)
        if m == "LBT":
            r = next(r for r in allr if r["method"] == m and float(r["mu"]) == lo); q = [(0, 100 * float(r["violation_rate"]), float(r["sum_rate"]))]
        ax[0].plot([x[1] for x in q], [x[2] for x in q], color=c, marker=k, ls=ls, label=short.get(m, m))
    xs = sorted({float(r["x"]) for r in R if r["sweep"] == "mismatch" and r["x"] not in ("zero", "random")} | {0.})
    for m in ("TIDE w/o mismatch model", TIDE, MATCHED, ORACLE):
        c, k, ls = sty[m]; q = {r["x"]: r for r in R if r["sweep"] == "mismatch" and float(r["mu"]) == hi and r["method"] == m}
        y = [100 * float(q["random" if x == 0 else f"{x:+g}"]["violation_rate"]) for x in xs]; ax[1].plot(xs, y, color=c, marker=k, ls=ls, label=short.get(m, m) if m == ORACLE else None)
        ax[1].plot([xs[0] - 3.2], [100 * float(q["zero"]["violation_rate"])], color=c, marker=k, ls="", markerfacecolor="white")
    ax[0].set_xscale("log"); ax[0].set_xlim(1, 100); ax[0].set_xticks([1, 3, 10, 30, 100]); ax[0].set_xticklabels(["1", "3", "10", "30", "100"]); ax[0].minorticks_off()
    ax[0].set_xlabel("PU violation rate (%)\n(a) Rate-protection trade-off"); ax[0].set_ylabel("SU spectral eff. (bit/s/Hz)")
    ax[1].set_xticks([xs[0] - 3.2] + [x for x in xs if x % 3 == 0]); ax[1].set_xticklabels(["none"] + [f"{x:+g}" if x else "0" for x in xs if x % 3 == 0], fontsize=6.3); ax[1].axvline(xs[0] - 1.6, color="0.6", lw=.5)
    ax[1].set_xlabel("Mismatch offset (dB)\n(b) PU SNR mismatch", fontsize=7.5); ax[1].set_ylabel(f"PU violation rate (%), $\\mu$ = {hi:g}", labelpad=1)
    h, l = ax[0].get_legend_handles_labels(); h2, l2 = ax[1].get_legend_handles_labels()
    fig.legend(h + h2, l + l2, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5, .93), columnspacing=.8, handletextpad=.3)
    fig.savefig(os.path.join(G_, "tradeoff_robustness.pdf")); plt.close(fig); log(f"\n[tables] {T_}  [figures] {G_}")
    if os.path.isfile(os.path.join(out, "sweeps_all.csv")):
        _fig_all(cfg, out, G_, R + read_csv(os.path.join(out, "sweeps_all.csv")), allr, plt)


def _fig_all(cfg, out, G_, R, allr, plt):
    """tradeoff_robustness_all_methods.pdf: (a) SU spectral efficiency vs. PU violation rate, (b) PU violation rate vs. PU SNR mismatch, every method."""
    lo, hi = cfg["table_mu"][0], cfg["table_mu"][-1]
    sty = {TIDE: ("#d62728", "o", "-", 2.0), "TIDE w/ training atoms only": ("#ff9896", "P", "--", 1.0), "TIDE w/ N-HiTS": ("#8c564b", "h", "--", 1.0),
           "TIDE w/ fixed weights": ("#bcbd22", "X", "--", 1.0), "TIDE w/ Markov only": ("#17becf", "d", "--", 1.0), "TIDE w/ point estimate": ("#9467bd", "<", "--", 1.0),
           "TIDE w/o mismatch model": ("#e377c2", "v", "--", 1.0), MATCHED: ("#1f77b4", "s", "-", 1.0), "BLAST": ("#ff7f0e", "^", "-", 1.0),
           "DQN-DSS": ("#7f7f7f", ">", "-", 1.0), "AdapShare": ("#393b79", "p", "-", 1.0), "LBT": ("#2ca02c", "D", "", 1.0), ORACLE: ("#000000", "*", ":", 1.0)}
    short = {MATCHED: "Matched objective", "TIDE w/o mismatch model": "TIDE w/o SNR uncertainty", "TIDE w/ point estimate": "TIDE w/ single strength value",
             "TIDE w/ fixed weights": "TIDE w/ fixed expert weights", "TIDE w/ Markov only": "TIDE w/ online Markov only", ORACLE: "Perfect information"}
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.35), gridspec_kw={"width_ratios": [1.25, 1]}); fig.subplots_adjust(wspace=.22)
    for m, (c, k, ls, lw) in sty.items():
        if m == ORACLE:
            r = next(r for r in allr if r["method"] == m and float(r["mu"]) == lo); ax[0].axhline(float(r["sum_rate"]), color=c, ls=ls, lw=.9, label=short[m] + " (0 % violations)"); continue
        if m == "LBT":
            r = next(r for r in allr if r["method"] == m and float(r["mu"]) == lo); q = [(0, 100 * float(r["violation_rate"]), float(r["sum_rate"]))]
        else:
            q = sorted({float(r["x"]): (float(r["x"]), 100 * float(r["violation_rate"]), float(r["sum_rate"])) for r in R
                        if r["sweep"] == ("price" if m == "BLAST" else "mu") and r["method"] == m}.values())
        if q:
            ax[0].plot([x[1] for x in q], [x[2] for x in q], color=c, marker=k, ls=ls, lw=lw, ms=3.2 if lw < 2 else 3.8, label=short.get(m, m), zorder=5 if m == TIDE else 3)
    xs = sorted({float(r["x"]) for r in R if r["sweep"] == "mismatch" and r["x"] not in ("zero", "random")} | {0.})
    for m, (c, k, ls, lw) in sty.items():
        q = {r["x"]: r for r in R if r["sweep"] == "mismatch" and float(r["mu"]) == hi and r["method"] == m}
        if not q:
            continue
        y = [100 * float(q["random" if x == 0 else f"{x:+g}"]["violation_rate"]) for x in xs]
        ax[1].plot(xs, y, color=c, marker=k, ls=ls if ls else "-", lw=lw, ms=3.2 if lw < 2 else 3.8, zorder=5 if m == TIDE else 3)
        ax[1].plot([xs[0] - 3.2], [100 * float(q["zero"]["violation_rate"])], color=c, marker=k, ls="", ms=3.2, markerfacecolor="white")
    ax[0].set_xscale("log"); ax[0].set_xlim(1, 100); ax[0].set_xticks([1, 3, 10, 30, 100]); ax[0].set_xticklabels(["1", "3", "10", "30", "100"]); ax[0].minorticks_off()
    ax[0].set_xlabel("PU violation rate (%)\n(a) Rate-protection trade-off"); ax[0].set_ylabel("SU spectral efficiency (bit/s/Hz)")
    ax[1].set_xticks([xs[0] - 3.2] + [x for x in xs if x % 3 == 0]); ax[1].set_xticklabels(["none"] + [f"{x:+g}" if x else "0" for x in xs if x % 3 == 0]); ax[1].axvline(xs[0] - 1.6, color="0.6", lw=.5)
    ax[1].set_xlabel("Mismatch offset (dB)\n(b) PU SNR mismatch"); ax[1].set_ylabel(f"PU violation rate (%), $\\mu$ = {hi:g}", labelpad=1)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(.5, .9), columnspacing=1.0, handletextpad=.4, fontsize=6.8)
    fig.savefig(os.path.join(G_, "tradeoff_robustness_all_methods.pdf")); plt.close(fig)


def main():
    global _LOG
    ap = argparse.ArgumentParser(); ap.add_argument("--input"); ap.add_argument("--out"); ap.add_argument("--device"); ap.add_argument("--quick", action="store_true")
    ap.add_argument("--stage", default="all", help="all or a comma list of share,cv,sweeps,sweeps_all,tables"); a = ap.parse_args(); cfg = dict(CONFIG)
    if a.quick:
        cfg.update(QUICK); cfg["out"] += "_quick"
        INPUT_CANDIDATES.insert(0, os.path.join(HERE, "dyspan_forecasting_results_quick"))
    for k in ("input", "out", "device"):
        if getattr(a, k):
            cfg[k] = getattr(a, k)
    p = find_input(cfg)
    if p is None:
        sys.exit("sharing_input_eta6.npz not found: run dyspan_forecasting.py first, or pass its result folder with --input.")
    out = cfg["out"]; os.makedirs(out, exist_ok=True); _LOG = open(os.path.join(out, "run_log.txt"), "a", encoding="utf-8")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu") if cfg["device"] == "auto" else torch.device(cfg["device"])
    D, fc, meta, h = load_input(p); cfg.update(C=meta["C"], eta_db=float(meta["eta"])); st = Store(cfg, out, h); S = ["share", "cv", "sweeps", "sweeps_all", "tables"] if a.stage == "all" else a.stage.split(",")
    cfg["rl_seeds"] = [s for s in cfg["rl_seeds"] if s < len(fc["gem"])]
    log(f"\n==== {time.strftime('%Y-%m-%d %H:%M:%S')}  device {dev}  input {p}  bands {list(D)}  test slots {sum(len(d['w']['te']['start']) for d in D.values())}  out {out}")
    json.dump(cfg, open(os.path.join(out, "config_used.json"), "w"), indent=1, default=str)
    if "share" in S: stage_share(cfg, st, dev, out, D, fc, meta)
    if "cv" in S: stage_cv(cfg, dev, out)
    if "sweeps" in S: stage_sweeps(cfg, st, dev, out, D, fc)
    if "sweeps_all" in S: stage_sweeps_all(cfg, st, dev, out, D, fc)
    if "tables" in S: stage_tables(cfg, out)


if __name__ == "__main__":
    main()
