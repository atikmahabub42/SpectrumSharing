# Forecast and Share

**Lightweight occupancy prediction and adaptive spectrum sharing on real-world RF measurements**

This repository contains the code of the paper *"Forecast and Share: Lightweight Occupancy Prediction and Adaptive Spectrum Sharing on Real-World RF Measurements"* (A. Mahabub, T. Djerafi, S. Vakili; submitted to IEEE DySPAN 2027). It uses the public Fireworks multi-band RF dataset, recorded inside the crowd of a mass gathering ([IEEE DataPort, DOI 10.21227/f2rv-ms26](https://ieee-dataport.org/documents/real-world-multi-band-rf-dataset-mass-gathering-event-spectrum-analysis-framework)).

| Step | Script | Proposed method | Compared with |
|---|---|---|---|
| 1 | `dyspan_forecasting.py` | **GEM** (Gated Expert Mixture): nine analytical occupancy predictors combined by a small learned gate, followed by a calibration in the logit domain | N-HiTS, SpectrumFM, iTransformer, PatchTST, Bi-ConvLSTM, persistence, window mean, historical rate, GEM ablations |
| 2 | `dyspan_sharing.py` | **TIDE**: fusion of occupancy estimates, probabilistic models of the received strength and of the PU receiver SNR, expected-utility channel and power allocation | LBT, BLAST (auction), DQN-DSS, AdapShare, matched-objective baseline, TIDE ablations, perfect-information reference |

```
 PSD sweeps of the dataset ──► [1] dyspan_forecasting.py ──► dyspan_forecasting_results/
                                    labels, split, GEM + baselines      │ sharing_input_*.npz
                                                                        ▼
                               [2] dyspan_sharing.py ──────────► dyspan_sharing_results/
                                    trace-driven sharing, TIDE + baselines
```

The paper has no sensing stage and no federated learning; the code contains neither.

---

## Contents

1. [Repository layout](#1-repository-layout)
2. [Installation](#2-installation)
3. [Dataset](#3-dataset)
4. [Quick check on synthetic data](#4-quick-check-on-synthetic-data)
5. [Step 1: labels and forecasting](#5-step-1-labels-and-forecasting-dyspan_forecastingpy)
6. [Step 2: spectrum sharing](#6-step-2-spectrum-sharing-dyspan_sharingpy)
7. [Where each part of the paper comes from](#7-where-each-part-of-the-paper-comes-from)
8. [Configuration, caching and reproducibility](#8-configuration-caching-and-reproducibility)
9. [Troubleshooting](#9-troubleshooting)
10. [Citation, license and acknowledgment](#10-citation-license-and-acknowledgment)

---

## 1. Repository layout

```
.
├── dyspan_forecasting.py          # step 1: data, occupancy labels, chronological split, GEM and baselines
├── dyspan_sharing.py              # step 2: trace-driven spectrum sharing, TIDE and baselines
├── tests/
│   ├── make_synthetic_session.py  # tiny synthetic stand-in for the PSD data (testing only)
│   └── smoke_test.py              # end-to-end check of both scripts in a few minutes
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

Each script is a single self-contained file. It runs with no arguments (the defaults are the paper's settings), seeds every random generator deterministically, and resumes from its own cache after an interruption.

## 2. Installation

Python 3.9 or newer. Both steps run on a CPU; a CUDA GPU is optional.

```bash
git clone https://github.com/atikmahabub42/SpectrumSharing.git
cd SpectrumSharing

python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate

# PyTorch first, for your platform (see https://pytorch.org/get-started/locally/), e.g. CPU only:
pip install torch --index-url https://download.pytorch.org/whl/cpu

pip install -r requirements.txt
```

Dependencies: `torch`, `numpy`, `matplotlib` (tables and figures), and `h5py` (only when the data are read from the exported `.h5` file).

## 3. Dataset

1. Download the release from [IEEE DataPort](https://ieee-dataport.org/documents/real-world-multi-band-rf-dataset-mass-gathering-event-spectrum-analysis-framework) (CC BY 4.0). Only the **PSD tier** is used; the raw I/Q recordings are not needed.
2. Place the files in `data/fireworks_rf_dataset/` (or anywhere else, see below):

   ```
   data/fireworks_rf_dataset/
   ├── session_meta.json             # capture configuration and band plan
   ├── sweeps_wifi0_<serial>.csv     # one row per dwell (tile visit): band, time, tile limits, gain, PSD row
   └── psd_wifi0_<serial>.f16        # float16 PSD rows, 1024 bins per dwell
   ```

   The exported HDF5 file (`export/*.h5`, groups `/sweeps` and `/psd`) can be used instead of the three files.
3. Tell step 1 where the data are, in one of three ways:
   - `python dyspan_forecasting.py --data PATH` (a folder or the `.h5` file),
   - the environment variable `DYSPAN_DATA=PATH`,
   - or the default locations `./data/fireworks_rf_dataset`, `./data`, or the current folder.

**PSD format.** Each dwell is a Welch estimate over the first 525 312 samples (21.0 ms) of a tile visit at 25 MS/s: M = 512 Hann-windowed segments of N = 2048 samples with 50 % overlap. The 2048-point periodogram (12.2 kHz bins) is stored as 1024 bins of 24.4 kHz, obtained by averaging adjacent pairs of bins in linear power; the values are in dB relative to ADC full scale. Bin *k* of a row spans `center_hz + (k - 512) * samp_rate_hz / 1024`.

## 4. Quick check on synthetic data

Before the full run, check that everything works on your machine:

```bash
python tests/smoke_test.py            # a few minutes on a laptop CPU
```

It writes a small **synthetic** session in the DataPort layout (`tests/make_synthetic_session.py`) and runs both scripts with `--quick` (few epochs, seeds and sweep points) into `smoke_test_run/`. It only tests the code; never use its numbers.

## 5. Step 1: labels and forecasting (`dyspan_forecasting.py`)

```bash
python dyspan_forecasting.py                                   # everything, paper settings
python dyspan_forecasting.py --data PATH --out DIR --device cpu
python dyspan_forecasting.py --stage forecast,tables           # selected stages only
```

What it does:

- **Bands.** Each band is divided into C = 32 equal sub-channels; the PSD of a sub-channel is the linear mean of its bins. U-NII-2C and U-NII-4 are excluded (43 sweeps only), and bands whose training occupancy is below 2 % are excluded (U-NII-2A, lower 6 GHz). The evaluation uses ISM, U-NII-1 and U-NII-3.
- **Labels.** Excess power `s = (P - L) - N`, where `L` is the receiver noise level of the dwell (corrects tiles recorded with the gain of the previous tile) and `N` the 10th percentile per sub-channel. Both are estimated on the **training period only** and then frozen. A sub-channel is occupied when `s > eta`, with `eta = 6 dB`. `--labels defined` switches the level correction off.
- **Split.** Chronological per band, 65 / 15 / 20 % of the windows for training / validation / test, with W + H = 8 windows removed at each border so that no sweep belongs to two periods. A blocked 4-fold cross-validation is run in addition; all statistics and hyperparameters are re-estimated inside each fold.
- **Models.** Input window W = 6 sweeps, horizons H = 2, all horizons predicted jointly. Learned models: binary cross-entropy, AdamW (batch 32, weight decay 1e-4), at most 300 epochs, early stopping on the validation loss (patience 30), learning rate chosen from {3e-4, 1e-3, 3e-3} on the validation loss, 5 seeds.

Stages (`--stage`, comma separated; default `all`):

| Stage | Content |
|---|---|
| `data` | band selection, labels, split, occupancy and strength statistics |
| `verify` | leakage check: no sweep shared between periods; noise floor, gain table and training labels unchanged when validation/test data are altered |
| `forecast` | GEM, its ablations and all baselines; cost (parameters, FLOPs, CPU latency); export of `sharing_input_eta*.npz` for step 2 (eta = 6 dB plus 3 and 9 dB) |
| `cv` | blocked 4-fold cross-validation; exports `sharing_input_fold*.npz` |
| `window` | sensitivity to the window W and the horizon H (validation period) |
| `reduced` | training-data efficiency with 25 % and 50 % of the training windows |
| `tables` | LaTeX tables and PDF figures from the CSV files |

Main outputs in `dyspan_forecasting_results/`: `bands_overview.csv`, `forecast.csv`, `forecast_per_band.csv`, `gem_gate.csv`, `cv_forecast_summary.csv`, `window_study.csv`, `reduced_data.csv`, `eta_forecast.csv`, `cost_forecast.csv`, `strength_percentiles.csv`, `strength_persistence.csv`, `strength_prediction.csv`, `tables/*.tex`, `figures/*.pdf`, and the input files of step 2.

## 6. Step 2: spectrum sharing (`dyspan_sharing.py`)

```bash
python dyspan_sharing.py                                       # everything, paper settings
python dyspan_sharing.py --input dyspan_forecasting_results --out DIR --device cpu
python dyspan_sharing.py --stage share,tables                  # selected stages only
```

The step reads only the files exported by step 1 (labels, excess power, split, GEM and N-HiTS forecasts); it does not need the raw data.

- **Trace-driven network.** The PU occupancy and strengths are the measured test sweeps. K = 48 SU links of 2–8 m in a 15 × 15 m area, gains `g = 10^((40 - 30 log10 max(d, 0.5) + X)/10)` with 4 dB log-normal shadowing, powers {0.03, 0.1, 0.3, 1} relative to the maximum, one PU receiver at the centre. Gains are frequency-flat and constant over a realization; 30 realizations, identical for all methods.
- **PU receiver.** The PU receiver SNR deviates from the sensed strength by `Delta ~ N(0, (4 sqrt 2)^2) dB`. A violation occurs when the PU link is feasible without SUs but its SINR falls below gamma = 3 dB. Utility = SU sum rate − mu × violations, with mu = 10 and 30.
- **Timing.** At sweep t every method uses the information up to t and the one-step forecast; the allocation is evaluated once with the measured occupancy and strength of sweep t + 1.
- **Methods.** TIDE (8 training quantiles + 4 observation-conditioned strength atoms, 15 mismatch atoms, greedy allocation + 2 local-search passes); TIDE ablations (N-HiTS forecaster, fixed expert weights selected on validation, online Markov only, single strength value, no PU SNR uncertainty, training atoms only); LBT; BLAST (auction without language-model agents, collision price selected on validation for each mu); DQN-DSS and AdapShare (rewards replaced by the same utility, retrained for each mu, 3 seeds); matched-objective baseline (same utility, gains, powers and planner as TIDE, but the GEM forecast as belief, one strength value and Delta = 0); perfect-information reference (same search with the realized values).

Stages (`--stage`, comma separated; default `all`):

| Stage | Content |
|---|---|
| `share` | all methods at mu = 10 and 30 on the chronological split, paired bootstrap intervals, cost per decision by component |
| `cv` | the same on the four folds of the cross-validation |
| `sweeps` | mu sweep, BLAST collision-price sweep, PU SNR mismatch (zero, random, systematic offsets), channel-gain errors, other labeling thresholds eta |
| `sweeps_all` | the same mu and mismatch sweeps for the TIDE ablations and for DQN-DSS / AdapShare (retrained for each mu) |
| `tables` | LaTeX tables and PDF figures from the CSV files |

Main outputs in `dyspan_sharing_results/`: `sharing.csv`, `sharing_per_band.csv`, `cv_sharing_summary.csv`, `cost_sharing.csv`, `sweeps.csv`, `sweeps_all.csv`, `tables/*.tex`, `figures/tradeoff_robustness.pdf`, `figures/tradeoff_robustness_all_methods.pdf`.

**Run time.** Most of step 2 runs in minutes on a CPU. The stages `share`, `cv` and especially `sweeps_all` retrain DQN-DSS, which takes several minutes per training; plan for a few hours for the complete run.

## 7. Where each part of the paper comes from

| Paper | Script | File |
|---|---|---|
| Fig. 1 (spectrum, occupancy with split boundaries, strength CDF) | step 1 | `figures/dataset_and_strength_cdf.pdf` |
| Section III numbers (band selection, occupancy, strength percentiles) | step 1 | `bands_overview.csv`, `strength_percentiles.csv`, `tables/tab_occupancy.tex`, `tables/tab_strength.tex` |
| Table II (forecasting, chronological and 4-fold) | step 1 | `tables/tab_forecasting.tex`, `tables/tab_forecasting_4fold.tex`, `forecast.csv`, `cv_forecast_summary.csv`, `cost_forecast.csv` |
| Fig. 2 (training-data efficiency) | step 1 | `figures/reduced_data.pdf`, `reduced_data.csv` |
| W / H sensitivity, gate weights, strength persistence | step 1 | `window_study.csv`, `gem_gate.csv`, `strength_persistence.csv`, `strength_prediction.csv` |
| Table III (sharing and TIDE ablation) | step 2 | `tables/tab_sharing_mu10.tex`, `tables/tab_sharing_mu30.tex`, `sharing.csv`, `cost_sharing.csv`, `cv_sharing_summary.csv` |
| Fig. 3 (rate–protection trade-off, PU SNR mismatch) | step 2 | `figures/tradeoff_robustness.pdf`, `sweeps.csv`, `tables/tab_mismatch_mu*.tex` |
| Table IV (labeling threshold, channel-gain errors) | step 2 | `sweeps.csv` (rows `eta` and `gain_error`) |

## 8. Configuration, caching and reproducibility

- **Settings.** All parameters are in the `CONFIG` dictionary at the top of each script, with comments; `QUICK` holds the reduced settings of `--quick`. The settings actually used are written to `config_used.json` in every output folder.
- **Seeding.** Every unit of work (model, seed, fold, sweep point) derives its own seed from a fixed base seed and its name, so runs are deterministic on the same hardware and software and do not depend on the order of the stages.
- **Caching and resuming.** Finished units are stored under `parts_*/` in the output folder; rerunning a command skips them. The folder name is a fingerprint of the relevant settings (in step 2 also of the input file), so a changed setting is recomputed instead of reusing stale results. After replacing the data, or for a completely fresh run, delete the output folder.
- **Causality.** Noise floor, receiver levels, statistics, quantiles and all fitted parameters use the training period only; the validation period is used only for early stopping and for selecting learning rates, the BLAST collision price and the fixed expert weights. Smoothing is used only in figures, never as an input.

## 9. Troubleshooting

| Message | Cause and fix |
|---|---|
| `PSD data not found` | pass `--data PATH` or set `DYSPAN_DATA`; the folder must contain `sweeps_*.csv` and `psd_*.f16`, or pass the `.h5` file |
| `sharing_input_eta6.npz not found` | run step 1 first, or pass its output folder with `--input` |
| `simulated dwells in the data: refused` | the session contains simulated dwells; use the real release |
| `matplotlib missing: figures skipped` | `pip install matplotlib`, then rerun with `--stage tables` |
| figure labels cut off | font differences between systems; rerun `--stage tables` after installing the Times/Liberation Serif fonts, or adjust the figure size in the plotting function |

## 10. Citation, license and acknowledgment

If you use this code, please cite the paper and the dataset (see `CITATION.cff`):

```bibtex
@inproceedings{mahabub2027forecast,
  author    = {Atik Mahabub and Tarek Djerafi and Shervin Vakili},
  title     = {Forecast and Share: Lightweight Occupancy Prediction and Adaptive Spectrum Sharing on Real-World {RF} Measurements},
  booktitle = {IEEE International Symposium on Dynamic Spectrum Access Networks (DySPAN)},
  year      = {2027},
  note      = {submitted}
}

@misc{mahabub2026dataset,
  author    = {Atik Mahabub and Shervin Vakili},
  title     = {A Real-World Multi-Band {RF} Dataset from a Mass Gathering Event: Spectrum Analysis Framework},
  publisher = {IEEE DataPort},
  year      = {2026},
  doi       = {10.21227/f2rv-ms26}
}
```

The code is released under the MIT License (see `LICENSE`); the dataset is released by its authors under CC BY 4.0.

This work was supported by the Natural Sciences and Engineering Research Council of Canada (NSERC) grant RGPIN-2024-06358.
