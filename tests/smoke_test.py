#!/usr/bin/env python3
"""
smoke_test.py -- end-to-end check of both scripts on a tiny SYNTHETIC session (a few minutes on a laptop CPU)
=============================================================================================================
1. tests/make_synthetic_session.py writes a synthetic session folder in the DataPort layout,
2. dyspan_forecasting.py --quick runs every stage on it,
3. dyspan_sharing.py --quick runs every stage on the forecasting output.
Everything is written to ./smoke_test_run/. The numbers only show that the code runs; never report them.

usage:  python tests/smoke_test.py
"""
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN = os.path.join(ROOT, "smoke_test_run")
DATA, FC, SH = (os.path.join(RUN, x) for x in ("synthetic_session", "forecasting", "sharing"))


def step(name, cmd):
    print(f"\n{'=' * 78}\n[{name}] {' '.join(cmd)}\n{'=' * 78}", flush=True)
    t0 = time.time()
    if subprocess.run([sys.executable] + cmd, cwd=ROOT).returncode:
        sys.exit(f"[{name}] FAILED")
    print(f"[{name}] ok ({time.time() - t0:.0f} s)", flush=True)


step("synthetic data", [os.path.join("tests", "make_synthetic_session.py"), DATA])
step("forecasting", ["dyspan_forecasting.py", "--quick", "--data", DATA, "--out", FC, "--device", "cpu"])
step("sharing", ["dyspan_sharing.py", "--quick", "--input", FC, "--out", SH, "--device", "cpu"])
missing = [p for p in (os.path.join(FC, "forecast.csv"), os.path.join(FC, "sharing_input_eta6.npz"), os.path.join(SH, "sharing.csv"),
                       os.path.join(SH, "figures", "tradeoff_robustness.pdf")) if not os.path.isfile(p)]
if missing:
    sys.exit(f"missing outputs: {missing}")
print(f"\nSmoke test passed. Outputs in {RUN} (synthetic data: do not use the numbers).")
