"""Sanity-checks whether a pure-solution "characteristic shape" (built from
spectra-refs' pure HC<N> solutions, see parse_spectra_refs.py) actually
transfers to telling real present-vs-absent food-matrix scans apart in
{machine}/ALL_downsampled3.csv. If it doesn't (AUC ~0.5), the whole
sanity-gate idea is not viable and should not be built into deploy_utils.py.

Method per substance:
  1. Reference shape = 2nd derivative (Savitzky-Golay) of the mean C1
     (5000ppm, highest SNR) pure absorbance curve.
  2. For every real row (both substance-present: conc!=-1, and
     substance-absent: conc==-1), take the 2nd derivative of its own raw
     spectrum and Pearson-correlate it against the reference shape.
  3. Report AUC of that correlation score separating present vs absent.

Usage: python3 validate_substance_signatures.py MACHINE [SUBSTANCE ...]
"""
import sys

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from sklearn.metrics import roc_auc_score
from dotenv import load_dotenv
import os

load_dotenv()

TARGET_SUBSTANCES = ['Flutolanil', 'Chlopyrifos Methyl', 'Chlorothalonil',
                      'Permethrin', 'Triadimefon', 'Thiamethoxam']


def second_deriv(x, window=11, poly=2):
    return savgol_filter(x, window_length=window, polyorder=poly, deriv=2, axis=-1)


def run(machine, substances):
    root = os.environ["DATASET_ROOT"]
    df = pd.read_csv(f"{root}/{machine}/ALL_downsampled3.csv")
    w_cols = sorted((c for c in df.columns if c.startswith("w_")), key=lambda c: int(c.split("_")[1]))
    refs = pd.read_csv(f"data/pesticide_refs/{machine}/pure_absorbance.csv")
    ref_w_cols = [c for c in refs.columns if c.startswith("w_")]
    assert ref_w_cols == w_cols, "wavelength grid mismatch between refs and ALL_downsampled3"

    win = 11 if len(w_cols) >= 11 else (len(w_cols) // 2) * 2 - 1
    X = df[w_cols].values.astype(np.float64)
    X_d2 = second_deriv(X, window=win)

    print(f"\n=== {machine} ===")
    for substance in substances:
        sub_refs = refs[refs["substance"] == substance]
        if sub_refs.empty:
            print(f"  {substance:<20} NO REFERENCE DATA (skip)")
            continue
        c1 = sub_refs[sub_refs["ppm"] == sub_refs["ppm"].max()]
        ref_curve = c1[ref_w_cols].values.astype(np.float64).mean(axis=0)
        ref_d2 = second_deriv(ref_curve[None, :], window=win)[0]

        conc = df[substance].values
        present = conc != -1
        absent = ~present
        n_pos, n_neg = int(present.sum()), int(absent.sum())
        if n_pos < 5 or n_neg < 5:
            print(f"  {substance:<20} too few rows (pos={n_pos} neg={n_neg})")
            continue

        scores = np.array([np.corrcoef(X_d2[i], ref_d2)[0, 1] for i in range(len(X_d2))])
        y = present.astype(int)
        auc = roc_auc_score(y, scores)
        mean_pos, mean_neg = scores[present].mean(), scores[absent].mean()
        print(f"  {substance:<20} AUC={auc:.3f}  mean_corr(present)={mean_pos:+.3f}  "
              f"mean_corr(absent)={mean_neg:+.3f}  (n_pos={n_pos}, n_neg={n_neg})")


if __name__ == "__main__":
    machine = sys.argv[1] if len(sys.argv) > 1 else "FLAMENIR"
    substances = sys.argv[2:] or TARGET_SUBSTANCES
    run(machine, substances)
