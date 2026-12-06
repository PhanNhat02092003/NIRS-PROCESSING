"""Tests whether averaging each substance's calibrated probability over N
repeated scans of the SAME physical sample (same `_group_id`), before
applying the decision threshold, fixes the scan-to-scan instability found
in infer_substances_detection (deploy_utils.py) -- see conversation
history: 3-20 distinct detected-substance combinations per 25-31 real
repeated scans of one physical FLAMENIR sample, with Flutolanil /
Chlopyrifos Methyl as chronic false-positive "ghosts".

Method, per substance, per group, per ensemble size N in ENSEMBLE_SIZES:
  - BOOT_TRIALS times: draw N scan indices (with replacement) from that
    group's real repeated scans, average their 5-fold-ensembled calibrated
    probability (reuses deploy_utils._smartnir_ensemble -- same probability
    the live API would compute per scan), threshold once against that
    substance's own avg_thr.
  - Aggregate over groups:
      FP_rate  = P(decide "present") over truly-absent groups' trials
      TP_rate  = P(decide "present") over truly-present groups' trials (recall)
      agreement = mean, per group, of the trial-majority agreement rate
                  (1.0 = every trial reaches the same decision -- the
                  stability this is meant to fix)

N=1 reproduces today's per-scan behavior (one real scan straight through
the existing pipeline, no averaging) and is the baseline all other N are
compared against.

Usage: python3 experiment_multiscan_ensemble.py [MACHINE] [SUBSTANCE ...]
Env: ENSEMBLE_SIZES (comma list, default "1,3,5,10,25"), BOOT_TRIALS (default 200)
"""
import os
import sys

import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv

sys.path.insert(0, os.path.dirname(__file__))
from deploy_utils import SUBSTANCES, _food_onehot, _preprocess, _smartnir_ensemble  # noqa: E402

load_dotenv()

ENSEMBLE_SIZES = [int(x) for x in os.environ.get("ENSEMBLE_SIZES", "1,3,5,10,25").split(",")]
BOOT_TRIALS = int(os.environ.get("BOOT_TRIALS", 200))
SEED = 42


def run(machine: str, substances):
    root = os.environ["DATASET_ROOT"]
    df = pd.read_csv(f"{root}/{machine}/ALL_downsampled3.csv")
    w_cols = sorted((c for c in df.columns if c.startswith("w_")), key=lambda c: int(c.split("_")[1]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X = df[w_cols].values.astype(np.float32)
    Xp = _preprocess(X, machine)
    Ft = torch.tensor(_food_onehot(df["category"].tolist()), device=device)
    group_ids = df["_group_id"].values
    groups = np.unique(group_ids)
    rng = np.random.default_rng(SEED)

    print(f"\n=== {machine} ===  {len(df)} rows, {len(groups)} groups, "
          f"ensemble sizes={ENSEMBLE_SIZES}, trials={BOOT_TRIALS}")

    for substance in substances:
        data_dir = f"data/substance_regression/stage1_smartnir_downsampled/{machine}/{substance}"
        ckpt_dir = f"checkpoint/substance_regression/stage1_smartnir_downsampled/{machine}/{substance}"
        avg_prob, avg_thr = _smartnir_ensemble(Xp, Ft, data_dir, ckpt_dir, substance, device)
        if avg_prob is None:
            print(f"  {substance:<20} NO CHECKPOINT (skip)")
            continue

        conc = df[substance].values
        present_group = {}
        for g in groups:
            present_group[g] = bool((conc[group_ids == g] != -1).any())

        print(f"  --- {substance} (thr={avg_thr:.4f}) ---")
        for N in ENSEMBLE_SIZES:
            fp_hits, fp_total = 0, 0
            tp_hits, tp_total = 0, 0
            agree_sum, agree_n = 0.0, 0
            for g in groups:
                idx = np.where(group_ids == g)[0]
                draws = rng.choice(idx, size=(BOOT_TRIALS, N), replace=True)
                decisions = (avg_prob[draws].mean(axis=1) > avg_thr).astype(int)
                maj = decisions.mean() >= 0.5
                agree = (decisions == maj).mean()
                agree_sum += agree
                agree_n += 1
                if present_group[g]:
                    tp_hits += decisions.sum()
                    tp_total += BOOT_TRIALS
                else:
                    fp_hits += decisions.sum()
                    fp_total += BOOT_TRIALS
            fp_rate = fp_hits / fp_total if fp_total else float("nan")
            tp_rate = tp_hits / tp_total if tp_total else float("nan")
            agreement = agree_sum / agree_n if agree_n else float("nan")
            print(f"    N={N:<3d} FP_rate(ghost)={fp_rate:.3f}  TP_rate(recall)={tp_rate:.3f}  "
                  f"stability={agreement:.3f}")


if __name__ == "__main__":
    args = sys.argv[1:]
    machine = args[0] if args else "FLAMENIR"
    substances = args[1:] or SUBSTANCES
    run(machine, substances)
