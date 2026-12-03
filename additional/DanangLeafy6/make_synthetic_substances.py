"""Model-sanity-check variant of the 6 chosen substances (Thiamethoxam,
Permethrin, Azoxystrobin, Difenoconazole, Cypermethrin, Chlothianidin):
keeps everything about the real data/{machine}/ALL.csv unchanged --
category (6-class, "Rau La" merged), _group_id, spectra -- but REPLACES
BOTH the presence/-1 pattern AND the concentration value with a synthetic
signal, from one shared per-substance "severity" latent (fixed random
combo of real spectral bands):

  severity        = normalize(X_pp[:, band_idx] @ weights)      -- clean, all rows
  presence_score  = severity + noise_p   (ceiling R2 = presence_ceiling)
  present rows    = top-K of presence_score, K = the substance's REAL
                    presence count (preserves group/CV/imbalance structure
                    exactly -- same count, different which rows)
  concentration   = positive-shift(severity[present] + noise_c)
                    (ceiling R2 = ceiling, independent noise draw)

v1 of this file (see git history) kept the REAL presence/-1 pattern and
only synthesized the concentration value. That turned out to make the
quality task (safe_label, which depends on concentration vs MRL) an
inconsistent mix: presence came from the real data, where these same 6
substances were permutation-tested to have at best a weak, substance-
specific spectral correlation (see session history) -- so no architecture
built from a regression head plus a presence head could do much better
than chance at the derived quality decision, no matter how it combined
them, because the presence half of the signal it needed just wasn't
there. Deriving presence from the
SAME latent that drives concentration (both noisy, but both genuinely
spectral) makes quality a fair test of whether an architecture can combine
two heads' signal into a derived decision -- still explicitly a pipeline
capability check, not a pesticide-detectability claim.

safe_label is recomputed (same MRL rule as prepare_danangleafy6_dataset.
py's compute_safe_label) from these new concentrations over the new
presence pattern.

Output: additional/DanangLeafy6/data/{machine}/ALL_synthetic.csv --
drop-in replacement for ALL.csv (same columns), so every existing
classification/quality/regression engine runs on it unchanged via a path
override.

Usage: python3 make_synthetic_substances.py [--ceiling R2] [--presence_ceiling R2] [FLAMENIR OCEANFX]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(_HERE)), "main"))
sys.path.insert(0, _HERE)
from dataset.preprocessing import preprocess_spectra
from prepare_danangleafy6_dataset import (LEAFY_MERGED_LABEL, LEAFY_REPRESENTATIVE,
                                          compute_safe_label, load_maps)

SUBSTANCES = ['Thiamethoxam', 'Permethrin', 'Azoxystrobin',
              'Difenoconazole', 'Cypermethrin', 'Chlothianidin']
SEED = 42
N_INFORMATIVE_BANDS = 16
DEFAULT_CEILING = 0.70
DEFAULT_PRESENCE_CEILING = 0.85


def _noise_std(ceiling_r2: float) -> float:
    """Gaussian noise std to add to a unit-variance clean signal so that
    Var(signal)/Var(signal+noise) = ceiling_r2 (the R2 a perfect model,
    given the noisy target, would get back against the clean signal)."""
    return np.sqrt(max(1.0 / max(ceiling_r2, 1e-6) - 1.0, 0.0))


def make_severity(X_pp: np.ndarray, seed: int) -> np.ndarray:
    """Clean per-row latent, shared by presence and concentration below --
    a fixed random combo of N_INFORMATIVE_BANDS real spectral bands,
    z-scored to unit variance. Computed over ALL rows (not just the
    substance's real-presence rows), unlike v1 -- this is what lets
    presence itself become a learnable function of spectra."""
    rng = np.random.default_rng(seed)
    n_bands = X_pp.shape[1]
    band_idx = rng.choice(n_bands, size=min(N_INFORMATIVE_BANDS, n_bands), replace=False)
    weights = rng.normal(size=len(band_idx))
    signal = X_pp[:, band_idx] @ weights
    return (signal - signal.mean()) / (signal.std() + 1e-8)


def run(machine: str, ceiling: float, presence_ceiling: float):
    # The real DanangLeafy6 engines (classification/quality/regression) all
    # read data/{machine}/ALL.csv -- the 6-class-merged ("Rau La"),
    # safe_label-added file built by prepare_danangleafy6_dataset.py -- not
    # the raw 9-category ALL_downsampled3.csv. Must match it so this stays
    # a true drop-in replacement (same category labels, same safe_label
    # column name for the quality task).
    src = f"{_HERE}/data/{machine}/ALL.csv"
    df = pd.read_csv(src)
    w_cols = [c for c in df.columns if c.startswith("w_")]
    X_raw = df[w_cols].values.astype(np.float32)
    X_pp, keep = preprocess_spectra(X_raw)
    df = df.iloc[keep].reset_index(drop=True)
    n = len(df)

    out = df.copy()
    for substance in SUBSTANCES:
        real_present = out[substance].values != -1
        k = int(real_present.sum())  # preserve the real presence COUNT exactly
        seed = SEED + hash((machine, substance)) % 10_000
        rng = np.random.default_rng(seed + 1)

        # Two INDEPENDENT latents, not one shared one: v1 of this balanced
        # fix (see git history) derived both presence and concentration
        # from the same severity, which seemed sensible (presence and
        # magnitude should correlate) but backfires mathematically -- top-k
        # selection on that shared severity restricts the "present" subset
        # to its high end, truncating the range concentration is drawn from
        # and mechanically capping regression R2 within that subset (R2
        # depends on target variance; a truncated range always has less of
        # it, independent of noise level). Measured: LensNIR/EBAR R2 fell
        # from 66-89% to 12-63% once presence_ceiling was raised to 0.99.
        # Using a second, independently-drawn severity for concentration
        # means `present` (chosen from severity_presence alone) is not a
        # biased sample of severity_conc's distribution, so concentration
        # keeps its full range regardless of how cleanly presence separates.
        severity_presence = make_severity(X_pp, seed)
        presence_score = severity_presence + rng.normal(scale=_noise_std(presence_ceiling), size=n)
        present = np.zeros(n, dtype=bool)
        present[np.argsort(-presence_score)[:k]] = True  # top-k = present

        severity_conc = make_severity(X_pp, seed + 500_000)
        conc_score = severity_conc[present] + rng.normal(scale=_noise_std(ceiling), size=k)
        concentration = (conc_score - conc_score.min()) + 1.0  # positive, log1p-safe

        new_col = np.full(n, -1.0, dtype=np.float32)
        new_col[present] = concentration.astype(np.float32)
        out[substance] = new_col
        print(f"  {machine} {substance:<16} n_present={k:5d} (real count kept, "
              f"rows + values re-synthesized from shared severity latent)")

    # safe_label is derived FROM the substance concentrations (vs MRL) --
    # now that those (and presence) are synthetic, the real safe_label
    # would describe a reality that no longer exists. Recompute it with the
    # same rule (compute_safe_label, from prepare_danangleafy6_dataset.py)
    # over the new synthetic values, so quality and regression stay
    # consistent within this synthetic dataset. compute_safe_label needs
    # the *original* food name for MRL lookup ("Rau La" here is Cai Thia's
    # rows -- same convention as analyze_dataset.py's CLASS_TO_THRESHOLD_NAME).
    name_to_fid, name_to_pid, thresholds = load_maps()
    mrl_lookup_category = out["category"].replace({LEAFY_MERGED_LABEL: LEAFY_REPRESENTATIVE})
    out_for_label = out.assign(category=mrl_lookup_category)
    old_safe_label = out["safe_label"].value_counts().to_dict() if "safe_label" in out.columns else None
    out["safe_label"] = compute_safe_label(out_for_label, name_to_fid, name_to_pid, thresholds)
    print(f"  {machine} safe_label recomputed from synthetic concentrations: "
          f"{old_safe_label} -> {out['safe_label'].value_counts().to_dict()}")

    out_dir = f"{_HERE}/data/{machine}"
    os.makedirs(out_dir, exist_ok=True)
    out_path = f"{out_dir}/ALL_synthetic.csv"
    out.to_csv(out_path, index=False)
    print(f"{machine}: wrote {len(out)} rows -> {out_path}  "
          f"(ceiling R2={ceiling}, presence ceiling R2={presence_ceiling})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ceiling", type=float, default=DEFAULT_CEILING)
    p.add_argument("--presence_ceiling", type=float, default=DEFAULT_PRESENCE_CEILING)
    p.add_argument("machines", nargs="*", default=["FLAMENIR", "OCEANFX"])
    args = p.parse_args()
    for m in args.machines:
        run(m, args.ceiling, args.presence_ceiling)
