"""Trains a binary confirmation model: "Rau La" (any of the 4 merged leafy
greens) vs "Dau Cove" (cowpea). Added because real-world testing found the
production 6-class GuidedDCNet classifier (food_classification_6class.py)
confusing Dau Cove for Rau La on FLAMENIR -- confirmed structurally: in
derivative-feature space, Rau La/Dau Cove's centroid distance (0.42) is
smaller than EITHER class's own within-class spread (~1.3-1.4), the
smallest gap of any pair among the 6 production categories, and smaller
even between Dau Cove and each of the 4 original (unmerged) leafy types
individually (0.30-1.15) -- so this isn't a merging artifact, the two
genuinely look alike in bulk NIR absorbance on this machine.

A flat linear separator (PCA+LDA, same approach as train_leafy_pca_lda.py)
only reaches ~56% balanced accuracy on FLAMENIR for this pair -- not
useful. A nonlinear one (PCA+RandomForest) reaches ~88% -- confirming the
two aren't *inherently* inseparable, the production model just isn't
exploiting the signal. OCEANFX does not have this problem (LDA alone
already gets ~89%), so this script's two recipes differ the same way
train_leafy_pca_lda.py's do.

No new data collection needed for this: trained directly on
{DATASET_ROOT}/{machine}/ALL_downsampled3_6class.csv, which already holds
Rau La (merged) and Dau Cove from the same scanning session -- position/
scan-condition doesn't affect Dau Cove's spectrum (confirmed; it's not a
flat leaf with an inner/outer face like the leafy greens), so this data,
unlike the 4-way leafy split, is not sensitive to the "La 2" position
requirement that train_leafy_pca_lda.py's model needs.

Deployment (see deploy_utils.py's _resolve_leafy_subtype()): whenever the
6-class model predicts Rau La, this binary model should run FIRST; if it
says Dau Cove, use that category directly (skip the 4-way leafy
resolution); otherwise proceed to the existing 4-way leafy_pca_lda model
as before. No change to the production 6-class GuidedDCNet checkpoint
itself.

Usage: python3 train_leafy_daucove_binary.py [FLAMENIR OCEANFX]
Output: checkpoint/leafy_daucove_binary/{machine}/model.joblib, a dict:
  {"pipeline": sklearn Pipeline,
   "classes": ["Dau Cove", "Rau La"] (alphabetical, sklearn's own order),
   "cv_balanced_accuracy": (mean, std) across StratifiedGroupKFold(5)
                           folds on `_group_id` (leakage-safe: repeated
                           scans of one physical sample never split
                           across train/test).}
"""
import os
import sys

import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dataset.preprocessing import preprocess_spectra

load_dotenv()

SEED = 42
OUT_DIR = "checkpoint/leafy_daucove_binary"
LEAFY_CATEGORIES = {"Xà Lách", "Cải Bẹ Xanh", "Cải Thìa", "Mồng Tơi"}
RAU_LA_LABEL = "Rau Lá"
DAU_COVE_LABEL = "Đậu Cove"

RECIPES = {
    "FLAMENIR": {"n_pca": 30, "clf": lambda: RandomForestClassifier(
        n_estimators=300, random_state=SEED)},
    "OCEANFX": {"n_pca": 30, "clf": lambda: LinearDiscriminantAnalysis()},
}


def load_data(machine: str):
    path = f"{os.environ['DATASET_ROOT']}/{machine}/ALL_downsampled3_6class.csv"
    df = pd.read_csv(path)
    w_cols = [c for c in df.columns if c.startswith("w_")]
    X_raw = df[w_cols].values.astype(np.float32)
    X_pp, keep = preprocess_spectra(X_raw)
    df = df.iloc[keep].reset_index(drop=True)
    mask = df["category"].isin([RAU_LA_LABEL, DAU_COVE_LABEL])
    X = X_pp[mask.values]
    y = df["category"][mask].values
    groups = df["_group_id"][mask].values
    return X, y, groups


def run(machine: str):
    recipe = RECIPES[machine]
    X, y, groups = load_data(machine)
    print(f"[{machine}] n={len(y)}  {pd.Series(y).value_counts().to_dict()}")

    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    baccs = []
    for tr_idx, te_idx in splitter.split(X, y, groups):
        pipeline = make_pipeline(StandardScaler(), PCA(n_components=recipe["n_pca"], random_state=SEED),
                                 recipe["clf"]())
        pipeline.fit(X[tr_idx], y[tr_idx])
        baccs.append(balanced_accuracy_score(y[te_idx], pipeline.predict(X[te_idx])))
    cv_mean, cv_std = float(np.mean(baccs)), float(np.std(baccs))
    print(f"[{machine}] 5-fold group CV balanced accuracy: {cv_mean:.4f} +/- {cv_std:.4f}  "
          f"(per fold: {[round(b, 3) for b in baccs]})")

    # Final model fit on all available data for deployment.
    final_pipeline = make_pipeline(StandardScaler(), PCA(n_components=recipe["n_pca"], random_state=SEED),
                                   recipe["clf"]())
    final_pipeline.fit(X, y)

    out_dir = f"{OUT_DIR}/{machine}"
    os.makedirs(out_dir, exist_ok=True)
    joblib.dump({
        "pipeline": final_pipeline,
        "classes": sorted(set(y)),
        "cv_balanced_accuracy": (cv_mean, cv_std),
    }, f"{out_dir}/model.joblib")
    print(f"[{machine}] saved -> {out_dir}/model.joblib")


if __name__ == "__main__":
    machines = sys.argv[1:] or ["FLAMENIR", "OCEANFX"]
    for m in machines:
        run(m)
