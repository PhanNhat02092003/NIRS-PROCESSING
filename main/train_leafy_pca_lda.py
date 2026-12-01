"""Trains the model that resolves which of the 4 leafy-green categories
(Xa Lach, Cai Be Xanh, Cai Thia, Mong Toi) a sample actually is, for use
when the production 6-class GuidedDCNet classifier (see
food_classification_6class.py) predicts the merged "Rau La" label.

Trained on {DATASET_ROOT}/leafy-position-scan/{machine}/processed/ALL.csv,
position == "La 2" only (the inner leaf face -- found to give the best
separation among the 4 categories in analyze_leafy_positions.py). This CSV
holds several scanning sessions, distinguished by its "source" column
("original", "new-test-data-2026-11", "...-2026-11-25", "...-2026-11-29"):
the "source" column is what lets cv_accuracy below hold out an entire
session rather than a random split that could let two scans of the same
physical leaf land on both sides.

OCEANFX: plain SG+SNV + LDA, same approach that already generalized well
session-to-session -- left untouched.

FLAMENIR: SNV + 1st-derivative + RandomForest, PLUS class-balanced
drift-vector augmentation (see `augment_balanced_drift()`).

IMPORTANT correction (2026-12-01): the cv_accuracy this script reported
before this revision (up to ~93%) was inflated by a leaky evaluation
protocol -- it 5-fold-split the NEWEST session and put 80% of that same
session into the training set for every fold, so it was really measuring
"already learned most of this session, test on the rest of it", not
"never seen this session at all". Real accuracy on a brand-new, never-
scanned session is far lower: measured directly (train on strictly OLDER
sessions only, zero exposure, one clean pass over the entire newest
session) it's only ~60-62% for FLAMENIR's 4-way leafy split. This isn't a
modeling bug -- FLAMENIR's 128-point spectrum puts Cai Be Xanh/Xa Lach
(and, to a lesser extent, Cai Thia/Mong Toi) closer together than the
typical day-to-day instrument drift, so no hyperparameter tuning on this
feature representation alone fixes it. `augment_balanced_drift()` is the
one software-only mitigation found to help (+~7pp on average, validated
by rotating which session is held out across all 4 available sessions,
zero exposure each time) -- beyond that, real gains need more independent
scanning sessions or a per-day instrument calibration step, neither of
which this script can provide.

Usage: python3 train_leafy_pca_lda.py [FLAMENIR OCEANFX]
Output: checkpoint/leafy_pca_lda/{machine}/model.joblib, a dict:
  {"pipeline": sklearn Pipeline,
   "classes": sorted list of the 4 category names,
   "preprocess": "plain" | "derivative" -- which per-sample transform
                 deploy_utils.py's _resolve_leafy_subtype() must apply,
   "n_pca": chosen PCA n_components,
   "cv_accuracy": (mean, std) -- a TRUE, zero-exposure holdout estimate:
                  trained only on sessions older than NEWEST_SOURCE
                  (plus augmentation, if the recipe has one), evaluated
                  ONCE on the entire NEWEST_SOURCE session. mean/std are
                  across the per-category accuracies (how uneven the
                  result is across classes) -- there's only one clean
                  holdout pass, by design (no peeking, no averaging over
                  repeated folds that would re-introduce leakage).}
"""
import os
import sys

import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from scipy.signal import savgol_filter
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dataset.preprocessing import preprocess_spectra, savgol_smooth, snv

load_dotenv()

N_PCA_CANDIDATES = [10, 20, 30, 50, 80, 120, 180]
SEED = 42
LEAFY_SCAN_DIR = f"{os.environ['DATASET_ROOT']}/leafy-position-scan"
OUT_DIR = "checkpoint/leafy_pca_lda"
# The true-holdout eval below always holds out whichever scan session is
# most recent -- the actual production scenario (a session never seen
# during training) -- not a blind split of the full pool. Update this
# whenever a newer scanning session is folded into the CSV (merge_*.py
# scripts tag each one's rows with a distinct "source" value).
NEWEST_SOURCE = "new-test-data-2026-11-29"
FLAMENIR_N_PCA = 80
# Class-balanced drift-vector augmentation config (FLAMENIR only -- see
# augment_balanced_drift()). target_n: every category is topped up to
# roughly this many rows via synthetic drift-shifted copies (classes
# already at/above it are left alone). scale_lo/hi: each synthetic copy
# applies a randomly-scaled real inter-session drift vector -- scaling
# below 1.0 as well as above lets the model see partial *and*
# exaggerated versions of the drift it might encounter, not just exact
# replays of the 24 vectors actually observed.
FLAMENIR_AUGMENT = {"target_n": 1200, "scale_lo": 0.3, "scale_hi": 1.3, "n_tries_per_sample": 6}

RECIPES = {
    # preprocess_fn(X_raw) -> features; make_clf() -> a fresh untrained classifier.
    "OCEANFX": {
        "preprocess": "plain",
        "preprocess_fn": lambda X: snv(savgol_smooth(X)).astype(np.float32),
        "n_pca": None,  # picked via pick_best_n_pca
        "make_clf": LinearDiscriminantAnalysis,
        "augment": None,
    },
    "FLAMENIR": {
        "preprocess": "derivative",
        "preprocess_fn": lambda X: savgol_filter(snv(X), window_length=11, polyorder=2, deriv=1, axis=1).astype(np.float32),
        "n_pca": FLAMENIR_N_PCA,
        "make_clf": lambda: RandomForestClassifier(n_estimators=300, random_state=SEED),
        "augment": FLAMENIR_AUGMENT,
    },
}


def pick_best_n_pca(X, y, make_clf):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    max_n_pca = min(X.shape[1], int(X.shape[0] * 0.8)) - 1
    best = None
    for n_pca in N_PCA_CANDIDATES:
        if n_pca >= max_n_pca:
            continue
        model = make_pipeline(StandardScaler(), PCA(n_components=n_pca, random_state=SEED), make_clf())
        scores = cross_val_score(model, X, y, cv=skf)
        if best is None or scores.mean() > best[0]:
            best = (scores.mean(), scores.std(), n_pca)
    return best


def _session_drift_vectors(X_feat, y, sources):
    """Collects real observed inter-session drift vectors: for each
    category, the feature-space centroid difference between every pair of
    sessions that both have samples of that category. These are the raw
    material `augment_balanced_drift()` replays (at random scales) onto
    other samples, so the model sees synthetic copies that move the way
    this instrument/sample pool has actually been seen to move between
    scanning days, instead of generic noise."""
    vectors = []
    for cat in sorted(set(y)):
        centroids = {}
        for s in sorted(set(sources)):
            mask = (sources == s) & (y == cat)
            if mask.sum() == 0:
                continue
            centroids[s] = X_feat[mask].mean(axis=0)
        keys = list(centroids.keys())
        for i in range(len(keys)):
            for j in range(len(keys)):
                if i != j:
                    vectors.append(centroids[keys[j]] - centroids[keys[i]])
    if not vectors:
        return None
    return np.array(vectors)


def augment_balanced_drift(X_feat, y, sources, target_n, scale_lo, scale_hi, n_tries_per_sample, seed=SEED):
    """Tops every category up to roughly `target_n` rows with synthetic
    copies: pick a random real sample of that category, add a randomly-
    scaled real inter-session drift vector (see `_session_drift_vectors`)
    observed for that same category. Categories already at/above
    target_n are left untouched. This both (a) teaches the classifier to
    be less thrown by the specific kind of session-to-session movement
    this data has actually exhibited, and (b) rebalances classes that
    happen to have far fewer real samples (e.g. Cai Thia), which plain
    per-sample augmentation (same multiplier for every class) doesn't fix
    and which otherwise biases the classifier toward the larger classes.
    Returns (X_feat_augmented, y_augmented); if no drift vectors exist
    (e.g. only one session present), returns the inputs unchanged."""
    drift_vectors = _session_drift_vectors(X_feat, y, sources)
    if drift_vectors is None:
        return X_feat, y
    rng = np.random.RandomState(seed)
    aug_X, aug_y = [], []
    for cat in sorted(set(y)):
        idx = np.where(y == cat)[0]
        n_needed = max(0, target_n - len(idx))
        for _ in range(n_needed):
            base = idx[rng.randint(len(idx))]
            v = drift_vectors[rng.randint(len(drift_vectors))]
            scale = rng.uniform(scale_lo, scale_hi)
            aug_X.append(X_feat[base] + v * scale)
            aug_y.append(cat)
    if not aug_X:
        return X_feat, y
    return np.concatenate([X_feat, np.array(aug_X, dtype=X_feat.dtype)]), np.concatenate([y, np.array(aug_y)])


def cross_session_holdout(X_raw_old, y_old, src_old, X_raw_new, y_new, recipe):
    """TRUE, zero-exposure holdout: fits once on the older session(s)
    only (with augmentation applied, if the recipe has one -- using only
    those older sessions' own drift vectors, never anything derived from
    the holdout) and evaluates once on the ENTIRE newest session. No
    k-fold rotation here on purpose: rotating folds within the newest
    session (the old, now-corrected approach) necessarily puts most of
    that same session into training for every fold, which is exactly the
    leakage this function exists to avoid. Returns (mean, std) across the
    4 per-category accuracies, plus the dict of those per-category
    accuracies for logging."""
    preprocess_fn, make_clf, n_pca, augment_cfg = (
        recipe["preprocess_fn"], recipe["make_clf"], recipe["n_pca"], recipe["augment"])
    X_train = preprocess_fn(X_raw_old)
    y_train = y_old
    if augment_cfg:
        X_train, y_train = augment_balanced_drift(
            X_train, y_train, src_old,
            augment_cfg["target_n"], augment_cfg["scale_lo"], augment_cfg["scale_hi"],
            augment_cfg["n_tries_per_sample"])
    X_test = preprocess_fn(X_raw_new)
    this_n_pca = n_pca or pick_best_n_pca(X_train, y_train, make_clf)[2]
    pipe = make_pipeline(StandardScaler(), PCA(n_components=this_n_pca, random_state=SEED), make_clf())
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    per_class = {}
    for cat in sorted(set(y_new)):
        mask = y_new == cat
        per_class[cat] = float((pred[mask] == cat).mean())
    accs = np.array(list(per_class.values()))
    overall = float((pred == y_new).mean())
    return float(accs.mean()), float(accs.std()), per_class, overall


def run(machine: str):
    recipe = RECIPES[machine]
    csv_path = f"{LEAFY_SCAN_DIR}/{machine}/processed/ALL.csv"
    df = pd.read_csv(csv_path)
    sub = df[df["position"] == "Lá 2"]
    w_cols = [c for c in sub.columns if c.startswith("w_")]
    is_newest = sub.get("source", "original") == NEWEST_SOURCE

    X_old_raw = sub.loc[~is_newest, w_cols].values.astype(np.float32)
    y_old = sub.loc[~is_newest, "category"].values
    src_old = sub.loc[~is_newest, "source"].values if "source" in sub.columns else np.full(len(y_old), "original")
    X_new_raw = sub.loc[is_newest, w_cols].values.astype(np.float32)
    y_new = sub.loc[is_newest, "category"].values
    print(f"{machine}: n={len(sub)} (older session(s)={len(y_old)}, {NEWEST_SOURCE}={len(y_new)})")
    print("  " + sub["category"].value_counts().to_string().replace("\n", "\n  "))

    if len(y_new) > 0:
        acc_mean, acc_std, per_class, overall = cross_session_holdout(X_old_raw, y_old, src_old, X_new_raw, y_new, recipe)
        print(f"  TRUE holdout (zero exposure to {NEWEST_SOURCE}): overall={overall*100:.2f}%, "
              f"per-category mean={acc_mean*100:.2f}% (+/- {acc_std*100:.2f})")
        for cat, a in per_class.items():
            print(f"    {cat}: {a*100:.2f}%")
    else:
        acc_mean = acc_std = float("nan")

    # Shipped model: fit on everything (outlier filter still applies as a
    # data-quality step), with augmentation using drift vectors derived
    # from ALL sessions now available (richer than the holdout-only ones
    # above, since the newest session is folded in here).
    X_raw_all = sub[w_cols].values.astype(np.float32)
    y_all = sub["category"].values
    src_all = sub["source"].values if "source" in sub.columns else np.full(len(y_all), "original")
    _, keep = preprocess_spectra(X_raw_all, apply_savgol_snv=False)  # outlier filter only
    X_all = recipe["preprocess_fn"](X_raw_all[keep])
    y_all = y_all[keep]
    src_all = src_all[keep]

    shipped_classes = sorted(set(y_all))
    if recipe["augment"]:
        cfg = recipe["augment"]
        X_all, y_all = augment_balanced_drift(X_all, y_all, src_all, cfg["target_n"], cfg["scale_lo"], cfg["scale_hi"], cfg["n_tries_per_sample"])

    n_pca = recipe["n_pca"] or pick_best_n_pca(X_all, y_all, recipe["make_clf"])[2]
    pipeline = make_pipeline(StandardScaler(), PCA(n_components=n_pca, random_state=SEED), recipe["make_clf"]())
    pipeline.fit(X_all, y_all)

    out_dir = f"{OUT_DIR}/{machine}"
    os.makedirs(out_dir, exist_ok=True)
    out_path = f"{out_dir}/model.joblib"
    joblib.dump({
        "pipeline": pipeline,
        "classes": shipped_classes,
        "preprocess": recipe["preprocess"],
        "n_pca": n_pca,
        "cv_accuracy": (acc_mean, acc_std),
    }, out_path)
    print(f"  Wrote {out_path}")


if __name__ == "__main__":
    machines = sys.argv[1:] or ["FLAMENIR", "OCEANFX"]
    for m in machines:
        run(m)
