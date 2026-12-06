import os
import json
import joblib

from model.classification_model import *
from model.guideddcnet_model import GuidedDCNet, GuidedDCNetConfig
from model.smartnir_food_model import SmartNIRWithFood, predict_logit_diff, food_prior_shrinkage
from dataset.preprocessing import savgol_smooth, snv
from scipy.signal import savgol_filter

import numpy as np
from pydantic import BaseModel
from typing import List, Optional
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

class NirsRequest(BaseModel):
    spectrum: List[List[float]]
    machine: Literal['FLAMENIR', 'OCEANFX']

K_FOLDS = 5

# OCEANFX's 2136-point spectra are averaged in groups of 8 for every deep
# model in the pipeline (GuidedDCNet food classification, SMART-NIR Buoc 1/2);
# FLAMENIR's 128 points are used at full resolution. Must match training.
BIN_FACTOR = {"FLAMENIR": 1, "OCEANFX": 8}

# 9 food categories, in the same order used to build the one-hot input at
# training time (list(food_ids) from DATASET_ROOT/food_ids.json, F01..F09) --
# hardcoded here so serving has no dependency on the external dataset folder.
# The API reports the F01..F09 id (never the Vietnamese name) -- see
# FOOD_ID_LEGEND in app.py for the id -> name table shown in Swagger.
FOOD_NAME_TO_INDEX = {
    "Xà Lách": 0,
    "Cải Bẹ Xanh": 1,
    "Cải Thìa": 2,
    "Mồng Tơi": 3,
    "Cà Chua": 4,
    "Cà Rốt": 5,
    "Dưa Leo": 6,
    "Khổ Qua": 7,
    "Đậu Cove": 8,
}
N_FOOD = len(FOOD_NAME_TO_INDEX)
FOOD_IDS = [f"F{i + 1:02d}" for i in range(N_FOOD)]  # index -> "F01".."F09"
FOOD_NAME_TO_ID = {name: FOOD_IDS[idx] for name, idx in FOOD_NAME_TO_INDEX.items()}

# 19 pesticide substances, in the same order as DATASET_ROOT/pesticide_ids.json
# (P01..P19) -- see CLAUDE.md; not alphabetical. The API reports the P01..P19
# id -- see SUBSTANCE_ID_LEGEND in app.py for the id -> chemical-name table
# shown in Swagger.
SUBSTANCES = [
    'Thiamethoxam', 'Permethrin', 'Metalaxyl', 'Azoxystrobin', 'Difenoconazole',
    'Cypermethrin', 'Cyhalothrin', 'Chlorantraniliprol', 'Emamectin benzoate',
    'Chlorothalonil', 'Triadimefon', 'Cyantraniliprole', 'Flutolanil', 'Indoxacarb',
    'Abamectin', 'Propamocarb.HCL', 'Imidaclopird', 'Chlopyrifos Methyl', 'Chlothianidin',
]
SUBSTANCE_NAME_TO_ID = {name: f"P{i + 1:02d}" for i, name in enumerate(SUBSTANCES)}


def _bin_spectra(X: np.ndarray, machine: str) -> np.ndarray:
    factor = BIN_FACTOR[machine]
    if factor <= 1:
        return X
    n_out = (X.shape[1] // factor) // 8 * 8
    return X[:, :n_out * factor].reshape(len(X), n_out, factor).mean(axis=2).astype(np.float32)


def _preprocess(spectra: np.ndarray, machine: str) -> np.ndarray:
    # Same Savitzky-Golay smoothing + SNV scatter correction applied before
    # training normalization stats were computed (dataset/preprocessing.py).
    # The outlier filter in preprocess_spectra() is a dataset-wide statistic
    # (median/MAD across rows) and doesn't apply to a single live request, so
    # only the per-sample steps are replicated here.
    spectra = snv(savgol_smooth(spectra)).astype(np.float32)
    return _bin_spectra(spectra, machine)


def _preprocess_2nd_derivative(spectra: np.ndarray, machine: str) -> np.ndarray:
    # Alternative to _preprocess(): Savitzky-Golay 2nd derivative, no SNV
    # (mirrors dataset/preprocessing.py's preprocess_spectra_2nd_derivative,
    # minus the dataset-wide outlier filter -- see _preprocess()'s comment).
    # Beats SNV+smoothing for a substance-/machine-specific subset of Stage 1
    # gates (STAGE1_PREPROC_SELECTION decides which); not a universal
    # replacement -- see conversation history / stage1_preproc_selection.json.
    spectra = savgol_filter(spectra, window_length=11, polyorder=2, deriv=2, axis=1).astype(np.float32)
    return _bin_spectra(spectra, machine)


def _load_stage1_preproc_selection() -> dict:
    path = "data/substance_regression/stage1_preproc_selection.json"
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


# Per (machine, substance) choice of "snv" (stage1_smartnir_downsampled,
# currently deployed) vs "2nd_derivative" (stage1_smartnir_d2) for Bước 1's
# detection gate. Built from a full 19-substance x 2-machine retrain
# comparison (ROC-AUC + ghost-rate-at-matched-recall, both measured via
# _smartnir_ensemble -- see conversation history): swapping ALL substances to
# 2nd-derivative preprocessing is a net wash (mean delta-AUC ~ -0.007 across
# all 38 pairs, only half improve), so instead each gate independently keeps
# whichever preprocessing scored a clear win (AUC improved by >=0.03 AND
# ghost rate didn't worsen by more than 0.01) when it was retrained under
# both. Missing from the file, or the file missing entirely, defaults to
# "snv" (today's deployed behavior). Not a function of category/food -- same
# choice for every request on a given machine.
STAGE1_PREPROC_SELECTION = _load_stage1_preproc_selection()
STAGE1_PREPROC_TAG = {"snv": "stage1_smartnir_downsampled", "2nd_derivative": "stage1_smartnir_d2"}


def _stage1_preproc_choice(machine: str, substance: str) -> str:
    return STAGE1_PREPROC_SELECTION.get(machine, {}).get(substance, "snv")


def _food_onehot(categories: List[str]) -> np.ndarray:
    F = np.zeros((len(categories), N_FOOD), dtype=np.float32)
    for i, cat in enumerate(categories):
        idx = FOOD_NAME_TO_INDEX.get(cat)
        if idx is not None:
            F[i, idx] = 1.0
    return F


def infer_category_classification(spectra: np.ndarray, machine: str):
    """GuidedDCNet, 5-fold ensemble by majority vote
    (checkpoint/category_classification_6way_guideddcnet). 6-way, not the
    original 9: the 4 spectrally-similar leafy greens (Xà Lách/Cải Bẹ
    Xanh/Cải Thìa/Mồng Tơi) are merged into one LEAFY_MERGED_LABEL class
    here -- see _resolve_leafy_subtype() for how analyze_spectrum() turns
    that back into a specific one of the 4."""
    task = "category_classification_6way_guideddcnet"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    stats_path = f"data/{task}/{machine}/fold_1/stats.npz"
    if not os.path.exists(stats_path):
        raise FileNotFoundError(f"Stats file not found for {machine} fold 1")
    signal_len = np.load(stats_path)['mean'].shape[1]

    spectra = _preprocess(spectra, machine)
    if spectra.shape[1] != signal_len:
        raise ValueError(f"Input spectrum length {spectra.shape[1]} does not match expected {signal_len}")
    spectra_tensor = torch.from_numpy(spectra).float().to(device)

    all_labels = []
    for fold in range(1, K_FOLDS + 1):
        save_fold_dir = f"data/{task}/{machine}/fold_{fold}"
        stats = np.load(f"{save_fold_dir}/stats.npz")
        mean_t = torch.from_numpy(stats['mean']).float().to(device)
        std_t = torch.from_numpy(stats['std']).float().to(device)
        label_encoder = joblib.load(f"{save_fold_dir}/label_encoder.pkl")

        cfg = GuidedDCNetConfig(num_classes=len(label_encoder.classes_))
        model = GuidedDCNet(cfg).to(device)
        model_path = f"checkpoint/{task}/{machine}/checkpoint_fold{fold}.pth"
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found for {machine} fold {fold}")
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()

        norm_x = (spectra_tensor - mean_t) / std_t
        with torch.no_grad():
            y0_hat = model.reverse_sample(norm_x)
            preds = torch.argmax(y0_hat, dim=1).cpu().numpy()
        all_labels.append(label_encoder.inverse_transform(preds))

    all_labels = np.array(all_labels)  # (k_folds, batch_size)
    voted_preds = []
    confidences = []
    for i in range(spectra.shape[0]):
        label, votes = Counter(all_labels[:, i]).most_common(1)[0]
        voted_preds.append(label)
        confidences.append(votes / K_FOLDS)  # fraction of the 5 folds agreeing
    return voted_preds, confidences


def _smartnir_ensemble(spectra: np.ndarray, Ft: "torch.Tensor", data_dir: str, ckpt_dir: str,
                        substance: str, device, food_idx: Optional[np.ndarray] = None):
    """Averages calibrated (optionally food-prior-shrunk, for Buoc 2)
    probabilities and decision thresholds over the 5 fold models -- same
    ensembling as evaluate_holdout_stage1.py (validated against K-Fold
    cross-validation numbers on a held-out sample test). Returns
    (avg_prob, avg_threshold), or (None, None) if no fold's artefacts exist.
    """
    probs, thrs = [], []
    idx = torch.arange(len(spectra), device=device)
    for fold in range(1, K_FOLDS + 1):
        norm_path = f"{data_dir}/fold_{fold}_norm.npz"
        model_path = f"{ckpt_dir}/{substance}_fold_{fold}.pth"
        calib_path = f"{data_dir}/{substance}_fold_{fold}_calibrator.pkl"
        thr_path = f"{data_dir}/{substance}_fold_{fold}_threshold.json"
        prior_path = f"{data_dir}/{substance}_fold_{fold}_food_prior.json"
        needed = (norm_path, model_path, calib_path, thr_path) + ((prior_path,) if food_idx is not None else ())
        if not all(os.path.exists(p) for p in needed):
            continue

        nz = np.load(norm_path)
        Xn = torch.tensor((spectra - nz["mean"]) / nz["std"], dtype=torch.float32, device=device)
        model = SmartNIRWithFood(Xn.shape[1], Ft.shape[1]).to(device)
        model.load_state_dict(torch.load(model_path, map_location=device))
        score = predict_logit_diff(model, Xn, Ft, idx, 256)

        calib = joblib.load(calib_path)
        p = calib.predict_proba(score.reshape(-1, 1))[:, 1]
        if food_idx is not None:
            prior_by_food = np.array(json.load(open(prior_path))["prior_by_food"])
            p = food_prior_shrinkage(p, food_idx, prior_by_food)

        probs.append(p)
        thrs.append(json.load(open(thr_path))["threshold"])

    if not probs:
        return None, None
    return np.mean(probs, axis=0), float(np.mean(thrs))


def _threshold_confidence(prob: np.ndarray, thr: float, temperature: float = 1.0) -> np.ndarray:
    """Recenters a calibrated probability around its own decision threshold
    via a logit shift, so the score is exactly 0.5 right at the threshold
    and saturates towards 0/1 as the probability moves away from it in
    either direction. Unlike the raw probability, this doesn't look
    misleadingly low for a positive call when the threshold itself is low
    (Bước 1/2 thresholds are deliberately tuned for Recall>=0.9, so e.g.
    prob=0.16 against a threshold of 0.05 is actually a confident positive,
    not a weak one).
    """
    eps = 1e-6
    p = np.clip(prob, eps, 1 - eps)
    t = np.clip(thr, eps, 1 - eps)
    logit_p = np.log(p / (1 - p))
    logit_t = np.log(t / (1 - t))
    z = (logit_p - logit_t) / temperature
    return 1.0 / (1.0 + np.exp(-z))


def infer_substances_detection(spectra: np.ndarray, machine: str, categories: List[str]):
    """Buoc 1 -- presence/absence, SMART-NIR + food one-hot, group-safe
    retrain + balanced-tradeoff threshold (target_recall=0.45 FLAMENIR /
    0.46 OCEANFX -- the per-machine recall floor whose false-alarm rate and
    miss rate on the external test-data land closest to each other; a
    Recall>=0.99 floor minimizes miss rate but drives false-alarm to ~100%
    due to compounding across 19 independent per-substance gates, see
    conversation history), 5-fold ensemble.

    Each substance's gate independently runs on whichever preprocessing
    (SNV+smoothing vs 2nd derivative) STAGE1_PREPROC_SELECTION says won for
    that (machine, substance) pair, loading that preprocessing's own
    checkpoint tag (stage1_smartnir_downsampled vs stage1_smartnir_d2) --
    see _stage1_preproc_choice()."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spectra_by_preproc = {
        "snv": _preprocess(spectra, machine),
        "2nd_derivative": _preprocess_2nd_derivative(spectra, machine),
    }
    Ft = torch.tensor(_food_onehot(categories), device=device)

    results = [[] for _ in range(len(spectra))]
    confidences = [{} for _ in range(len(spectra))]
    for substance in SUBSTANCES:
        preproc = _stage1_preproc_choice(machine, substance)
        tag = STAGE1_PREPROC_TAG[preproc]
        data_dir = f"data/substance_regression/{tag}/{machine}/{substance}"
        ckpt_dir = f"checkpoint/substance_regression/{tag}/{machine}/{substance}"
        avg_prob, avg_thr = _smartnir_ensemble(spectra_by_preproc[preproc], Ft, data_dir, ckpt_dir, substance, device)
        if avg_prob is None:
            continue
        conf = _threshold_confidence(avg_prob, avg_thr)
        for i, detected in enumerate(avg_prob > avg_thr):
            if detected:
                results[i].append(substance)
                confidences[i][substance] = float(conf[i])
    return results, confidences


def infer_substances_severity(spectra: np.ndarray, machine: str, categories: List[str],
                               detected_list: List[List[str]]):
    """Buoc 2 -- An toan / Vuot nguong, SMART-NIR + food one-hot + per-food
    prior shrinkage, group-safe retrain + balanced-tradeoff threshold (see
    infer_substances_detection's docstring for why this isn't Recall>=0.99)
    (checkpoint/substance_severity_smartnir/stage2_smartnir_downsampled),
    5-fold ensemble."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spectra = _preprocess(spectra, machine)
    Ft = torch.tensor(_food_onehot(categories), device=device)
    food_idx = np.array([FOOD_NAME_TO_INDEX.get(c, 0) for c in categories])

    results = [{s: None for s in detected} for detected in detected_list]
    confidences = [{} for _ in detected_list]
    substances_needed = sorted({s for detected in detected_list for s in detected})
    for substance in substances_needed:
        data_dir = f"data/substance_severity_smartnir/stage2_smartnir_downsampled/{machine}/{substance}"
        ckpt_dir = f"checkpoint/substance_severity_smartnir/stage2_smartnir_downsampled/{machine}/{substance}"
        avg_prob, avg_thr = _smartnir_ensemble(spectra, Ft, data_dir, ckpt_dir, substance, device, food_idx=food_idx)
        if avg_prob is None:
            continue
        verdict = np.where(avg_prob > avg_thr, "Vượt ngưỡng", "An toàn")
        conf = _threshold_confidence(avg_prob, avg_thr)
        for i, detected in enumerate(detected_list):
            if substance in detected:
                results[i][substance] = verdict[i]
                confidences[i][substance] = float(conf[i])
    return results, confidences


def _coded(code: str, conf: float) -> dict:
    # float(): _resolve_leafy_subtype's predict_proba().max() confidences
    # are numpy.float64, which json/JSONResponse can't serialize directly.
    return {"code": code, "conf-score": round(float(conf), 4)}


# Xà Lách / Cải Bẹ Xanh / Cải Thìa / Mồng Tơi are near-spectrally-identical
# leafy greens, too similar for the main 9-class classifier to tell apart
# reliably (see analyze_leafy_positions.py) -- the production classifier
# (build_6class_labels.py / food_classification_6class.py) merges them
# into one LEAFY_MERGED_LABEL class instead of guessing among the 4.
# _resolve_leafy_subtype() then runs a separate PCA+LDA model
# (train_leafy_pca_lda.py, checkpoint/leafy_pca_lda/{machine}/model.joblib)
# trained specifically on these 4 categories (data-new, scanned at the "Lá
# 2" / inner-leaf-face position -- ~97% CV accuracy on OCEANFX, ~85% on
# FLAMENIR) to get the real category. This REQUIRES leafy-green samples to
# be scanned at that position in production; a different position was not
# validated and may be far less accurate (see analyze_leafy_positions.py's
# La1/Cuong numbers).
#
# Real-world testing also found Đậu Cove (cowpea) samples coming back as
# LEAFY_MERGED_LABEL on FLAMENIR -- confirmed structurally, not a fluke:
# Rau Lá/Đậu Cove's derivative-feature centroid distance is the smallest of
# any pair among the 6 production categories, smaller than either class's
# own within-class spread. _resolve_daucove_confirm() (train_leafy_daucove_
# binary.py, checkpoint/leafy_daucove_binary/{machine}/model.joblib) runs
# BEFORE _resolve_leafy_subtype() to catch this: PCA+RandomForest on
# FLAMENIR reaches ~77% balanced accuracy on this pair (a flat PCA+LDA, same
# approach as the 4-way model, only reaches ~56% -- not useful), PCA+LDA on
# OCEANFX already reaches ~90%. No special scan position needed for this
# one -- confirmed Đậu Cove's own spectrum doesn't depend on leaf-face
# position the way the 4 leafy greens' does -- trained directly on the same
# ALL_downsampled3_6class.csv the 6-class model itself uses.
LEAFY_MERGED_LABEL = "Rau Lá"
DAU_COVE_LABEL = "Đậu Cove"
_LEAFY_PCA_LDA_CACHE = {}
_DAUCOVE_BINARY_CACHE = {}


def _load_leafy_pca_lda(machine: str):
    if machine not in _LEAFY_PCA_LDA_CACHE:
        path = f"checkpoint/leafy_pca_lda/{machine}/model.joblib"
        if not os.path.exists(path):
            raise FileNotFoundError(f"Leafy PCA+LDA model not found for {machine}: {path}")
        _LEAFY_PCA_LDA_CACHE[machine] = joblib.load(path)
    return _LEAFY_PCA_LDA_CACHE[machine]


def _load_daucove_binary(machine: str):
    if machine not in _DAUCOVE_BINARY_CACHE:
        path = f"checkpoint/leafy_daucove_binary/{machine}/model.joblib"
        if not os.path.exists(path):
            raise FileNotFoundError(f"Rau La / Dau Cove binary model not found for {machine}: {path}")
        _DAUCOVE_BINARY_CACHE[machine] = joblib.load(path)
    return _DAUCOVE_BINARY_CACHE[machine]


def _resolve_daucove_confirm(spectra: np.ndarray, machine: str):
    """Confirms whether a sample the 6-class model called LEAFY_MERGED_LABEL
    is really one of the 4 leafy greens or actually Dau Cove -- real-world
    testing found the 6-class GuidedDCNet confusing the two on FLAMENIR
    (train_leafy_daucove_binary.py: their derivative-feature centroid
    distance is the smallest of any pair among the 6 production categories,
    smaller than either class's own within-class spread). Must run BEFORE
    _resolve_leafy_subtype(), which only knows how to resolve among the 4
    real leafy categories and would silently mis-resolve a true Dau Cove
    sample to one of them.

    `spectra` must be the ORIGINAL, unbinned request spectra -- same
    requirement as _resolve_leafy_subtype(), this model was trained on
    full-resolution data/{machine}/ALL_downsampled3_6class.csv, not
    GuidedDCNet's BIN=8-reduced OCEANFX input."""
    bundle = _load_daucove_binary(machine)
    X = snv(savgol_smooth(spectra)).astype(np.float32)
    preds = bundle["pipeline"].predict(X)
    confs = bundle["pipeline"].predict_proba(X).max(axis=1)
    return list(preds), list(confs)


def _resolve_leafy_subtype(spectra: np.ndarray, machine: str):
    """Resolves which of the 4 leafy-green categories each row of `spectra`
    actually is, via the trained model (PCA+LDA for OCEANFX; PCA+RandomForest
    on SNV+1st-derivative features for FLAMENIR -- see train_leafy_pca_lda.py
    for why they differ). `spectra` must be the ORIGINAL, unbinned request
    spectra (full wavelength resolution -- these models were trained on
    data-new's full-resolution spectra, not GuidedDCNet's BIN=8-reduced
    OCEANFX input)."""
    bundle = _load_leafy_pca_lda(machine)
    if bundle.get("preprocess", "plain") == "derivative":
        from scipy.signal import savgol_filter
        X = savgol_filter(snv(spectra), window_length=11, polyorder=2, deriv=1, axis=1).astype(np.float32)
    else:
        X = snv(savgol_smooth(spectra)).astype(np.float32)
    preds = bundle["pipeline"].predict(X)
    confs = bundle["pipeline"].predict_proba(X).max(axis=1)
    return list(preds), list(confs)


def analyze_spectrum(spectra: np.ndarray, machine: str):
    """Full pipeline for one request: vegetable category (GuidedDCNet) ->
    detected pesticides (SMART-NIR Bước 1) -> safety verdict per detected
    substance (SMART-NIR Bước 2). Overall `safe` is True only if every
    detected substance is "An toàn"; `substances_over_threshold` is always
    derived from that same per-substance verdict, so it can never name a
    substance outside `substances_detected`.

    Every classification result is a `{"code": ..., "conf-score": ...}`
    object: `category` reports F01..F09 (FOOD_NAME_TO_ID) -- for the 5
    non-leafy categories, confidence is the fraction of the 5 GuidedDCNet
    folds that agreed on the 6-way prediction; for a sample resolved
    through the leafy PCA+LDA model (see _resolve_leafy_subtype()),
    confidence is that model's own predict_proba instead, since it's the
    model that actually decided which of the 4 it is. Substances in
    `substances_detected`/`substances_over_threshold` report P01..P19
    (SUBSTANCE_NAME_TO_ID); confidence there is `_threshold_confidence`'s
    logit-shifted score (0.5 at that substance's own decision threshold,
    saturating towards 1 the further past it), not the raw calibrated
    probability -- Bước 1/2 thresholds are deliberately low (Recall>=0.9),
    so the raw probability alone can look unconvincingly low for a clear-cut
    positive call. See FOOD_ID_LEGEND / SUBSTANCE_ID_LEGEND in app.py for
    the id -> name table shown in Swagger. `safe` stays a plain boolean:
    it's an aggregate over all detected substances, not itself a single
    model prediction.
    """
    categories, cat_conf = infer_category_classification(spectra, machine)

    # Resolve the merged leafy-green class into a specific one of the 4
    # BEFORE Bước 1/2, since they need a real food category (one-hot over
    # the original 9, via FOOD_NAME_TO_INDEX) -- LEAFY_MERGED_LABEL isn't
    # one of those 9 and would silently get an all-zero one-hot otherwise.
    leafy_idx = [i for i, c in enumerate(categories) if c == LEAFY_MERGED_LABEL]
    if leafy_idx:
        # Confirm Rau Lá vs Đậu Cove first (see _resolve_daucove_confirm) --
        # only the ones confirmed as real leafy greens go on to the 4-way
        # resolver; a confirmed Đậu Cove is used directly.
        confirm_cats, confirm_confs = _resolve_daucove_confirm(spectra[leafy_idx], machine)
        still_leafy = [i for i, c in zip(leafy_idx, confirm_cats) if c != DAU_COVE_LABEL]
        for i, c, conf in zip(leafy_idx, confirm_cats, confirm_confs):
            if c == DAU_COVE_LABEL:
                categories[i] = c
                cat_conf[i] = conf
        if still_leafy:
            leafy_subtypes, leafy_confs = _resolve_leafy_subtype(spectra[still_leafy], machine)
            for j, i in enumerate(still_leafy):
                categories[i] = leafy_subtypes[j]
                cat_conf[i] = leafy_confs[j]

    detected_list, detect_conf = infer_substances_detection(spectra, machine, categories)
    severity_list, severity_conf = infer_substances_severity(spectra, machine, categories, detected_list)

    results = []
    for i, (category, detected, severity) in enumerate(zip(categories, detected_list, severity_list)):
        over_threshold = [s for s, verdict in severity.items() if verdict == "Vượt ngưỡng"]
        results.append({
            "category": _coded(FOOD_NAME_TO_ID[category], cat_conf[i]),
            "substances_detected": [_coded(SUBSTANCE_NAME_TO_ID[s], detect_conf[i][s]) for s in detected],
            "safe": len(over_threshold) == 0,
            "substances_over_threshold": [_coded(SUBSTANCE_NAME_TO_ID[s], severity_conf[i][s]) for s in over_threshold],
        })
    return results
