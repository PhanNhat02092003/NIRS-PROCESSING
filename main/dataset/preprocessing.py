import numpy as np
from scipy.signal import savgol_filter


def _auto_gap_threshold(row_max_z: np.ndarray, min_gap_ratio: float = 10.0,
                         max_outlier_frac: float = 0.05) -> float:
    """Find the largest multiplicative jump in the sorted per-row robust
    z-scores, restricted to its upper tail. A real sensor glitch sits many
    orders of magnitude above the bulk of natural spectral variation, so it
    shows up as one huge jump; ordinary variation only changes gradually.
    Returns inf (keep everything) if no jump of at least `min_gap_ratio` is
    found, so datasets with no real glitches are left untouched.
    """
    n = len(row_max_z)
    s = np.sort(row_max_z)
    tail_start = max(1, int(n * (1 - max_outlier_frac)))
    best_ratio, best_i = 1.0, None
    for i in range(tail_start, n):
        if s[i - 1] <= 0:
            continue
        ratio = s[i] / s[i - 1]
        if ratio > best_ratio:
            best_ratio, best_i = ratio, i
    if best_i is not None and best_ratio >= min_gap_ratio:
        return float(np.sqrt(s[best_i - 1] * s[best_i]))  # midpoint of the gap, log-scale
    return np.inf


def remove_spectral_outliers(X: np.ndarray) -> np.ndarray:
    """Boolean mask (True = keep) flagging spectra whose wavelength-wise
    robust z-score (median/MAD, not mean/std, so a glitch can't inflate its
    own detection threshold) sits in the isolated tail found by
    `_auto_gap_threshold`. Catches sensor-glitch rows (e.g. a single
    wavelength reading many orders of magnitude off) without a hardcoded
    cutoff that would need re-tuning per dataset.
    """
    med = np.median(X, axis=0, keepdims=True)
    mad = np.median(np.abs(X - med), axis=0, keepdims=True) + 1e-8
    robust_z = np.abs(X - med) / (1.4826 * mad)
    row_max_z = robust_z.max(axis=1)
    threshold = _auto_gap_threshold(row_max_z)
    return row_max_z <= threshold


def savgol_smooth(X: np.ndarray, window_length: int = 11, polyorder: int = 2) -> np.ndarray:
    """Savitzky-Golay smoothing along the wavelength axis, per spectrum."""
    return savgol_filter(X, window_length=window_length, polyorder=polyorder, axis=1)


def snv(X: np.ndarray) -> np.ndarray:
    """Standard Normal Variate: per-spectrum scatter correction."""
    mean = X.mean(axis=1, keepdims=True)
    std = X.std(axis=1, keepdims=True) + 1e-8
    return (X - mean) / std


def preprocess_spectra_derivative(X: np.ndarray, window_length: int = 11, polyorder: int = 2):
    """Outlier filter -> SNV -> Savitzky-Golay 1st derivative.

    Used for the leafy-green sub-classifier in food_classification_hierarchical.py:
    the 4 leafy categories (Xa Lach/Cai Be Xanh/Cai Thia/Mong Toi) have
    heavily overlapping pigment absorption bands on plain SNV absorbance,
    where only the overall curve *level* is normalized. The first derivative
    instead emphasizes the local *shape* (slope) of the curve, which is
    where the chemometrics literature says this kind of same-family
    confusion is actually resolvable; SNV first still removes the
    multiplicative scatter effect that would otherwise dominate the
    derivative too.
    """
    keep_mask = remove_spectral_outliers(X)
    X = X[keep_mask]
    X = snv(X)
    X = savgol_filter(X, window_length=window_length, polyorder=polyorder, deriv=1, axis=1)
    return X.astype(np.float32), keep_mask


def preprocess_spectra(X: np.ndarray, apply_savgol_snv: bool = True):
    """Full per-sample pipeline: outlier filter -> SG smoothing -> SNV.
    Returns (X_processed, keep_mask) where keep_mask marks which input rows
    survived (caller must apply it to any parallel arrays, e.g. targets).

    apply_savgol_snv=False skips the SG smoothing + SNV steps, keeping only
    the outlier filter (a data-quality safety net, not a chemometric
    preprocessing choice). Some architectures -- e.g. XSpecMamba, whose NIR
    Gradient Enhancement module explicitly learns a differentiable
    replacement for SG/scatter-correction end-to-end -- are designed and
    reported on in their reference paper *without* this external
    preprocessing; feeding them pre-smoothed/pre-corrected spectra both
    duplicates and potentially fights that module's own job.
    """
    keep_mask = remove_spectral_outliers(X)
    X = X[keep_mask]
    if apply_savgol_snv:
        X = savgol_smooth(X)
        X = snv(X)
    return X.astype(np.float32), keep_mask


def preprocess_spectra_2nd_derivative(X: np.ndarray, window_length: int = 11, polyorder: int = 2):
    """Outlier filter -> Savitzky-Golay 2nd derivative (no SNV).

    Found (validate_substance_signatures.py / ad-hoc LR cross-validation,
    see conversation history) to beat plain SNV+savgol_smooth's
    presence/absence separability for every Stage-1 substance tested on
    FLAMENIR, not just the Flutolanil/Chlopyrifos Methyl "ghost" cases that
    prompted the comparison -- SNV's scatter correction evidently also
    washes out some of the subtle local peak-shape signal that these trace
    residues leave, which the 2nd derivative's baseline removal preserves
    instead. Unlike preprocess_spectra_derivative's 1st derivative (used
    for the leafy-green sub-classifier), SNV is intentionally skipped here:
    applying SNV before taking the 2nd derivative was tested and performed
    worse in the same comparison.
    """
    keep_mask = remove_spectral_outliers(X)
    X = X[keep_mask]
    X = savgol_filter(X, window_length=window_length, polyorder=polyorder, deriv=2, axis=1)
    return X.astype(np.float32), keep_mask
