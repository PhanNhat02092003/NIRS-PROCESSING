import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from dataset.preprocessing import preprocess_spectra


class MaskedJointRegressionNIRSDataset(Dataset):
    """Like JointRegressionNIRSDataset (joint_regression_dataset.py), but a
    row only needs AT LEAST ONE target present (!= -1), not every target --
    JointRegressionNIRSDataset's "valid for every target" rule assumes
    targets that are co-measured on (almost) every row (e.g. Grainit's
    Moisture+Protein, Rapeseed's N/C content); DanangLeafy6's 6 pesticide
    substances are each present in only a minority of samples and are
    essentially never all simultaneously present (0/8000 rows have all 6;
    at most 4 ever co-occur, in 25 rows) -- requiring all 6 would leave 0
    training rows. Missing targets become NaN (not -1) so the training loop
    can mask them out of the loss/metrics per-row-per-target, the same
    missing-value convention additional/LensNIR/dataset_benchmark.py uses.
    """

    def __init__(self, data_filepath: str, target_columns: list[str], apply_savgol_snv: bool = True,
                 group_col: str = None):
        super().__init__()
        df = pd.read_csv(data_filepath)

        for c in target_columns:
            if c not in df.columns:
                raise ValueError(f"Target column '{c}' not found in the dataset.")

        valid = np.any([df[c].values != -1 for c in target_columns], axis=0)
        if valid.sum() == 0:
            raise ValueError("No rows valid for any target column.")
        df = df[valid].reset_index(drop=True)

        self.target_columns = target_columns
        X_raw = df[[wl for wl in df.columns if "w_" in wl]].values.astype(np.float32)
        y_raw = df[target_columns].values.astype(np.float32)
        y_raw[y_raw == -1] = np.nan
        group_raw = df[group_col].values.ravel() if group_col and group_col in df.columns else None

        X_raw, keep_mask = preprocess_spectra(X_raw, apply_savgol_snv=apply_savgol_snv)
        n_dropped = (~keep_mask).sum()
        if n_dropped:
            print(f"[MaskedJointRegressionNIRSDataset] dropped {n_dropped} outlier spectra out of {len(keep_mask)}")
        self.X_raw = X_raw
        self.y_raw = y_raw[keep_mask]  # (N, K), NaN = missing for that target
        self.group_raw = group_raw[keep_mask] if group_raw is not None else None

        self.mean_X = None
        self.std_X = None
        self.mean_y = None  # (1, K)
        self.std_y = None
        self.X = None
        self.y = None

    def fit_normalization(self, train_indices, save_dir=None, apply_zscore_X: bool = True):
        X_train = self.X_raw[train_indices]
        if apply_zscore_X:
            self.mean_X = X_train.mean(axis=0, keepdims=True)
            self.std_X = X_train.std(axis=0, keepdims=True) + 1e-8
            self.X = (self.X_raw - self.mean_X) / self.std_X
        else:
            self.mean_X = np.zeros((1, self.X_raw.shape[1]), dtype=np.float32)
            self.std_X = np.ones((1, self.X_raw.shape[1]), dtype=np.float32)
            self.X = self.X_raw

        y_log = np.log1p(self.y_raw)  # (N, K); NaN stays NaN
        y_train_log = y_log[train_indices]
        self.mean_y = np.nanmean(y_train_log, axis=0, keepdims=True)
        self.std_y = np.nanstd(y_train_log, axis=0, keepdims=True) + 1e-8
        self.y = (y_log - self.mean_y) / self.std_y  # NaN stays NaN

        if save_dir:
            import os
            os.makedirs(save_dir, exist_ok=True)
            np.savez(os.path.join(save_dir, "stats.npz"),
                     mean_X=self.mean_X, std_X=self.std_X, mean_y=self.mean_y, std_y=self.std_y)

    def inverse_transform_y(self, y_normalized):
        return np.expm1(y_normalized * self.std_y + self.mean_y)

    def __len__(self):
        if self.y is None:
            raise ValueError("Dataset not fitted yet. Call fit_normalization first.")
        return len(self.y)

    def __getitem__(self, idx):
        if self.X is None or self.y is None:
            raise ValueError("Dataset not fitted yet. Call fit_normalization first.")
        spectrum = torch.tensor(self.X[idx], dtype=torch.float32)
        # NaN (missing) targets become 0 with mask=0, so no loss/grad flows
        # through them; mask=1 elsewhere. Caller must use `mask` when
        # computing the loss, not just `target`.
        target = self.y[idx].copy()
        mask = (~np.isnan(target)).astype(np.float32)
        target = np.nan_to_num(target, nan=0.0)
        return spectrum, torch.tensor(target, dtype=torch.float32), torch.tensor(mask, dtype=torch.float32)
