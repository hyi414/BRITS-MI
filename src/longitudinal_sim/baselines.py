"""Training-set mean imputation for the clinical and image study."""

import numpy as np

from .data import LongitudinalData


def mean_impute(data: LongitudinalData, train_idx: np.ndarray) -> np.ndarray:
    out = data.y_obs.copy()
    for k in range(data.y_obs.shape[-1]):
        vals = data.y_obs[train_idx, :, k][data.mask[train_idx, :, k] == 1]
        mean_value = float(vals.mean()) if vals.size else 0.0
        out[:, :, k] = np.where(data.mask[:, :, k] == 1, data.y_obs[:, :, k], mean_value)
    return out
