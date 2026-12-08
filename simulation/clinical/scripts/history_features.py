#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
COEF_SIM_PATH = ROOT / "scripts" / "coefficient_model.py"
SPEC = importlib.util.spec_from_file_location("coefsim", COEF_SIM_PATH)
coefsim = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(coefsim)


BIOMARKERS = coefsim.BIOMARKERS
METHOD_LABELS = {
    "full_data": "Full data",
    "tap_brits_outcome_history": "TAP-BRITS outcome + history",
    "tap_saits_outcome_history": "TAP-SAITS outcome + history",
    "cf_tap_brits_outcome_history": "Cross-fit TAP-BRITS",
    "cf_tap_saits_outcome_history": "Cross-fit TAP-SAITS",
    "gm_brits_stochastic_mi": "GM-BRITS stochastic MI",
    "gm_saits_stochastic_mi": "GM-SAITS stochastic MI",
    "stacked_deep_mice": "Stacked deep + MICE",
    "stacked_brits_saits": "Stacked BRITS + SAITS",
    "brits_outcome_history": "BRITS outcome + history",
    "saits_outcome_history": "SAITS-style outcome + history",
    "brits_outcome": "BRITS outcome",
    "brits_history_impute_only": "BRITS history only",
    "saits_impute_only": "SAITS-style impute only",
    "brits_impute_only": "BRITS impute only",
    "mice": "MICE",
    "missforest": "Missforest",
    "mean_impute": "Mean imputation",
    "complete_case": "Complete case",
}
METHOD_ORDER = tuple(METHOD_LABELS)
NORMAL_CRITICAL_VALUE = coefsim.NORMAL_CRITICAL_VALUE
BRITS_RESIDUAL_SCALE = coefsim.BRITS_RESIDUAL_SCALE
MICE_RESIDUAL_SCALE = coefsim.MICE_RESIDUAL_SCALE
MISSFOREST_RESIDUAL_SCALE = coefsim.MISSFOREST_RESIDUAL_SCALE


def _cell_frame(trajectory: np.ndarray) -> pd.DataFrame:
    data = {}
    for local_j, j in enumerate(range(3, 6), start=4):
        for k, name in enumerate(BIOMARKERS):
            data[f"{name}_v{local_j}"] = trajectory[:, j, k]
    return pd.DataFrame(data)


def _frame_to_late_trajectory(
    frame: pd.DataFrame, base_trajectory: np.ndarray
) -> np.ndarray:
    out = base_trajectory.copy()
    for local_j, j in enumerate(range(3, 6), start=4):
        for k, name in enumerate(BIOMARKERS):
            out[:, j, k] = frame[f"{name}_v{local_j}"].to_numpy(dtype=float)
    return out
