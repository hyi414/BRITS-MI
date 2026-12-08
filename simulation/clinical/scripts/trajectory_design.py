#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm


ROOT = Path(__file__).resolve().parents[1]
HIST_PATH = ROOT / "scripts" / "history_features.py"
SPEC = importlib.util.spec_from_file_location("hist_sim", HIST_PATH)
hist_sim = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(hist_sim)
coefsim = hist_sim.coefsim

BIOMARKERS = ("ast", "alt", "platelet")
METHOD_ORDER = hist_sim.METHOD_ORDER
METHOD_LABELS = hist_sim.METHOD_LABELS
NORMAL_CRITICAL_VALUE = coefsim.NORMAL_CRITICAL_VALUE

TRUE_BETA = {
    "late_ast": 0.32,
    "late_alt": 0.24,
    "late_platelet": -0.34,
    "slope_ast": 0.34,
    "slope_alt": 0.22,
    "slope_platelet": -0.28,
    "diabetes": 0.22,
    "htn": 0.16,
    "male": 0.04,
    "late_ast_x_diabetes": 0.24,
    "slope_ast_x_diabetes": 0.20,
    "slope_platelet_x_htn": -0.18,
    "htn_x_male": -0.08,
}

COEFFICIENT_LABELS = {
    "late_ast": "Late AST exposure",
    "late_alt": "Late ALT exposure",
    "late_platelet": "Late platelet exposure",
    "slope_ast": "AST terminal slope",
    "slope_alt": "ALT terminal slope",
    "slope_platelet": "Platelet terminal slope",
    "diabetes": "Diabetes",
    "htn": "Hypertension",
    "male": "Male sex",
    "late_ast_x_diabetes": "Late AST x diabetes",
    "slope_ast_x_diabetes": "AST slope x diabetes",
    "slope_platelet_x_htn": "Platelet slope x hypertension",
    "htn_x_male": "Hypertension x male sex",
}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _simulate_irregular_trajectory(
    rng: np.random.Generator,
    diabetes: np.ndarray,
    htn: np.ndarray,
    male: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    n = len(diabetes)
    time = np.array([0.00, 0.12, 0.29, 0.51, 0.76, 1.00])
    severity = rng.normal(size=n) + 0.36 * diabetes + 0.22 * htn - 0.08 * male
    chronic_slope = rng.normal(scale=0.32, size=n) + 0.22 * diabetes + 0.15 * htn
    late_activity = rng.normal(size=n) + 0.18 * diabetes + 0.12 * htn
    late_acceleration = (
        rng.normal(size=n) + 0.70 * late_activity + 0.22 * diabetes + 0.18 * htn
    )
    pulse_center = rng.uniform(0.58, 0.88, size=n)
    pulse_width = rng.uniform(0.08, 0.15, size=n)

    t = time[None, :]
    pulse = np.exp(-0.5 * ((t - pulse_center[:, None]) / pulse_width[:, None]) ** 2)
    bend = np.maximum(t - 0.45, 0.0) ** 1.35
    ast = (
        0.16 * severity[:, None]
        + 0.42 * chronic_slope[:, None] * t
        + 0.96 * late_acceleration[:, None] * bend
        + 0.42 * late_activity[:, None] * pulse
        + 0.12 * diabetes[:, None]
        + rng.normal(scale=0.40, size=(n, len(time)))
    )
    alt = (
        0.12 * severity[:, None]
        + 0.34 * chronic_slope[:, None] * t
        + 0.78 * late_acceleration[:, None] * bend
        + 0.34 * late_activity[:, None] * pulse
        + 0.18 * diabetes[:, None]
        + rng.normal(scale=0.44, size=(n, len(time)))
    )
    platelet = (
        -0.14 * severity[:, None]
        - 0.38 * chronic_slope[:, None] * t
        - 0.88 * late_acceleration[:, None] * bend
        - 0.38 * late_activity[:, None] * pulse
        - 0.12 * htn[:, None]
        + rng.normal(scale=0.40, size=(n, len(time)))
    )
    trajectory = np.stack([ast, alt, platelet], axis=2)
    return (
        trajectory,
        time,
        {
            "severity": severity,
            "late_activity": late_activity,
            "late_acceleration": late_acceleration,
            "pulse_center": pulse_center,
        },
    )


def _trajectory_features(trajectory: np.ndarray, time: np.ndarray) -> pd.DataFrame:
    late = trajectory[:, -3:, :]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        late_mean = np.nanmean(late, axis=1)
    dt = max(float(time[-1] - time[-3]), 1e-6)
    slope = (trajectory[:, -1, :] - trajectory[:, -3, :]) / dt
    return pd.DataFrame(
        {
            "late_ast": late_mean[:, 0],
            "late_alt": late_mean[:, 1],
            "late_platelet": late_mean[:, 2],
            "slope_ast": slope[:, 0],
            "slope_alt": slope[:, 1],
            "slope_platelet": slope[:, 2],
        }
    )


def _design(
    features: pd.DataFrame, diabetes: np.ndarray, htn: np.ndarray, male: np.ndarray
) -> pd.DataFrame:
    out = features.copy()
    out["diabetes"] = diabetes
    out["htn"] = htn
    out["male"] = male
    out["late_ast_x_diabetes"] = out["late_ast"].to_numpy() * diabetes
    out["slope_ast_x_diabetes"] = out["slope_ast"].to_numpy() * diabetes
    out["slope_platelet_x_htn"] = out["slope_platelet"].to_numpy() * htn
    out["htn_x_male"] = htn * male
    return out[list(TRUE_BETA)]


def _pool_logit_fits(
    feature_draws: list[pd.DataFrame],
    outcome: np.ndarray,
    diabetes: np.ndarray,
    htn: np.ndarray,
    male: np.ndarray,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series, pd.DataFrame, int, int] | None:
    params: list[pd.Series] = []
    variances: list[pd.Series] = []
    n_used: list[int] = []
    for features in feature_draws:
        keep = features.notna().all(axis=1).to_numpy()
        if keep.sum() < 25:
            continue
        x = _design(
            features.loc[keep].reset_index(drop=True),
            diabetes[keep],
            htn[keep],
            male[keep],
        )
        try:
            fit = sm.GLM(
                outcome[keep],
                sm.add_constant(x, has_constant="add"),
                family=sm.families.Binomial(),
            ).fit(maxiter=100, disp=False)
        except Exception:
            continue
        params.append(fit.params.drop("const"))
        variances.append(fit.bse.drop("const") ** 2)
        n_used.append(int(keep.sum()))
    if not params:
        return None
    param_df = pd.DataFrame(params)
    variance_df = pd.DataFrame(variances)
    qbar = param_df.mean(axis=0)
    within_var = variance_df.mean(axis=0)
    between_var = (
        param_df.var(axis=0, ddof=1).fillna(0.0)
        if len(param_df) > 1
        else pd.Series(0.0, index=qbar.index)
    )
    total_var = within_var + (1.0 + 1.0 / len(param_df)) * between_var
    pooled_se = np.sqrt(np.maximum(total_var, 1e-12))
    ci = pd.DataFrame(
        {
            0: qbar - NORMAL_CRITICAL_VALUE * pooled_se,
            1: qbar + NORMAL_CRITICAL_VALUE * pooled_se,
        }
    )
    return (
        qbar,
        pooled_se,
        np.sqrt(np.maximum(within_var, 0.0)),
        np.sqrt(np.maximum(between_var, 0.0)),
        ci,
        int(np.mean(n_used)),
        len(param_df),
    )


def _build_base_frame(
    trajectory_obs: np.ndarray,
    observed: np.ndarray,
    diabetes: np.ndarray,
    htn: np.ndarray,
    male: np.ndarray,
    time: np.ndarray,
) -> pd.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        early = np.nanmean(trajectory_obs[:, :3, :], axis=1)
    base = coefsim._build_base_imputation_frame(early, observed, diabetes, htn, male)
    first_half_obs = observed[:, :3, :]
    for k, name in enumerate(BIOMARKERS):
        count = first_half_obs[:, :, k].sum(axis=1)
        last_gap = np.full(len(diabetes), time[-1] + 1.0)
        for i in range(len(diabetes)):
            idx = np.flatnonzero(first_half_obs[i, :, k])
            if idx.size:
                last_gap[i] = time[3] - time[idx[-1]]
        base[f"{name}_early_count"] = count
        base[f"{name}_early_gap_to_late"] = last_gap
    return base
