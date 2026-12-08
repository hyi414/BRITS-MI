#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
HIST_PATH = ROOT / "scripts" / "history_features.py"
DGP1_PATH = ROOT / "scripts" / "trajectory_design.py"

SPEC = importlib.util.spec_from_file_location("hist_sim", HIST_PATH)
hist_sim = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(hist_sim)

DGP_SPEC = importlib.util.spec_from_file_location("dgp1", DGP1_PATH)
dgp1 = importlib.util.module_from_spec(DGP_SPEC)
assert DGP_SPEC and DGP_SPEC.loader
DGP_SPEC.loader.exec_module(dgp1)

coefsim = hist_sim.coefsim
BIOMARKERS = dgp1.BIOMARKERS
TRUE_BETA = dgp1.TRUE_BETA
COEFFICIENT_LABELS = dgp1.COEFFICIENT_LABELS

METHOD_LABELS = {
    "full_data": "Full data",
    "role_vc_brits_mi": "Role-aware VC-BRITS MI",
    "role_vc_saits_mi": "Role-aware VC-SAITS MI",
    "avc_smc_saits_mi": "Adaptive VC-SMC-SAITS MI",
    "avc_smc_brits_mi": "Adaptive VC-SMC-BRITS MI",
    "vc_smc_saits_mi": "VC-SMC-SAITS multiple imputation",
    "vc_smc_brits_mi": "VC-SMC-BRITS multiple imputation",
    "smc_saits_mi": "SMC-SAITS multiple imputation",
    "smc_brits_mi": "SMC-BRITS multiple imputation",
    "gm_saits_stochastic_mi": "GM-SAITS stochastic MI",
    "gm_brits_stochastic_mi": "GM-BRITS stochastic MI",
    "saits_outcome_history": "SAITS outcome + history",
    "brits_outcome_history": "BRITS outcome + history",
    "mice": "MICE",
    "missforest": "Missforest",
    "mean_impute": "Mean imputation",
    "brits_impute_only": "BRITS impute only",
}

METHOD_ORDER = tuple(METHOD_LABELS)
COLORS = {
    "full_data": "#74c7b0",
    "role_vc_brits_mi": "#3b0f00",
    "role_vc_saits_mi": "#001f10",
    "avc_smc_saits_mi": "#002d16",
    "avc_smc_brits_mi": "#4d1600",
    "vc_smc_saits_mi": "#00441b",
    "vc_smc_brits_mi": "#7f2704",
    "smc_saits_mi": "#005a32",
    "smc_brits_mi": "#8c2d04",
    "gm_saits_stochastic_mi": "#018571",
    "gm_brits_stochastic_mi": "#a6611a",
    "saits_outcome_history": "#1b9e77",
    "brits_outcome_history": "#d95f02",
    "mice": "#f2d263",
    "missforest": "#66a61e",
    "mean_impute": "#c4a76b",
    "brits_impute_only": "#9b95d1",
}

SCENARIOS = {
    "baseline_irregular": {
        "label": "Baseline irregularity",
        "time": np.array([0.00, 0.12, 0.29, 0.51, 0.76, 1.00]),
        "late_accel_mult": 1.00,
        "pulse_mult": 1.00,
        "noise_mult": 1.00,
        "missing_abnormality_mult": 1.00,
        "missing_slope_mult": 1.00,
    },
    "strong_irregular": {
        "label": "Strong irregularity",
        "time": np.array([0.00, 0.05, 0.18, 0.43, 0.72, 1.00]),
        "late_accel_mult": 1.28,
        "pulse_mult": 1.20,
        "noise_mult": 1.10,
        "missing_abnormality_mult": 1.25,
        "missing_slope_mult": 1.35,
    },
}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _simulate_irregular_trajectory(
    rng: np.random.Generator,
    diabetes: np.ndarray,
    htn: np.ndarray,
    male: np.ndarray,
    scenario: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    cfg = SCENARIOS[scenario]
    time = np.asarray(cfg["time"], dtype=float)
    n = len(diabetes)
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
    late_mult = float(cfg["late_accel_mult"])
    pulse_mult = float(cfg["pulse_mult"])
    noise_mult = float(cfg["noise_mult"])
    ast = (
        0.16 * severity[:, None]
        + 0.42 * chronic_slope[:, None] * t
        + 0.96 * late_mult * late_acceleration[:, None] * bend
        + 0.42 * pulse_mult * late_activity[:, None] * pulse
        + 0.12 * diabetes[:, None]
        + rng.normal(scale=0.40 * noise_mult, size=(n, len(time)))
    )
    alt = (
        0.12 * severity[:, None]
        + 0.34 * chronic_slope[:, None] * t
        + 0.78 * late_mult * late_acceleration[:, None] * bend
        + 0.34 * pulse_mult * late_activity[:, None] * pulse
        + 0.18 * diabetes[:, None]
        + rng.normal(scale=0.44 * noise_mult, size=(n, len(time)))
    )
    platelet = (
        -0.14 * severity[:, None]
        - 0.38 * chronic_slope[:, None] * t
        - 0.88 * late_mult * late_acceleration[:, None] * bend
        - 0.38 * pulse_mult * late_activity[:, None] * pulse
        - 0.12 * htn[:, None]
        + rng.normal(scale=0.40 * noise_mult, size=(n, len(time)))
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


def _make_missingness_targeted(
    trajectory: np.ndarray,
    outcome: np.ndarray,
    diabetes: np.ndarray,
    htn: np.ndarray,
    latent: dict[str, np.ndarray],
    time: np.ndarray,
    rng: np.random.Generator,
    target_late_missing: float,
    scenario: str,
) -> np.ndarray:
    cfg = SCENARIOS[scenario]
    features = dgp1._trajectory_features(trajectory, time)
    slope_pressure = (
        0.30 * features["slope_ast"].to_numpy()
        + 0.22 * features["slope_alt"].to_numpy()
        - 0.28 * features["slope_platelet"].to_numpy()
    )
    visit_shift = np.array([-0.30, -0.06, -0.16, -0.50, 0.12, 0.62])
    marker_shift = np.array([0.05, -0.02, 0.14])
    abnormality = np.stack(
        [trajectory[:, :, 0], trajectory[:, :, 1], -trajectory[:, :, 2]], axis=2
    )
    component = (
        1.05 * outcome[:, None, None]
        + 0.28 * diabetes[:, None, None]
        + 0.16 * htn[:, None, None]
        + visit_shift[None, :, None]
        + marker_shift[None, None, :]
        + float(cfg["missing_abnormality_mult"]) * 0.18 * abnormality
        + float(cfg["missing_slope_mult"])
        * 0.26
        * slope_pressure[:, None, None]
        * (time[None, :, None] > 0.50)
        + 0.08 * latent["late_activity"][:, None, None]
        + rng.normal(scale=0.24, size=trajectory.shape)
    )
    late = np.zeros_like(component, dtype=bool)
    late[:, -3:, :] = True
    lo, hi = -8.0, 8.0
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        expected = float(_sigmoid(mid + component)[late].mean())
        if expected < target_late_missing:
            lo = mid
        else:
            hi = mid
    p_missing = _sigmoid(0.5 * (lo + hi) + component)
    return rng.binomial(1, 1.0 - p_missing).astype(bool)


def summarize(coef_df: pd.DataFrame, metric_df: pd.DataFrame) -> pd.DataFrame:
    coef_summary = coef_df.groupby(
        ["scenario", "scenario_label", "target_missing", "n_imputations", "method"],
        as_index=False,
    ).agg(
        mean_abs_bias=("abs_bias", "mean"),
        coefficient_mse=("squared_error", "mean"),
        mean_abs_excess_error=("abs_excess_error", "mean"),
        excess_mse=("squared_excess_error", "mean"),
        mean_model_se=("std_error", "mean"),
        coverage=("covered", "mean"),
        n_runs=("seed", "nunique"),
    )
    metric_summary = metric_df.groupby(
        ["scenario", "scenario_label", "target_missing", "n_imputations", "method"],
        as_index=False,
    ).agg(
        auroc_mean=("auroc", "mean"),
        auroc_sd=("auroc", "std"),
        auprc_mean=("auprc", "mean"),
        balanced_accuracy_mean=("balanced_accuracy", "mean"),
        log_loss_mean=("log_loss", "mean"),
        imputation_rmse_mean=("imputation_rmse", "mean"),
        summary_mse_mean=("summary_mse", "mean"),
    )
    out = coef_summary.merge(
        metric_summary,
        on=["scenario", "scenario_label", "target_missing", "n_imputations", "method"],
        how="inner",
    )
    out["method_label"] = out["method"].map(METHOD_LABELS)
    return out
