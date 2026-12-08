#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import PerfectSeparationWarning

warnings.filterwarnings("ignore", category=PerfectSeparationWarning)
warnings.filterwarnings(
    "ignore", message="overflow encountered in exp", category=RuntimeWarning
)


ROOT = Path(__file__).resolve().parents[1]
TEST_PATH = ROOT / "scripts" / "regression_summary.py"

SPEC = importlib.util.spec_from_file_location("posterior_test", TEST_PATH)
posterior_test = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(posterior_test)

sim = posterior_test.sim
hist_sim = posterior_test.hist_sim
dgp1 = posterior_test.dgp1
BIOMARKERS = posterior_test.BIOMARKERS
TRUE_BETA = posterior_test.TRUE_BETA
COEFFICIENT_LABELS = posterior_test.COEFFICIENT_LABELS


LOCKED_SCENARIOS = {
    "mild_irregular": {
        "label": "Mild irregularity",
        "time": np.array([0.00, 0.15, 0.32, 0.54, 0.78, 1.00]),
        "late_accel_mult": 0.85,
        "pulse_mult": 0.85,
        "noise_mult": 0.90,
        "missing_abnormality_mult": 0.85,
        "missing_slope_mult": 0.85,
    },
    "baseline_irregular": sim.SCENARIOS["baseline_irregular"],
    "strong_irregular": sim.SCENARIOS["strong_irregular"],
}
sim.SCENARIOS.update(LOCKED_SCENARIOS)

METHOD_LABELS = {
    "full_data": "Oracle (full data)",
    "complete_case": "Complete case",
    "adaptive_posterior_vc_smc_brits": "BRITS",
    "mice": "MICE",
    "missforest": "Missforest",
    "mean_impute": "Mean imputation",
}
METHOD_ORDER = [
    "full_data",
    "adaptive_posterior_vc_smc_brits",
    "mice",
    "missforest",
    "mean_impute",
    "complete_case",
]
METHOD_COLORS = {
    "full_data": "#111827",
    "adaptive_posterior_vc_smc_brits": "#005f73",
    "mice": "#7b2cbf",
    "missforest": "#4EA8DE",
    "mean_impute": "#6b7280",
    "complete_case": "#9b2226",
}

DGP_TEXT = """DGP variables affecting longitudinal values:
severity = N(0,1) + 0.36 diabetes + 0.22 hypertension - 0.08 male sex;
chronic_slope = N(0,0.32^2) + 0.22 diabetes + 0.15 hypertension;
late_activity = N(0,1) + 0.18 diabetes + 0.12 hypertension;
late_acceleration = N(0,1) + 0.70 late_activity + 0.22 diabetes + 0.18 hypertension.
AST, ALT, and platelet trajectories are generated from severity, chronic slope,
late acceleration after time 0.45, a subject-specific pulse, biomarker-specific
clinical shifts, and scenario-specific late-acceleration, pulse, and noise
multipliers. Platelet effects have the opposite disease direction.

DGP variables affecting missingness:
missingness is non-monotone at biomarker-cell level and depends on fibrosis
outcome Y, diabetes, hypertension, visit time, biomarker type, abnormal observed
biomarker value (AST, ALT, and low platelet), slope pressure
0.30 slope_AST + 0.22 slope_ALT - 0.28 slope_platelet, late activity, and
scenario-specific abnormality/slope multipliers. The intercept is calibrated by
replicate to the target late-cell missingness.
"""


def summarize_effects(
    coef_df: pd.DataFrame, metric_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    by_term = (
        coef_df.groupby(
            [
                "scenario",
                "scenario_label",
                "target_missing",
                "n_imputations",
                "method",
                "method_label",
                "coefficient",
                "coefficient_label",
            ],
            as_index=False,
        )
        .agg(
            true_value=("true_value", "first"),
            estimate_mean=("estimate", "mean"),
            signed_bias=("bias", "mean"),
            mean_abs_run_bias=("abs_bias", "mean"),
            coefficient_mse=("squared_error", "mean"),
            coverage=("covered", "mean"),
            empirical_se=("estimate", lambda x: float(np.std(x, ddof=1))),
            average_se=("std_error", "mean"),
            within_se=("within_std_error", "mean"),
            between_imputation_sd=("between_imputation_sd", "mean"),
            n_runs=("seed", "nunique"),
            n_used_mean=("n_used", "mean"),
        )
        .reset_index(drop=True)
    )
    by_term["abs_signed_bias"] = by_term["signed_bias"].abs()
    by_term["se_ratio"] = by_term["average_se"] / by_term["empirical_se"].replace(
        0, np.nan
    )
    overall_coef = by_term.groupby(
        [
            "scenario",
            "scenario_label",
            "target_missing",
            "n_imputations",
            "method",
            "method_label",
        ],
        as_index=False,
    ).agg(
        mean_abs_signed_bias=("abs_signed_bias", "mean"),
        mean_abs_run_bias=("mean_abs_run_bias", "mean"),
        coefficient_mse=("coefficient_mse", "mean"),
        coverage=("coverage", "mean"),
        empirical_se=("empirical_se", "mean"),
        average_se=("average_se", "mean"),
        se_ratio=("se_ratio", "mean"),
        between_imputation_sd=("between_imputation_sd", "mean"),
        n_runs=("n_runs", "min"),
        n_used_mean=("n_used_mean", "mean"),
    )
    metric_summary = metric_df.groupby(
        [
            "scenario",
            "scenario_label",
            "target_missing",
            "n_imputations",
            "method",
            "method_label",
        ],
        as_index=False,
    ).agg(
        imputation_rmse_mean=("imputation_rmse", "mean"),
        imputation_rmse_sd=("imputation_rmse", "std"),
        trajectory_summary_rmse_mean=("trajectory_summary_rmse", "mean"),
        trajectory_summary_rmse_sd=("trajectory_summary_rmse", "std"),
        coefficient_fit_rate=("coefficient_fit_success", "mean"),
        coefficient_n_used_mean=("coefficient_n_used", "mean"),
    )
    overall = metric_summary.merge(
        overall_coef,
        on=[
            "scenario",
            "scenario_label",
            "target_missing",
            "n_imputations",
            "method",
            "method_label",
        ],
        how="left",
    )
    return by_term, overall
