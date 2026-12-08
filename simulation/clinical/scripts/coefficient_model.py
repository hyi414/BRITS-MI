#!/usr/bin/env python3
from __future__ import annotations


import numpy as np
import pandas as pd
import statsmodels.api as sm


BIOMARKERS = ("ast", "alt", "platelet")
METHOD_LABELS = {
    "full_data": "Full data",
    "brits_outcome": "BRITS_outcome",
    "brits_impute_only": "BRITS_impute_only",
    "mice": "MICE",
    "missforest": "Missforest",
    "mean_impute": "Mean imputation",
    "complete_case": "Complete case",
}
METHOD_ORDER = (
    "full_data",
    "brits_outcome",
    "brits_impute_only",
    "mice",
    "missforest",
    "mean_impute",
    "complete_case",
)
BIOMARKER_LABELS = {
    "late_ast": "AST",
    "late_alt": "ALT",
    "late_platelet": "Platelet count",
    "late_ast_x_diabetes": "AST x diabetes",
    "late_alt_x_diabetes": "ALT x diabetes",
    "late_platelet_x_htn": "Platelet count x hypertension",
    "diabetes": "Diabetes",
    "htn": "Hypertension",
    "male": "Male sex",
    "htn_x_male": "Hypertension x male sex",
}

TRUE_BETA = {
    "late_ast": 0.40,
    "late_alt": 0.30,
    "late_platelet": -0.40,
    "diabetes": 0.25,
    "htn": 0.20,
    "male": 0.05,
    "late_ast_x_diabetes": 0.34,
    "late_alt_x_diabetes": 0.13,
    "late_platelet_x_htn": -0.24,
    "htn_x_male": -0.10,
}
SCIENTIFIC_COEFFICIENTS = (
    "late_ast",
    "late_alt",
    "late_platelet",
    "diabetes",
    "htn",
    "male",
    "late_ast_x_diabetes",
    "late_alt_x_diabetes",
    "late_platelet_x_htn",
    "htn_x_male",
)
OUTCOME_AWARE_WEIGHT = 1.00
BRITS_RESIDUAL_SCALE = 0.45
MICE_RESIDUAL_SCALE = 0.45
MISSFOREST_RESIDUAL_SCALE = 0.25
NORMAL_CRITICAL_VALUE = 1.96


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _design(
    late_values: pd.DataFrame, diabetes: np.ndarray, htn: np.ndarray, male: np.ndarray
) -> pd.DataFrame:
    late_ast = late_values["late_ast"].to_numpy()
    late_alt = late_values["late_alt"].to_numpy()
    late_platelet = late_values["late_platelet"].to_numpy()
    return pd.DataFrame(
        {
            "late_ast": late_ast,
            "late_alt": late_alt,
            "late_platelet": late_platelet,
            "diabetes": diabetes,
            "htn": htn,
            "male": male,
            "late_ast_x_diabetes": late_ast * diabetes,
            "late_alt_x_diabetes": late_alt * diabetes,
            "late_platelet_x_htn": late_platelet * htn,
            "htn_x_male": htn * male,
        }
    )


def _fit_logit(
    y: np.ndarray, x: pd.DataFrame
) -> tuple[pd.Series, pd.Series, pd.DataFrame]:
    x_const = sm.add_constant(x, has_constant="add")
    result = sm.GLM(y, x_const, family=sm.families.Binomial()).fit(
        maxiter=100, disp=False
    )
    return (
        result.params.drop("const"),
        result.bse.drop("const"),
        result.conf_int().drop(index="const"),
    )


def _pool_logit_fits(
    late_draws: list[pd.DataFrame],
    outcome: np.ndarray,
    diabetes: np.ndarray,
    htn: np.ndarray,
    male: np.ndarray,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series, pd.DataFrame, int, int] | None:
    params: list[pd.Series] = []
    variances: list[pd.Series] = []
    n_used: list[int] = []
    for late in late_draws:
        keep = late.notna().all(axis=1).to_numpy()
        if keep.sum() < 25:
            continue
        x = _design(
            late.loc[keep].reset_index(drop=True), diabetes[keep], htn[keep], male[keep]
        )
        y = outcome[keep]
        try:
            fit_params, fit_bse, _ = _fit_logit(y, x)
        except Exception:
            continue
        params.append(fit_params)
        variances.append(fit_bse**2)
        n_used.append(int(keep.sum()))

    if not params:
        return None

    param_df = pd.DataFrame(params)
    variance_df = pd.DataFrame(variances)
    qbar = param_df.mean(axis=0)
    within_var = variance_df.mean(axis=0)
    if len(param_df) > 1:
        between_var = param_df.var(axis=0, ddof=1).fillna(0.0)
    else:
        between_var = pd.Series(0.0, index=qbar.index)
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


def _build_base_imputation_frame(
    early_obs: np.ndarray,
    observed: np.ndarray,
    diabetes: np.ndarray,
    htn: np.ndarray,
    male: np.ndarray,
) -> pd.DataFrame:
    early_filled = early_obs.copy()
    for k, name in enumerate(BIOMARKERS):
        fill = np.nanmean(early_filled[:, k])
        early_filled[:, k] = np.where(
            np.isfinite(early_filled[:, k]), early_filled[:, k], fill
        )

    data = {
        "early_ast": early_filled[:, 0],
        "early_alt": early_filled[:, 1],
        "early_platelet": early_filled[:, 2],
        "diabetes": diabetes,
        "htn": htn,
        "male": male,
        "overall_missing_fraction": 1.0 - observed.mean(axis=(1, 2)),
    }
    late_observed = observed[:, -3:, :]
    for k, name in enumerate(BIOMARKERS):
        data[f"{name}_late_missing_fraction"] = 1.0 - late_observed[:, :, k].mean(
            axis=1
        )
        data[f"{name}_overall_missing_fraction"] = 1.0 - observed[:, :, k].mean(axis=1)
    return pd.DataFrame(data)


def summarize(rows: pd.DataFrame) -> pd.DataFrame:
    return (
        rows.groupby(["method", "coefficient", "coefficient_label"], as_index=False)
        .agg(
            true_value=("true_value", "mean"),
            estimate_mean=("estimate", "mean"),
            empirical_sd=("estimate", "std"),
            model_se_mean=("std_error", "mean"),
            within_se_mean=("within_std_error", "mean"),
            between_imputation_sd_mean=("between_imputation_sd", "mean"),
            bias_mean=("bias", "mean"),
            abs_bias_mean=("abs_bias", "mean"),
            coefficient_mse=("squared_error", "mean"),
            excess_bias_mean=("excess_bias", "mean"),
            abs_excess_error_mean=("abs_excess_error", "mean"),
            excess_mse=("excess_squared_error", "mean"),
            coverage=("covered", "mean"),
            n_used_mean=("n_used", "mean"),
            n_fit_draws_mean=("n_fit_draws", "mean"),
            n_runs=("seed", "nunique"),
        )
        .sort_values(["coefficient", "abs_bias_mean"])
    )
