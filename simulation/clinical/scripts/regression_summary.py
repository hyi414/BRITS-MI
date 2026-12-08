#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SIM_PATH = ROOT / "scripts" / "clinical_dgp.py"

SPEC = importlib.util.spec_from_file_location("gm_grid", SIM_PATH)
sim = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(sim)

hist_sim = sim.hist_sim
dgp1 = sim.dgp1
BIOMARKERS = sim.BIOMARKERS
TRUE_BETA = sim.TRUE_BETA
COEFFICIENT_LABELS = sim.COEFFICIENT_LABELS

BASE_METHOD_LABELS = {
    "full_data": "Full data",
    "vc_smc_brits_mi": "VC-SMC-BRITS MI",
    "adaptive_posterior_vc_smc_brits": "Adaptive posterior VC-SMC-BRITS",
    "gm_brits_stochastic_mi": "GM-BRITS stochastic MI",
    "mice": "MICE",
    "missforest": "Missforest",
    "brits_impute_only": "BRITS imputation-only",
}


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
            mean_abs_bias=("abs_bias", "mean"),
            coefficient_mse=("squared_error", "mean"),
            coverage=("covered", "mean"),
            empirical_se=("estimate", lambda x: float(np.std(x, ddof=1))),
            average_se=("std_error", "mean"),
            within_se=("within_std_error", "mean"),
            between_imputation_sd=("between_imputation_sd", "mean"),
            n_runs=("seed", "nunique"),
        )
        .reset_index(drop=True)
    )
    by_term["abs_signed_bias"] = by_term["signed_bias"].abs()
    by_term["se_ratio"] = by_term["average_se"] / by_term["empirical_se"].replace(
        0, np.nan
    )

    coef_overall = by_term.groupby(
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
        mean_abs_run_bias=("mean_abs_bias", "mean"),
        coefficient_mse=("coefficient_mse", "mean"),
        coverage=("coverage", "mean"),
        empirical_se=("empirical_se", "mean"),
        average_se=("average_se", "mean"),
        se_ratio=("se_ratio", "mean"),
        between_imputation_sd=("between_imputation_sd", "mean"),
        n_runs=("n_runs", "min"),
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
        auroc_mean=("auroc", "mean"),
        auprc_mean=("auprc", "mean"),
        log_loss_mean=("log_loss", "mean"),
        imputation_rmse_mean=("imputation_rmse", "mean"),
        summary_mse_mean=("summary_mse", "mean"),
    )
    overall = coef_overall.merge(
        metric_summary,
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
