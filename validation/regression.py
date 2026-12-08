"""Pool the six index-laboratory coefficients in the three-stage regression."""

import numpy as np
import pandas as pd
from scipy.stats import t
import statsmodels.api as sm


def pool_stage_effects(labels, covariates, lab_draws):
    """Estimate AST, ALT and platelet log odds ratios for F2 and F3-F4 versus F0-F1."""
    labels, covariates = np.asarray(labels), np.asarray(covariates)
    if set(np.unique(labels)) != {0, 1, 2} or len(lab_draws) == 0:
        raise ValueError(
            "Three stage categories and at least one imputed dataset are required"
        )
    s = (covariates - covariates.mean(0)) / covariates.std(0)
    estimates, variances = [], []
    for labs in lab_draws:
        x = np.column_stack([np.ones(len(labels)), labs, s])
        if np.shape(labs) != (len(labels), 3) or np.linalg.matrix_rank(x) != x.shape[1]:
            raise ValueError("Expected three laboratory columns and a full-rank design")
        fit = sm.MNLogit(labels, x).fit(disp=False, maxiter=100)
        if not fit.mle_retvals["converged"] or not np.isfinite(fit.bse).all():
            raise ArithmeticError("Stage regression did not converge")
        estimates.append(fit.params[1:4])
        variances.append(fit.bse[1:4] ** 2)
    m = len(estimates)
    beta = np.mean(estimates, axis=0)
    within = np.mean(variances, axis=0)
    between = np.var(estimates, axis=0, ddof=1) if m > 1 else np.zeros_like(beta)
    total = within + (1 + 1 / m) * between
    fraction = (1 + 1 / m) * between / total
    dfc = len(labels) - x.shape[1]
    df = (
        1 / (fraction**2 / (m - 1) + 1 / ((dfc + 1) / (dfc + 3) * dfc * (1 - fraction)))
        if m > 1
        else np.full_like(beta, dfc)
    )
    half = t.ppf(0.975, df) * np.sqrt(total)
    return pd.DataFrame(
        [
            dict(
                lab=lab,
                contrast=contrast,
                estimate=beta[j, k],
                se=np.sqrt(total[j, k]),
                lower=beta[j, k] - half[j, k],
                upper=beta[j, k] + half[j, k],
                within=within[j, k],
                between=between[j, k],
            )
            for j, lab in enumerate(("AST", "ALT", "Platelet"))
            for k, contrast in enumerate(("F2 vs F0-F1", "F3-F4 vs F0-F1"))
        ]
    )
