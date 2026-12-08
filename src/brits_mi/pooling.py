"""Pool logistic regression coefficients on a common scale."""

import numpy as np
import pandas as pd
from scipy.stats import t

from .analysis import validated_logistic_fit, barnard_rubin_df


def pool_designs(designs, outcome, scale, truth):
    """Fit in raw units, then transform every estimate/covariance by one common SD."""
    fits = [validated_logistic_fit(outcome, design) for design in designs]
    names = list(designs[0].columns)
    scale = np.asarray(scale, dtype=float)
    estimates = np.array([np.asarray(fit.params)[1:] * scale for fit in fits])
    within = np.array([np.asarray(fit.bse)[1:] ** 2 * scale**2 for fit in fits]).mean(0)
    m = len(fits)
    between = estimates.var(0, ddof=1) if m > 1 else np.zeros_like(within)
    total = within + (1 + 1 / m) * between
    se = np.sqrt(total)
    df = barnard_rubin_df(within, between, m, len(outcome) - len(names) - 1)
    halfwidth = t.ppf(0.975, df) * se
    estimate = estimates.mean(0)
    truth = np.asarray(truth, dtype=float)
    error = estimate - truth
    return pd.DataFrame(
        dict(
            term=names,
            truth=truth,
            estimate=estimate,
            signed_error=error,
            squared_error=error**2,
            standard_error=se,
            within_variance=within,
            between_variance=between,
            degrees_of_freedom=df,
            lower=estimate - halfwidth,
            upper=estimate + halfwidth,
            covered=(np.abs(error) <= halfwidth).astype(float),
            n_imputations=m,
            n_subjects=len(outcome),
        )
    )
