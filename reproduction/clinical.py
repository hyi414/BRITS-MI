"""Summarize nine biomarker coefficients over simulation cohorts."""

import numpy as np
import pandas as pd
from scipy.stats import t

TERMS = [
    "late_ast",
    "late_alt",
    "late_platelet",
    "slope_ast",
    "slope_alt",
    "slope_platelet",
    "late_ast_x_diabetes",
    "slope_ast_x_diabetes",
    "slope_platelet_x_htn",
]


def summarize(df, terms, study):
    part = df[df.term.isin(terms)].copy()
    records = []
    overall = []
    audit = []
    for (pct, method), g in part.groupby(["missing_percentage", "method"]):
        x = g.pivot(index="seed", columns="term", values="estimate").reindex(
            columns=terms
        )
        se = g.pivot(index="seed", columns="term", values="std_error").reindex_like(x)
        target = g.groupby("term").reference.first().reindex(terms).to_numpy()
        coverage = (
            g.pivot(index="seed", columns="term", values="covered")
            .reindex_like(x)
            .to_numpy()
        )
        if x.empty:
            continue
        assert np.isfinite(x).all().all() and np.isfinite(se).all().all()
        x = x.to_numpy()
        se = se.to_numpy()
        n = len(x)
        err = x - target
        bias = err.mean(0)
        halfwidth = 1.96 * se
        replay = (np.abs(err) <= halfwidth).astype(float)
        assert np.array_equal(coverage, replay), (study, pct, method, "coverage replay")
        centered = (np.abs(x - x.mean(0)) <= halfwidth).astype(float)
        loo = (
            (np.abs(x - (x.sum(0) - x) / (n - 1)) <= halfwidth).astype(float)
            if n > 1
            else np.full_like(x, np.nan)
        )
        empirical = x.std(0, ddof=1)
        variance = x.var(0, ddof=0)
        mse = (err**2).mean(0)
        assert np.allclose(mse, bias**2 + variance, atol=1e-12, rtol=1e-10)
        for j, term in enumerate(terms):
            records.append(
                dict(
                    study=study,
                    missing_percentage=pct,
                    method=method,
                    term=term,
                    n_valid=n,
                    reference=target[j],
                    estimate=x[:, j].mean(),
                    bias=bias[j],
                    relative_bias=100 * bias[j] / target[j],
                    mse=mse[j],
                    bias_squared=bias[j] ** 2,
                    sampling_variance=variance[j],
                    empirical_sd=empirical[j],
                    average_model_se=se[:, j].mean(),
                    rms_model_se=np.sqrt((se[:, j] ** 2).mean()),
                    empirical_consistency=empirical[j] / se[:, j].mean(),
                    coverage=coverage[:, j].mean(),
                    bias_eliminated_coverage=centered[:, j].mean(),
                    loo_bias_eliminated_coverage=loo[:, j].mean(),
                )
            )
        rng = np.random.default_rng(40913)
        draws = []
        for _ in range(20):
            ix = rng.integers(n, size=(100, n))
            bx = x[ix]
            be = err[ix]
            bs = se[ix]
            draws.append(
                np.column_stack(
                    [
                        100 * np.abs(be.mean(1) / target).mean(1),
                        (be**2).mean((1, 2)),
                        coverage[ix].mean((1, 2)),
                        (np.abs(bx - bx.mean(1)[:, None]) <= 1.96 * bs).mean((1, 2)),
                        (bx.std(1, ddof=1) / bs.mean(1)).mean(1),
                    ]
                )
            )
        boots = np.concatenate(draws)
        vals = [
            100 * np.abs(bias / target).mean(),
            mse.mean(),
            coverage.mean(),
            centered.mean(),
            (empirical / se.mean(0)).mean(),
        ]
        for j, metric in enumerate(
            [
                "relative_bias",
                "mse",
                "coverage",
                "bias_eliminated_coverage",
                "empirical_consistency",
            ]
        ):
            lo, hi = np.quantile(boots[:, j], [0.025, 0.975])
            overall.append(
                dict(
                    study=study,
                    missing_percentage=pct,
                    method=method,
                    metric=metric,
                    mean=vals[j],
                    lower=lo,
                    upper=hi,
                    n=n,
                )
            )
        audit.append(
            dict(
                study=study,
                missing_percentage=pct,
                method=method,
                n=n,
                terms=len(terms),
                absolute_bias=np.abs(bias).mean(),
                bias_squared=np.mean(bias**2),
                variance=variance.mean(),
                mse=mse.mean(),
                coverage=coverage.mean(),
                bias_eliminated_coverage=centered.mean(),
                loo_bias_eliminated_coverage=loo.mean(),
                empirical_consistency=(empirical / se.mean(0)).mean(),
                max_identity_error=float(np.max(np.abs(mse - bias * bias - variance))),
            )
        )
    return pd.DataFrame(records), pd.DataFrame(overall), pd.DataFrame(audit)


def read_fits(directory):
    names = {
        "brits_mi_gradient": "BRITS-MI",
        "mice": "MICE",
        "missforest": "missForest",
        "mean_impute": "Mean imputation",
        "complete_case": "Complete case",
    }

    def read(kind):
        files = sorted(directory.glob(f"*/{kind}_by_run.csv"))
        if not files:
            raise ValueError(f"No {kind} files under {directory}")
        raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        raw = raw.loc[raw.method.isin(names)].copy()
        raw["method"] = raw.method.map(names)
        raw["missing_percentage"] = 100 * raw.target_missing
        return raw

    acc, coef = read("metrics"), read("coefficient")
    if acc.duplicated(["method", "seed", "missing_percentage"]).any():
        raise ValueError("Duplicated clinical cohort, method and missing percentage")
    coef = coef.rename(columns={"coefficient": "term", "true_value": "reference"})
    return coef[coef.term.isin(TERMS)], acc[acc.method != "Complete case"]


def rebuild(data, fits=None):
    if fits is None:
        coef = pd.read_csv(
            data / "clinical_coefficients.csv.gz", float_precision="round_trip"
        )
        acc = pd.read_csv(
            data / "clinical_accuracy.csv.gz", float_precision="round_trip"
        )
    else:
        coef, acc = read_fits(fits)
        expected = set(range(1200000, 1200200))
        for pct in (20, 40, 60):
            for method in ("BRITS-MI", "MICE", "missForest", "Mean imputation"):
                subset = acc[(acc.missing_percentage == pct) & (acc.method == method)]
                if set(subset.seed) != expected:
                    raise ValueError(
                        f"Expected all 200 manuscript seeds for {method}, {pct}%"
                    )
        cc = (
            coef[coef.method == "Complete case"]
            .groupby("missing_percentage")
            .seed.nunique()
        )
        if cc.to_dict() != {20: 125}:
            raise ValueError("Complete-case counts differ from the manuscript figure")
    by_term, overall, _ = summarize(coef, TERMS, "clinical")
    records = []
    for (pct, method), rows in acc.groupby(["missing_percentage", "method"]):
        for metric, col in [
            ("cell_error", "imputation_rmse"),
            ("trajectory_error", "trajectory_summary_rmse"),
        ]:
            v = rows[col].dropna()
            half = t.ppf(0.975, len(v) - 1) * v.sem()
            records.append(
                dict(
                    study="clinical",
                    missing_percentage=pct,
                    method=method,
                    metric=metric,
                    mean=v.mean(),
                    lower=v.mean() - half,
                    upper=v.mean() + half,
                    n=len(v),
                )
            )
    return by_term, pd.concat([overall, pd.DataFrame(records)], ignore_index=True)
