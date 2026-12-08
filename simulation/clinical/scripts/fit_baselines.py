#!/usr/bin/env python3
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linprog
import statsmodels.api as sm


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import fit_mice as association  # noqa: E402


SCENARIO = "baseline_harder"
METHODS = ("full_data", "mean_impute", "complete_case")
association.METHOD_LABELS.update(
    {
        "full_data": "Full data",
        "mean_impute": "Mean imputation",
        "complete_case": "Complete case",
    }
)


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def fit_complete_cases(
    data: dict, seed: int, missing_rate: float
) -> tuple[list[dict], dict]:
    keep = data["observed"][:, -3:, :].all(axis=(1, 2))
    n = int(keep.sum())
    base = dict(
        seed=seed,
        scenario=SCENARIO,
        scenario_label=association.SCENARIOS[SCENARIO]["label"],
        target_missing=missing_rate,
        method="complete_case",
        method_label="Complete case",
        n_imputations=1,
    )
    metric = dict(
        **base,
        coefficient_n_used=n,
        coefficient_fit_success=0.0,
        coefficient_n_fit_draws=0,
        imputation_rmse=np.nan,
        trajectory_summary_rmse=np.nan,
    )
    if n < 1 + len(association.TRUE_BETA):
        return [], dict(metric, failure="fewer subjects than parameters")
    features = association.dgp1._trajectory_features(
        data["trajectory_obs"][keep], data["time"]
    )
    xx = sm.add_constant(
        association.dgp1._design(
            features, *(data[k][keep] for k in ("diabetes", "hypertension", "male"))
        ),
        has_constant="add",
    )
    y = data["outcome"][keep]
    if np.linalg.matrix_rank(xx) < xx.shape[1]:
        return [], dict(metric, failure="rank deficient")
    if len(np.unique(y)) < 2:
        return [], dict(metric, failure="one outcome category")
    # A nonnegative signed margin, positive for at least one subject, gives separation.
    a = xx.to_numpy(float)
    sd = a.std(axis=0)
    signed = a / np.where(sd == 0, 1, sd) * (2 * y[:, None] - 1)
    lp = linprog(
        -signed.sum(axis=0),
        A_ub=-signed,
        b_ub=np.zeros(n),
        bounds=[(-1, 1)] * xx.shape[1],
        method="highs",
    )
    if not lp.success:
        raise RuntimeError("Complete-case separation check failed: " + lp.message)
    if -lp.fun > 1e-7 or n < 25:
        return [], dict(
            metric,
            failure="separation" if -lp.fun > 1e-7 else "below 25 complete subjects",
        )
    model = sm.GLM(y, xx, family=sm.families.Binomial()).fit(maxiter=100)
    if (
        not model.converged
        or not np.isfinite([model.params, model.bse]).all()
        or (model.bse <= 0).any()
    ):
        return [], dict(metric, failure="invalid MLE or standard error")
    rows = []
    for term, truth in association.TRUE_BETA.items():
        b, se = float(model.params[term]), float(model.bse[term])
        rows.append(
            dict(
                **base,
                coefficient=term,
                coefficient_label=association.COEFFICIENT_LABELS[term],
                true_value=truth,
                estimate=b,
                std_error=se,
                within_std_error=se,
                between_imputation_sd=0.0,
                bias=b - truth,
                abs_bias=abs(b - truth),
                squared_error=(b - truth) ** 2,
                covered=float(abs(b - truth) <= 1.96 * se),
                n_used=n,
                n_fit_draws=1,
            )
        )
    return rows, dict(metric, coefficient_fit_success=1.0, coefficient_n_fit_draws=1)


def run_one(task: tuple[int, float, int]) -> tuple[list[dict], list[dict]]:
    seed, missing_rate, n_subjects = task
    data = association.generate_locked_dataset(seed, SCENARIO, n_subjects, missing_rate)
    full = association.hist_sim._cell_frame(data["trajectory"])
    observed = data["late_observed"].copy()
    mean_completed = observed.copy()
    for column in association.TARGET_COLUMNS:
        mean_completed[column] = mean_completed[column].fillna(
            mean_completed[column].mean()
        )
    draws = {
        "full_data": [full],
        "mean_impute": [mean_completed],
    }

    coefficient_rows: list[dict] = []
    metric_rows: list[dict] = []
    for method in METHODS:
        if method == "complete_case":
            rows, metric = fit_complete_cases(data, seed, missing_rate)
            coefficient_rows.extend(rows)
            metric_rows.append(metric)
            continue
        try:
            rows, metric = association.score_method(
                data,
                draws[method],
                seed,
                SCENARIO,
                method,
                missing_rate,
            )
            coefficient_rows.extend(rows)
            metric_rows.append(metric)
        except Exception as exc:
            metric_rows.append(
                {
                    "seed": seed,
                    "scenario": SCENARIO,
                    "scenario_label": association.SCENARIOS[SCENARIO]["label"],
                    "target_missing": missing_rate,
                    "n_imputations": 1,
                    "method": method,
                    "method_label": association.METHOD_LABELS[method],
                    "imputation_rmse": np.nan,
                    "trajectory_summary_rmse": np.nan,
                    "coefficient_fit_success": 0.0,
                    "coefficient_n_used": 0,
                    "coefficient_n_fit_draws": 0,
                    "failure": repr(exc),
                }
            )
    return coefficient_rows, metric_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--n", type=int, default=2000)
    parser.add_argument("--nsim", type=int, default=100)
    parser.add_argument("--seed-start", type=int, default=1_200_000)
    parser.add_argument(
        "--missing-rates", nargs="+", type=float, default=[0.20, 0.40, 0.60]
    )
    parser.add_argument("--n-workers", type=int, default=6)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    coefficient_path = args.outdir / "coefficient_by_run.csv"
    metric_path = args.outdir / "metrics_by_run.csv"
    coefficient_rows = (
        pd.read_csv(coefficient_path).to_dict("records")
        if args.resume and coefficient_path.exists()
        else []
    )
    metric_rows = (
        pd.read_csv(metric_path).to_dict("records")
        if args.resume and metric_path.exists()
        else []
    )
    completed = {
        (int(row["seed"]), float(row["target_missing"]))
        for row in metric_rows
        if row.get("method") == "mean_impute"
    }
    tasks = [
        (seed, rate, args.n)
        for rate in args.missing_rates
        for seed in range(args.seed_start, args.seed_start + args.nsim)
        if (seed, rate) not in completed
    ]

    with ProcessPoolExecutor(max_workers=args.n_workers) as executor:
        futures = {executor.submit(run_one, task): task for task in tasks}
        for index, future in enumerate(as_completed(futures), 1):
            coefficients, metrics = future.result()
            coefficient_rows.extend(coefficients)
            metric_rows.extend(metrics)
            if index == 1 or index % 10 == 0 or index == len(tasks):
                atomic_csv(pd.DataFrame(coefficient_rows), coefficient_path)
                atomic_csv(pd.DataFrame(metric_rows), metric_path)
                print(f"simple baselines {index}/{len(tasks)}", flush=True)

    coefficients = pd.DataFrame(coefficient_rows).drop_duplicates(
        ["seed", "target_missing", "method", "coefficient"], keep="last"
    )
    metrics = pd.DataFrame(metric_rows).drop_duplicates(
        ["seed", "target_missing", "method"], keep="last"
    )
    atomic_csv(coefficients, coefficient_path)
    atomic_csv(metrics, metric_path)
    config = {
        "experiment": "clinical association simulation simple references",
        "scenario": SCENARIO,
        "n_subjects": args.n,
        "n_runs_per_missingness_level": args.nsim,
        "missingness_levels": args.missing_rates,
        "seed_start": args.seed_start,
        "methods": list(METHODS),
        "mean_imputation": "column means of observed late-cell values",
    }
    (args.outdir / "config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
