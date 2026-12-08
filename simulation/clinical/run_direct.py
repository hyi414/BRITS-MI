"""Primary clinical simulation: refit the outcome model on direct BRITS-MI draws."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))
import recurrent_imputation as neural  # noqa: E402

SCENARIO = "baseline_harder"
METHOD = "brits_mi_gradient"
TERMS = (
    "late_ast",
    "late_alt",
    "late_platelet",
    "slope_ast",
    "slope_alt",
    "slope_platelet",
    "late_ast_x_diabetes",
    "slope_ast_x_diabetes",
    "slope_platelet_x_htn",
)
TRAINING = dict(
    m=50,
    crossfit_folds=3,
    validation_fraction=0.20,
    validation_mask_rate=0.20,
    training_mask_rate=0.20,
    hidden_size=48,
    batch_size=96,
    max_epochs=45,
    min_epochs=16,
    pretrain_epochs=8,
    downstream_warmup=6,
    patience=8,
    min_delta=1e-4,
    learning_rate=1e-3,
    weight_decay=1e-4,
    gradient_clip=5.0,
    lambda_directional=0.20,
    lambda_reconstruction_mse=1.0,
    lambda_cons=0.08,
    lambda_sum=0.20,
    lambda_down=0.45,
    downstream_objective="classification",
    lambda_head=0.10,
)


def validate_draws(draws, data):
    observed = data["observed"]
    if draws.shape != (TRAINING["m"], *observed.shape) or not np.isfinite(draws).all():
        raise ValueError("Invalid shape or nonfinite values in the recurrent draws")
    if not np.all(draws[:, observed] == data["trajectory"][observed]):
        raise ValueError("Draws do not match the cohort's observed measurements")
    if not np.all(np.any(draws[1:, ~observed] != draws[0, ~observed], axis=0)):
        raise ValueError(
            "Draws are constant at a missing cell; check the masking percentage"
        )


def evaluate_seed(seed, n, rate, cache=None):
    data = neural.generate_locked_dataset(seed, SCENARIO, n, rate)
    if cache is None:
        sampled, _, _, _, _ = neural.cross_fitted_completions(
            data,
            seed,
            argparse.Namespace(**TRAINING),
            TRAINING["lambda_down"],
            METHOD,
            torch.device("cpu"),
        )
        draws = np.stack(sampled)
    else:
        with np.load(cache / f"raw_seed_{seed}.npz", allow_pickle=False) as saved:
            draws = saved["raw_draws"]
    validate_draws(draws, data)
    coefficients, metrics = neural.evaluate_completions(
        data,
        list(draws),
        seed,
        SCENARIO,
        METHOD,
        {},
    )
    if len(coefficients) != 13 or metrics["coefficient_n_fit_draws"] != len(draws):
        raise RuntimeError(f"Incomplete outcome regression fits for seed {seed}")

    def record(row):
        return {
            key: None
            if isinstance(value, (float, np.floating)) and not np.isfinite(value)
            else value
            for key, value in row.items()
        }

    return {
        "coefficients": [record(row) for row in coefficients],
        "metrics": record(metrics),
    }


def summarize(coef, metrics):
    nine = coef[coef.coefficient.isin(TERMS)].copy()
    if not nine.groupby("seed").coefficient.nunique().eq(len(TERMS)).all():
        raise ValueError("A cohort is missing a prespecified biomarker coefficient")
    by = (
        nine.groupby("coefficient")
        .agg(
            truth=("true_value", "first"),
            estimate=("estimate", "mean"),
            bias=("bias", "mean"),
            mse=("squared_error", "mean"),
            coverage_probability=("covered", "mean"),
            empirical_sd=("estimate", "std"),
            average_se=("std_error", "mean"),
        )
        .reindex(TERMS)
    )
    by["relative_bias_pct"] = 100 * by.bias / by.truth
    by["empirical_sd_over_average_se"] = by.empirical_sd / by.average_se
    overall = pd.DataFrame(
        [
            dict(
                target_missing=metrics.target_missing.iloc[0],
                n_cohorts=len(metrics),
                n_imputations=TRAINING["m"],
                mean_absolute_bias=by.bias.abs().mean(),
                mean_absolute_relative_bias_pct=by.relative_bias_pct.abs().mean(),
                coefficient_mse=by.mse.mean(),
                coverage_probability=by.coverage_probability.mean(),
                empirical_sd_over_average_se=by.empirical_sd_over_average_se.mean(),
                missing_cell_rmse=metrics.imputation_rmse.mean(),
                trajectory_summary_rmse=metrics.trajectory_summary_rmse.mean(),
            )
        ]
    )
    return by, overall


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, choices=(500, 2000), default=500)
    parser.add_argument("--runs", type=int, required=True)
    parser.add_argument("--seed-start", type=int, default=1200000)
    parser.add_argument(
        "--missing-rate", type=float, choices=(0.2, 0.4, 0.6), required=True
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--draw-cache", type=Path, help="Replay existing raw_seed_<seed>.npz files"
    )
    args = parser.parse_args()
    if args.runs < 1 or args.seed_start < 0:
        parser.error("Specify a positive run count and nonnegative starting seed")
    torch.set_num_threads(1)
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    config = dict(
        estimator="direct_recurrent",
        scenario=SCENARIO,
        training=TRAINING,
        seed_start=args.seed_start,
        runs=args.runs,
        n=args.n,
        target_missing=args.missing_rate,
        draw_cache=str(args.draw_cache.resolve()) if args.draw_cache else None,
    )
    manifest = out / "config.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != config:
            parser.error("Output directory belongs to another run")
    elif any(out.iterdir()):
        parser.error(
            "Refusing to use a nonempty output directory without a matching config"
        )
    else:
        manifest.write_text(json.dumps(config, indent=2) + "\n")
    checkpoints = out / "seeds"
    checkpoints.mkdir(exist_ok=True)
    rows, metrics = [], []
    for seed in range(args.seed_start, args.seed_start + args.runs):
        path = checkpoints / f"{seed}.json"
        if path.exists():
            result = json.loads(path.read_text())
        else:
            result = evaluate_seed(seed, args.n, args.missing_rate, args.draw_cache)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(result, allow_nan=False) + "\n")
            tmp.replace(path)
        rows.extend(result["coefficients"])
        metrics.append(result["metrics"])
    coef, met = pd.DataFrame(rows), pd.DataFrame(metrics)
    by, overall = summarize(coef, met)
    coef.to_csv(out / "coefficient_by_run.csv", index=False)
    met.to_csv(out / "metrics_by_run.csv", index=False)
    by.to_csv(out / "nine_terms.csv")
    overall.to_csv(out / "summary.csv", index=False)
    print(overall.to_string(index=False))


if __name__ == "__main__":
    main()
