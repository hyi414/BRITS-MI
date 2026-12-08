"""Fit the clinical and ultrasound classifiers on matched synthetic cohorts."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from brits_mi import RecurrentBRITSMI
from brits_mi import _image_reference as fusion
from brits_mi.comparators import r_impute
from longitudinal_sim.baselines import mean_impute
from longitudinal_sim.config import ExperimentConfig
from longitudinal_sim.data import generate_dataset

METHODS = (
    "BRITS-MI",
    "missForest",
    "Mean imputation",
    "Full-data fusion",
    "Image only",
)


def run_cohort(seed, methods, alpha=None):
    if "BRITS-MI" in methods and (alpha is None or not 0 <= alpha <= 1):
        raise ValueError("Supply --prototype-alpha in [0, 1] to refit BRITS-MI.")
    d = generate_dataset(
        ExperimentConfig(
            n_subjects=500,
            seed=seed,
            mask_rate=0.5,
            dgp_profile="paper_britsadv_img065_altus",
            info_profile="balanced",
            n_classes=3,
            image_size=24,
        )
    )
    train, test = train_test_split(
        np.arange(500), test_size=0.25, random_state=seed + 101, stratify=d.labels
    )
    image = fusion.image_features(d.image)
    head = argparse.Namespace(
        downstream_classifier="extra_trees",
        brits_downstream_classifier="same",
        include_image_probs_in_fusion=False,
    )
    for method in methods:
        if method == "Full-data fusion":
            values = d.y_true
        elif method == "Image only":
            values = None
        elif method == "Mean imputation":
            values = mean_impute(d, train)
        elif method == "BRITS-MI":
            p = fusion._classifier_probs(
                image[train],
                d.labels[train],
                image,
                classifier="logistic",
                random_state=seed + 7,
            )
            values = fusion._supervised_cell_impute(
                d,
                train,
                image,
                p,
                seed + 23,
                prototype_alpha=alpha,
                prototype_power=1.0,
            )
        elif method == "missForest":
            mask = d.mask.astype(bool)
            visit = np.arange(mask.shape[1])[None, :] < d.lengths[:, None]
            x = np.where(visit[:, :, None], np.where(mask, d.y_obs, np.nan), 0.0)
            times, lengths = RecurrentBRITSMI._padded_times(d.times, x.shape, d.lengths)
            static = np.column_stack(
                [d.static, d.x.reshape(len(x), -1), d.x_mask.reshape(len(x), -1)]
            )
            draws, metadata = r_impute(
                x,
                mask,
                times,
                static,
                method="missforest",
                m=1,
                seed=seed + 73001,
                context=image,
                lengths=lengths,
            )
            if str(metadata["version"]) != "1.5":
                raise RuntimeError("Figure 3 uses missForest 1.5.")
            values = draws[0]
        else:
            raise ValueError(f"Unknown method: {method}")
        scores = fusion._evaluate_method(
            d, values, image, None, train, test, method, head
        )
        yield {"seed": seed, "method": method, **scores}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-seed", type=int, default=975000)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=list(METHODS))
    parser.add_argument("--prototype-alpha", type=float)
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    if a.runs < 1:
        parser.error("--runs must be positive")
    if "BRITS-MI" in a.methods and (
        a.prototype_alpha is None or not 0 <= a.prototype_alpha <= 1
    ):
        parser.error("Supply --prototype-alpha in [0, 1] to refit BRITS-MI.")
    a.output.mkdir(parents=True, exist_ok=True)
    for seed in range(a.first_seed, a.first_seed + a.runs):
        with (a.output / f"{seed}.csv").open("x") as handle:
            pd.DataFrame(run_cohort(seed, a.methods, a.prototype_alpha)).to_csv(
                handle, index=False
            )


if __name__ == "__main__":
    main()
