#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import scenarios as harder  # noqa: E402


run_large = harder.run_large
sim = run_large.sim
dgp1 = run_large.dgp1
hist_sim = run_large.hist_sim
TRUE_BETA = run_large.TRUE_BETA
COEFFICIENT_LABELS = run_large.COEFFICIENT_LABELS
SCENARIOS = harder.HARDER_SCENARIOS

TARGET_COLUMNS = [
    "ast_v4",
    "alt_v4",
    "platelet_v4",
    "ast_v5",
    "alt_v5",
    "platelet_v5",
    "ast_v6",
    "alt_v6",
    "platelet_v6",
]


def generate_locked_dataset(
    seed: int, scenario: str, n: int, target_missing: float
) -> dict:
    rng = np.random.default_rng(seed)
    diabetes = rng.binomial(1, 0.36, size=n).astype(float)
    hypertension = rng.binomial(
        1,
        sim._sigmoid(-0.20 + 1.05 * diabetes),
        size=n,
    ).astype(float)
    male = rng.binomial(1, 0.46, size=n).astype(float)
    trajectory, time, latent = sim._simulate_irregular_trajectory(
        rng,
        diabetes,
        hypertension,
        male,
        scenario,
    )
    true_features = dgp1._trajectory_features(trajectory, time)
    true_design = dgp1._design(true_features, diabetes, hypertension, male)
    eta = -0.84 + sum(
        TRUE_BETA[name] * true_design[name].to_numpy() for name in TRUE_BETA
    )
    outcome = rng.binomial(1, sim._sigmoid(eta)).astype(int)
    observed = sim._make_missingness_targeted(
        trajectory,
        outcome,
        diabetes,
        hypertension,
        latent,
        time,
        rng,
        target_missing,
        scenario,
    )
    trajectory_obs = np.where(observed, trajectory, np.nan)
    base = dgp1._build_base_frame(
        trajectory_obs,
        observed,
        diabetes,
        hypertension,
        male,
        time,
    )
    late_observed = hist_sim._cell_frame(trajectory_obs)
    return {
        "diabetes": diabetes,
        "hypertension": hypertension,
        "male": male,
        "trajectory": trajectory,
        "time": time,
        "outcome": outcome,
        "observed": observed,
        "trajectory_obs": trajectory_obs,
        "true_features": true_features,
        "base": base,
        "late_observed": late_observed,
    }
