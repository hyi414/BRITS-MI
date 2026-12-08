import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_matched_image_scores_and_curves():
    data = load("reproduction/figures").fusion_data()
    assert len(data) == 5
    assert np.isclose(data["BRITS-MI"]["mean_auc"][0], 0.790, atol=0.0005)
    assert np.isclose(data["missForest"]["mean_auc"][0], 0.783, atol=0.0005)
    for method in data.values():
        assert np.shape(method["curves"]) == (2, 301)
        assert method["auroc_ci"][0] < method["mean_auc"][0] < method["auroc_ci"][1]


def test_stage_table():
    data = ROOT / "reproduction/data"
    table = load("validation/table").build_table(data / "te_terms.csv", data / "te.csv")
    assert len(table) == 30
    row = table[
        (table.Measure == "Macro AUROC") & (table["Masking percentage"] == 60)
    ].iloc[0]
    assert row["BRITS-MI"] == "0.749" and row["MICE-PMM"] == "0.723"


def test_lab_mask_and_conditional_draws():
    rng = np.random.default_rng(24)
    x = rng.normal(size=(400, 6, 3))
    s = rng.integers(0, 2, size=(400, 6))
    time = np.tile(np.arange(6), (400, 1))
    x[:40, 1, 0] = np.nan
    masking = load("validation/masking")
    hidden = masking.mask_laboratories(x, time, s, 200, 74, 40)
    assert hidden.any() and np.isfinite(x[hidden]).all()
    np.testing.assert_array_equal(
        hidden, masking.mask_laboratories(x, time, s, 200, 74, 40)
    )
    labs = load("validation/index_labs")
    index = np.where(hidden[:200, -1], np.nan, x[:200, -1])
    design = np.column_stack((np.ones(200), rng.normal(size=200), np.isfinite(index)))
    b, cov, _ = labs.fit_labs(index, design, np.ones(200))
    draws = labs.propose(index, design, b, cov, 64, 75)
    for j in range(3):
        ok = np.isfinite(index[:, j])
        np.testing.assert_allclose(
            draws[ok, :, j], np.repeat(index[ok, j, None], 64, axis=1)
        )
        assert np.mean(draws[~ok, :, j].var(axis=1)) > 0
    assert np.isfinite(draws).all()


def test_stage_effects_pooling():
    rng = np.random.default_rng(102)
    labs = rng.normal(size=(300, 3))
    static = rng.normal(size=(300, 6))
    labels = rng.integers(0, 3, 300)
    table = load("validation/regression").pool_stage_effects(
        labels, static, [labs, labs + rng.normal(0, 0.05, labs.shape)]
    )
    assert len(table) == 6
    np.testing.assert_allclose(table.se**2, table.within + 1.5 * table.between)
