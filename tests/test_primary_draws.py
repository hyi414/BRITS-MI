import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "simulation/clinical" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_draw_contract():
    run = module("run_direct")
    observed = np.array([[[True, False]]])
    truth = np.array([[[2.0, 3.0]]])
    draws = np.stack([truth.copy() for _ in range(50)])
    data = {"observed": observed, "trajectory": truth}
    with pytest.raises(ValueError, match="constant"):
        run.validate_draws(draws, data)
    draws[:, ~observed] = np.arange(50)[:, None]
    run.validate_draws(draws, data)
    draws[3, observed] = 0
    with pytest.raises(ValueError, match="observed"):
        run.validate_draws(draws, data)


def test_nine_term_reporting_contract():
    run = module("run_direct")
    rows = [dict(seed=seed, coefficient=t, true_value=1., estimate=1.+sign,
                 bias=sign, squared_error=1., covered=1, std_error=1.)
            for seed, sign in [(1, 1.), (2, -1.)] for t in run.TERMS]
    rows.append(dict(rows[0], coefficient="male", bias=99., squared_error=9801.))
    met = pd.DataFrame(dict(target_missing=[.2,.2], imputation_rmse=[1.,2.],
                            trajectory_summary_rmse=[2.,3.]))
    by, summary = run.summarize(pd.DataFrame(rows), met)
    assert len(by)==9
    assert summary.mean_absolute_bias.item()==0.
    assert summary.coefficient_mse.item()==1.
    assert summary.missing_cell_rmse.item()==1.5


def test_primary_release_displays(tmp_path):
    spec = importlib.util.spec_from_file_location("clinical_summary", ROOT / "reproduction/clinical.py")
    analysis = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(analysis)
    terms, overall = analysis.rebuild(ROOT / "reproduction/data")
    module("render_primary").render(terms, overall, tmp_path)
    table = pd.read_csv(tmp_path / "table2.csv", keep_default_na=False)
    assert len(table)==50
    slope = table[(table.Method=="BRITS-MI") & (table["Biomarker term"]=="AST slope")]
    assert slope["60%"].item()=="-35.7 (0.915)"
    cc = table[(table.Method=="Complete case") & (table["Biomarker term"]=="AST slope")]
    assert cc.loc[:,["20%","40%","60%"]].iloc[0].tolist()==["-12.0 (0.944)","NE","NE"]


@pytest.mark.parametrize("seed,rate,n,reason", [
    (1200001, .20, 119, None), (1200000, .20, 112, "separation"),
    (1200001, .40, 28, "one outcome category"), (1200001, .60, 3, "fewer subjects than parameters"),
])
def test_strict_complete_case(seed, rate, n, reason):
    base = module("scripts/fit_baselines")
    data = base.association.generate_locked_dataset(seed, base.SCENARIO, 500, rate)
    # The complete-case fit does not need the unmasked trajectory.
    del data["trajectory"]
    rows, metric = base.fit_complete_cases(data, seed, rate)
    assert metric["coefficient_n_used"] == n and metric.get("failure") == reason
    assert len(rows) == (13 if reason is None else 0)
    assert np.isnan(metric["imputation_rmse"])
