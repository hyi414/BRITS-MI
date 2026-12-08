"""Tabulate laboratory coefficient recovery and fibrosis stage prediction."""

import pandas as pd


def build_table(terms_path, summary_path):
    terms = (
        pd.read_csv(terms_path)
        .set_index(["contrast", "lab", "rate", "method"])
        .sort_index()
    )
    overall = (
        pd.read_csv(summary_path).set_index(["metric", "pct", "method"]).sort_index()
    )
    methods = ["BRITS-MI", "MICE-PMM", "missForest", "Complete case"]
    rows = []
    for contrast in ["F2 vs F0-F1", "F3-F4 vs F0-F1"]:
        for lab in ["AST", "ALT", "Platelet"]:
            for rate in (20, 40, 60):
                block = terms.loc[(contrast, lab, rate), :].reindex(methods)
                label = f"{lab} ({block.reference.iloc[0]:.3f})"
                values = [
                    f"{v.relative_bias:.1f} ({v.coverage_probability:.3f})"
                    for v in block.itertuples()
                ]
                rows.append([contrast, label, rate, *values])
    for metric, label in [
        ("auroc", "Macro AUROC"),
        ("auprc", "Macro AUPRC"),
        ("coefficient_mse", "Coefficient MSE"),
        ("nrmse", "Index-cell NRMSE"),
    ]:
        for rate in (20, 40, 60):
            series = overall.loc[(metric, rate), "mean"].reindex(methods)
            rows.append(
                [
                    "Summary",
                    label,
                    rate,
                    *["NA" if pd.isna(v) else f"{v:.3f}" for v in series],
                ]
            )
    return pd.DataFrame(
        rows, columns=["Stage contrast", "Measure", "Masking percentage", *methods]
    )
