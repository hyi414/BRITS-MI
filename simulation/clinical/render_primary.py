"""Rebuild the manuscript's primary clinical displays from aggregate synthetic results."""

import pandas as pd

METHODS = {
    "BRITS-MI": ("o", "#008C86"),
    "MICE": ("s", "#7451B9"),
    "missForest": ("D", "#E07A32"),
    "Mean imputation": ("^", "#7B8790"),
    "Complete case": ("X", "#324C66"),
}
TERMS = {
    "late_ast": "AST late level",
    "late_alt": "ALT late level",
    "late_platelet": "Platelet late level",
    "slope_ast": "AST slope",
    "slope_alt": "ALT slope",
    "slope_platelet": "Platelet slope",
    "late_ast_x_diabetes": "AST level × diabetes",
    "slope_ast_x_diabetes": "AST slope × diabetes",
    "slope_platelet_x_htn": "Platelet slope × hypertension",
}


def render(terms, overall, output):
    output.mkdir(parents=True, exist_ok=True)
    table = []
    for term, name in TERMS.items():
        for method in METHODS:
            row = {"Biomarker term": name, "Method": method}
            for pct in [20, 40, 60]:
                q = terms[
                    (terms.term == term)
                    & (terms.method == method)
                    & (terms.missing_percentage == pct)
                ]
                row[f"{pct}%"] = (
                    "NE"
                    if q.empty
                    else f"{q.relative_bias.item():.1f} ({q.coverage.item():.3f})"
                )
            table.append(row)
    for method in METHODS:
        row = {"Biomarker term": "Missing-cell RMSE", "Method": method}
        for pct in [20, 40, 60]:
            q = overall[
                (overall.metric == "cell_error")
                & (overall.method == method)
                & (overall.missing_percentage == pct)
            ]
            row[f"{pct}%"] = "NA" if q.empty else f"{q['mean'].item():.3f}"
        table.append(row)
    pd.DataFrame(table).to_csv(output / "table2.csv", index=False)
