# Simulations

| Study | Fit | Summaries |
| --- | --- | --- |
| [Clinical association](clinical/README.md) | `python simulation/run_simulation.py --output build/clinical --execute` | Nine biomarker coefficients, interval coverage and imputation errors |
| [Clinical + image prediction](image/README.md) | `python simulation/image/run.py --help` | Stage probabilities, macro AUROC, macro AUPRC, log loss and trajectory-summary error |

Clinical settings use matched seeds across methods and masking percentages. The image classifiers use the same stratified training and test split for each seed. R is required to refit the package comparators: the analyses used mice 3.18.0 and missForest 1.5.
