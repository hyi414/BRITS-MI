# Transient elastography masking study

Table 3 reports AST, ALT and platelet coefficients for F2 and F3–F4 relative to F0–F1. Figure 4 summarizes prediction, coefficient recovery and index-cell imputation accuracy. The study resampled measured laboratory histories and generated stages under a model with known coefficients. It used 500 cohorts at each of 20%, 40% and 60% masking.

[masking.py](masking.py) masks measured values, preserving the joint ordering of the two liver enzymes. [index_labs.py](index_labs.py) contains the conditional laboratory model, stage likelihood and imputation draws. Its inputs are masked histories, visit times and clinical covariates. The prediction function takes stage labels only for its training subjects.

[regression.py](regression.py) fits the multinomial logistic regression to each imputed dataset and pools the six laboratory coefficients. [table.py](table.py) builds the numerical table from the [aggregate results](../reproduction/data/). The complete-case analysis requires all three index laboratory values. Its stage prediction metrics refer to complete evaluation subjects; it has no index-cell imputation error.

Participant records are restricted. To reproduce the published displays without those records, run `python reproduction/run.py` from the repository root.
