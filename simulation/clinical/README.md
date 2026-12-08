# Clinical association simulation

Figure 2 and Table 2 use 200 cohorts of 500 subjects (seeds 1200000–1200199), at 20%, 40% and 60% target missingness. Each cohort contains irregularly spaced AST, ALT and platelet measurements. A logistic regression relates the outcome to biomarker levels, slopes, interactions and clinical covariates. The table reports the nine biomarker coefficients; the figure summarizes their recovery across cohorts.

```sh
python simulation/run_simulation.py --output build/clinical --execute
python reproduction/run.py --clinical-fits build/clinical --output build/refitted
```

Omit `--execute` to print the commands, or use `--runs 1 --workers 1` for a single cohort per masking percentage. `--methods` accepts `brits`, `mice`, `missforest` and `baselines`. The baselines include mean imputation, full data and complete cases.

The BRITS-MI analysis uses 50 direct imputation draws per cohort. [run_direct.py](run_direct.py) fits the recurrent imputer, refits the outcome regression in each dataset, and writes coefficients, standard errors, coverage indicators and imputation errors by seed. The [cohort estimates](../../reproduction/data/) are the inputs to Figure 2 and Table 2. Complete-case entries marked NE have no estimable regression.
