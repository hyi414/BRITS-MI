# Inputs for the manuscript displays

| File | Unit | Use |
| --- | --- | --- |
| clinical_coefficients.csv.gz | Synthetic cohort, method, missing percentage and coefficient | Figure 2 and Table 2: estimates, standard errors, true coefficients and interval coverage |
| clinical_accuracy.csv.gz | Synthetic cohort, method and missing percentage | Cell and trajectory-summary RMSE |
| fusion_metrics.csv | Synthetic cohort and method | Mean discrimination, Monte Carlo intervals, multiclass log loss and trajectory-summary error |
| fusion_predictions.csv | Synthetic test prediction and method, seed 975102 | Three class probabilities and generated stage for the ROC and precision–recall curves |
| te.csv | Method, masking percentage and metric | Figure 4 and Table 3: point estimates, interval limits and fit counts |
| te_terms.csv | Method, masking percentage, stage contrast and laboratory coefficient | Table 3: reference values, estimates, relative bias and coverage probability |

The clinical bootstrap resamples whole cohorts. Fibrosis stage probabilities are ordered F0–F1, F2, F3–F4. The elastography files contain summaries across cohorts.
