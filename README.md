# BRITS-MI

BRITS-MI imputes irregular longitudinal biomarker measurements for regression and fibrosis stage classification. This repository contains the Python package, the clinical and ultrasound simulations, and the code for the manuscript's numerical results.

## Install

```sh
git clone https://github.com/hyi414/BRITS-MI.git
cd BRITS-MI
python -m pip install -e .
```

## Use the package

| Analysis | Inputs | Functions and outputs |
| --- | --- | --- |
| Clinical regression | Biomarker histories, observation masks, visit times, covariates and the observed outcome | `RecurrentBRITSMI.fit` trains the imputer; `sample(M)` returns M imputed histories. `pool_designs` gives the pooled regression coefficients, standard errors and intervals. |
| Clinical + image prediction | Biomarker histories, masks, visit times, covariates and ultrasound images; fibrosis stage for training | `BRITSMIImage.fit` fits the cell regressions and classifier. `complete` returns the imputed biomarker array; `predict_proba` returns the three stage probabilities. |

See the [clinical example](examples/clinical.py) and [image example](examples/image.py) for the array inputs. The study-specific fitting scripts are in [simulation](simulation/README.md).

## Reproduce the manuscript

```sh
python reproduction/run.py --output build/manuscript
```

| Manuscript analysis | Output | Source |
| --- | --- | --- |
| Clinical simulation | Figure 2; Table 2 | [Clinical fits and coefficient estimates](simulation/clinical/README.md) |
| Clinical + image simulation | Figure 3, including ROC and precision–recall curves | [Matched synthetic cohorts and stage predictions](simulation/image/README.md) |
| Transient elastography masking study | Figure 4; Table 3 | [Masking analysis](validation/README.md) |

The command writes three PDFs and two CSV tables from the saved estimates. The image curves are recalculated from synthetic test-set probabilities. Participant records are not distributed.

## Tests

```sh
python -m pip install -e '.[dev]'
python -m pytest
```
