# Clinical + image simulation

Each synthetic cohort contains 500 subjects, irregular laboratory histories and one simulated ultrasound image per subject. Fibrosis stage has three categories: F0–F1, F2 and F3–F4. The classifiers combine 34 trajectory features with 17 ultrasound descriptors. Each seed fixes the cohort and its stratified 75:25 training/test split.

[run.py](run.py) fits the methods in Figure 3. The proposed image specification uses cell-specific extremely randomized trees with image descriptors and estimated stage probabilities. Native missForest uses the measured laboratory histories, visit schedule, clinical covariates and the same 17 image descriptors.

```sh
python simulation/image/run.py --runs 1 --methods "Full-data fusion" "Image only" "Mean imputation" missForest --output build/image
```

For a new BRITS-MI fit, select `--methods BRITS-MI` and supply `--prototype-alpha` (0–1), the weight on the stage-specific laboratory means. The original fit did not record this weight. Rebuild the reported comparison using [the saved metrics and predictions](../../reproduction/data/): means and intervals use seeds 975000–975499, and the curves use seed 975102.
