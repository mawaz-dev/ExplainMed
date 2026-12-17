# Baseline training and evaluation

The model uses only the four fictional numerical signals; record
identifiers, cohorts and target are not features. It uses verified
seeded dataset inputs rather than arbitrary clinic records. The
split is stratified by the artificial binary target with a fixed
25% test fraction and a non-negative 32-bit split seed. Scaling
(mean and population standard deviation) and logistic coefficients
are fitted only on the training partition.

Train the documented example:

```sh
python -m explainmed generate --seed 2026 --rows 1000 --output artifacts/train-data
python -m explainmed train artifacts/train-data --split-seed 2026 --output artifacts/baseline
```

For each feature x, the model uses standardization (x - mean)/scale.
It calculates a linear logit b + sum(w_i * standardized_i), and a
sigmoid to obtain its fictional flag score. The constant baseline
predicts the observed training flag fraction (0.464) on every row.
The fixed classification threshold is 0.5; it is a toy benchmark
choice, not a clinical decision threshold.

## Actual seeded results

750 training rows and 250 test rows; 116 held-out positives and 134
held-out negatives.

| Held-out metric | Logistic regression | Constant prevalence |
|---|---:|---:|
| Accuracy | 0.764 | 0.536 |
| Balanced accuracy | 0.765 | 0.500 |
| F1 | 0.753 | 0.000 |
| ROC AUC | 0.863 | 0.500 |
| Brier loss (lower is better) | 0.150 | 0.249 |
| Log loss (lower is better) | 0.464 | 0.691 |

The logistic confusion matrix (TN, FP, FN, TP) is (101, 33, 26, 90).
Constant prevalence predicts no flags at the arbitrary threshold of
0.5. ROC AUC measures ranking rather than thresholded accuracy, while
Brier/log loss measure errors in probabilities for the simulated target.
Undefined precision or recall is reported as zero by the metric
implementation. The actual report contains unrounded numeric metrics,
complete train and test record IDs and dataset fingerprint.

[Measured evaluation plot](media/baseline-evaluation.png) ·
[Raw metrics](media/baseline-evaluation.json) ·
[Held-out predictions](media/baseline-predictions.csv) ·
[Portable model](media/baseline-model.json).

The model JSON stores feature order, scaling statistics, four
coefficients, intercept and provenance (not an executable pickle).
The portable score is checked against scikit-learn probabilities
during training. Versioned dependencies and fixed seeds reproduce
the experiment, but floating-point coefficients may differ minimally
by platform.

One fixed split is not cross-validation or external validation. Test
metrics can vary with sample/seed, and the real generator includes an
interaction that the linear baseline does not model. No conclusions
about actual patients or disease prediction can be drawn.
