# Fictional cohort uncertainty

The analysis regenerates the same training-only logistic model and
held-out partition used in the baseline. Alpha and beta are artificial
generator categories, not age, ethnicity, gender, or real-world cohorts.
All rates use the original 0.5 threshold. Accuracy divides correct
predictions by group rows, recall divides true positives by actual
positives, false-positive rate divides false positives by actual
negatives, and precision divides true positives by predicted positives.
Observed and predicted flag rates use all group rows.

Rates use two-sided 95% Wilson score intervals (z = 1.95996). Both
estimates and interval bounds are null when a group has fewer than 30
rows or its metric denominator is less than 20. Raw counts remain
available for audit because the dataset is synthetic. Brier loss is
reported descriptively if a group has at least 30 rows, with no interval.

These are marginal descriptive intervals conditional on this fitted
model and split, not simultaneous confidence bounds, tests of group
differences, fairness certification, or estimates of clinical accuracy.
They do not account for model training variability. Comparing overlapping
intervals is not a significance test. No patient data is used.
