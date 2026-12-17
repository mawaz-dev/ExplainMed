# Comparative algorithm evaluation

The outer split matches Patch 02. All four estimators use the exact
same training-only stratified, shuffled folds. Each transform is fit
on the fold-fit portion only. The fixed models are a prior-probability
dummy, standardized logistic regression, degree-two polynomial
features with scaling and logistic regression, and a 100-tree random
forest with minimum leaf size 5. The four synthetic numeric features
are the only inputs. IDs, target, and cohort are not predictive inputs.

Every training record receives one out-of-fold score per algorithm.
The export includes membership IDs, metrics for each fold, pooled
metrics, and all out-of-fold predictions. Fold sample standard
deviation describes variation, not a confidence interval because
fold fits overlap. Pooled metrics may differ from fold means. These
prespecified candidates have not been tuned or compared on test data;
the original held-out quarter is kept out of this comparison.
No medical inference is supported.
