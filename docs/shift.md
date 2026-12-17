# Controlled measurement-shift stress test

Fit the original standardized logistic classifier only on the original
75% training split. Do not refit or choose thresholds using the held-out
records. Evaluate the same remaining rows, same original labels and same
threshold (0.5) under five prespecified observations:

- Unchanged control: exact original baseline.
- Add 1 to signal_a.
- Multiply signal_b by 0.4.
- Replace history_index with zero (a deliberate measurement failure).
- Add uniform [-0.75, 0.75] independent noise per feature using seed 123.

Clamp transformed values to the scorer's fictional [-5,5] input domain,
and count clipped values. Export paired score rows and aggregate metrics,
changes in feature means, score deviations, threshold flip rates and
performance deltas from the unchanged control. All scenarios retain the
same row IDs and labels, so the results compare paired perturbations.
These experiments measure sensitivity to corrupted observed signals,
not true changes in the stochastic target-generating equation, clinical
performance or generalization to a real population. No causal inference
or medical action is supported.
