# ExplainMed — Reproducible synthetic research report

**Fictional data only. No patient data, diagnosis or healthcare recommendations.**

Run: `run-666837461aa0f8663d444446f6ddf1b101094a6c02342c28dfd42d73bb2c3e3b`
Dataset SHA-256: `03ad4a318088c3c4949f7037d4471e3de8fa633c55cd0458250d6ee6bad5df85`
Dataset seed: 2026; split seed: 2026; noise seed: 123.
Verified 22 artifacts; exactly replayed 14 structured outputs.
Training rows: 750; held-out rows: 250; fixed threshold: 0.5.

## Held-out evaluation

| Model | Accuracy | ROC AUC | Brier |
|---|---:|---:|---:|
| logistic | 0.7640 | 0.8635 | 0.1499 |
| prevalence_baseline | 0.5360 | 0.5000 | 0.2487 |

10-bin expected calibration error: 0.0656. Brier is lower-is-better.

## Training-only cross-validation

| Model | Mean fold AUC | Fold sample SD | OOF AUC |
|---|---:|---:|---:|
| logistic | 0.8685 | 0.0444 | 0.8675 |
| prevalence | 0.5000 | 0.0000 | 0.4968 |
| quadratic_logistic | 0.8688 | 0.0383 | 0.8673 |
| random_forest | 0.8551 | 0.0398 | 0.8548 |

No held-out model selection. Fold SD is descriptive, not a confidence interval.

## Fictional cohorts

| Cohort | Rows | Accuracy | Wilson 95% interval |
|---|---:|---:|---|
| alpha | 128 | 0.7500 | 0.6684–0.8170 |
| beta | 122 | 0.7787 | 0.6972–0.8432 |

## Frozen-model measurement perturbations

| Scenario | AUC | AUC change | Flag flip fraction |
|---|---:|---:|---:|
| attenuate_b | 0.8580 | -0.0055 | 0.0880 |
| bounded_noise | 0.8315 | -0.0320 | 0.1360 |
| offset_a | 0.8635 | +0.0000 | 0.2000 |
| unchanged | 0.8635 | +0.0000 | 0.0000 |
| zero_history | 0.8575 | -0.0060 | 0.0920 |

## Exact local explanation

Record SYN-000010: model score 0.0599; reconstructed score absolute error 2.78e-17.
Constrained model witness: found; target score 0.5500; candidate score 0.5500.

## Limitations

These estimates describe a single seeded fictional simulation, not independent clinical evidence. Cohorts are artificial groups; perturbations and local witnesses are mathematical operations, not causal effects or interventions. Exact replay is required in a matching environment; graphical binaries are integrity-checked, not byte-replayed.
