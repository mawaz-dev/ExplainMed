# Exact local model explanation

For standardized logistic regression, the chosen reference is each
feature's **training mean**. This is a mathematical reference profile;
it may not correspond to a real or even an observed fictional record.
Its logit is the intercept b and its score is sigmoid(b), not the
overall mean score on the training data.

For each signal x_i, fitted training mean m_i, positive scale s_i and
coefficient w_i, the signed contribution in log-odds units is

```text
c_i = w_i * (x_i - m_i) / s_i
logit(x) = b + sum(c_i)
score(x) = sigmoid(logit(x))
```

A positive term increases the logit relative to that reference
(with all other contributions fixed); a negative term decreases it.
Probability differences are nonlinear and cannot be added directly.
These are exact linear-model contributions, not SHAP estimates,
causal effects, diagnoses or recommendations. The order of progressive
display only changes intermediate scores, not the final logit.

## Reproduce the explanation

```sh
python -m explainmed generate --seed 2026 --rows 1000 --output artifacts/train-data
python -m explainmed train artifacts/train-data --split-seed 2026 --output artifacts/baseline
python -m explainmed explain artifacts/train-data artifacts/baseline/model.json --record-id SYN-000010 --output artifacts/explanation
python -m explainmed audit-explanation artifacts/train-data artifacts/baseline/model.json artifacts/explanation/explanation.json
```

The explainer checks that the model's declared dataset fingerprint
matches the regenerated seeded data and reconstructs the same
stratified held-out partition. IDs outside that partition are rejected.
It checks the reconstruction against the portable model to tolerance
1e-12 and records absolute errors. The report also contains the SHA-256
of the exact model JSON; the audit independently recomputes it and the
explanation to detect modifications. A hash is not a digital signature
or proof that a maliciously altered coefficient model trained on the
declared data. This is a research artifact integrity check.

## Actual illustrative example

SYN-000010 is the first held-out example (in record-ID order) with
both positive and negative contributions. It illustrates the two
directions rather than estimating any new performance metric.

| Fictional feature | Signed logit contribution |
|---|---:|
| signal_a | -2.090779 |
| signal_b | +1.000954 |
| signal_c | -0.814986 |
| history_index | -0.621973 |

Reference logit -0.227322 (score 0.443413); final logit -2.754105
(score 0.059855). The model and reconstruction differ by about
4.44e-16 in logit and 2.78e-17 in score, within floating-point rounding.
The example does not represent a health risk.

![Measured signed contributions from the actual code](media/local-explanation.png)

[Actual generated calculation animation, 6.25 seconds (MP4)](media/local-explanation.mp4).
The five GIF frames reveal the reference and four contributions in
order, displaying the running score computed from the actual model.
This is generated output, not simulated footage of a user interface.
For a real browser walkthrough, see the later dashboard milestone.

[Exact JSON](media/local-explanation.json) · [Per-feature CSV](media/local-contributions.csv)

To encode the generated GIF as H.264 MP4 with FFmpeg:

```sh
ffmpeg -i artifacts/explanation/explanation.gif -vf "fps=12,format=yuv420p" -movflags +faststart artifacts/explanation/explanation.mp4
```

To audit the committed demonstration using the exact committed model:

```sh
python -m explainmed audit-explanation artifacts/train-data docs/media/baseline-model.json docs/media/local-explanation.json
```

The explanation is faithful to the fitted **linear** classifier,
not to the synthetic label generator, which has an interaction and
stochastic targets. It provides neither uncertainty intervals nor
evidence of real-world applicability.
