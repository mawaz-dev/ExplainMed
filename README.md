# ExplainMed

Explainable machine learning FYP portfolio research.
ExplainMed investigates an artificial review flag on fictional
clinical-workflow signals. It is a software and ML research exercise,
not a disease classifier or clinical decision system. No patient data,
real measurements, healthcare thresholds or medical recommendations are used.

## Requirements and setup

Python 3.12 and Git. From the source directory:

```sh
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell instead: .venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

## Patch 01 — Validated synthetic data and provenance

```sh
python -m explainmed generate --seed 42 --rows 1000 --output artifacts/dataset
python -m explainmed inspect artifacts/dataset/records.csv
python -m explainmed verify artifacts/dataset
python -m explainmed verify data/example
```

Choose a new destination for each export. The generator writes a CSV
and JSON manifest; inspect validates the schema and summarizes
fictional cohorts, and verify regenerates the dataset with the same
seed and checks exact content and SHA-256 provenance.

The committed [120-row sample](data/example/records.csv) is generated
with seed 42. Its [manifest](data/example/dataset.json) reports 61
positive synthetic review flags (50.83%). This is a property of the
simulation, not a healthcare prevalence estimate.

See the [data dictionary and generative process](docs/dataset.md),
[architecture](docs/architecture.md), [roadmap](docs/roadmap.md) and
[progress](docs/portfolio-progress.md).

## Scope and limitations

All inputs are dimensionless fictional signals. Cohorts are random,
artificial categories; they are not demographic attributes. Outcomes
are probabilistic outputs of a known simulated equation, not clinical
labels. Never interpret values as patient-specific risks, diagnoses
or recommended actions. Future models will be evaluated exclusively
on this synthetic setting and cannot establish medical performance.

## Patch 02 — Leakage-safe baseline classifier

Install the updated pinned requirements, then run on a fresh output path:

```sh
python -m pip install -r requirements-dev.txt
python -m explainmed generate --seed 2026 --rows 1000 --output artifacts/train-data
python -m explainmed train artifacts/train-data --split-seed 2026 --output artifacts/baseline
```

The CLI verifies the dataset's synthetic provenance, creates a
stratified 75/25 train/test split, trains a standardized logistic
regression model using training rows only, and compares against a
constant training-prevalence baseline on the same held-out records.
It exports portable model JSON, metrics and held-out predictions.

![Actual measured comparison of logistic regression and prevalence baseline on the synthetic test split](docs/media/baseline-evaluation.png)

[Evaluation report](docs/media/baseline-evaluation.json) ·
[Held-out predictions](docs/media/baseline-predictions.csv) ·
[Portable coefficient model](docs/media/baseline-model.json) ·
[Training methodology](docs/baseline.md).

The example achieved 76.4% held-out classification accuracy and 0.863
ROC AUC for the **fictional** flag in this seeded experiment only.

## Patch 03 — Exact local model explanations

After generating the seed-2026 dataset and training in Patch 02:

```sh
python -m explainmed explain artifacts/train-data artifacts/baseline/model.json --record-id SYN-000010 --output artifacts/explanation
python -m explainmed audit-explanation artifacts/train-data artifacts/baseline/model.json artifacts/explanation/explanation.json
```

The explainer reconstructs the held-out partition, verifies model and
dataset provenance, and decomposes the predicted logit into signed
feature contributions relative to the training-mean profile. It
checks that the sum reconstructs the full portable model's score.
The audit regenerates the explanation from the model and exact dataset.

![Actual explanation of a fictional held-out record, showing signed log-odds contributions and reconstructed score](docs/media/local-explanation.png)

[Animated explanation of the actual model calculation (MP4)](docs/media/local-explanation.mp4) ·
[Explanation JSON](docs/media/local-explanation.json) ·
[Contribution CSV](docs/media/local-contributions.csv) ·
[Explanation mathematics and reproduction guide](docs/explanation.md).

The animation is an export of the running explanation renderer,
not a recording of a clinical application. Contributions describe
model arithmetic, not causal effects or medical recommendations.

## Patch 04 — Threshold and calibration analysis

```sh
python -m explainmed calibrate artifacts/train-data --output artifacts/calibration
```

The verified dataset is split and baseline refitted identically. Nine
predeclared thresholds and ten reliability bins describe the held-out
scores without selecting a threshold using test labels. Empty bins and
undefined ratios are represented as JSON null.

![Reliability and threshold curves from the seeded experiment](docs/media/calibration.png)

[Measured report](docs/media/calibration.json) · [Methodology](docs/calibration.md).

## Patch 05 — Comparative cross-validation

```sh
python -m explainmed compare artifacts/train-data --folds 5 --output artifacts/comparison
```

The original held-out quarter is excluded. Identical stratified folds
compare prevalence, linear and quadratic logistic regression, and
random forest. Each estimator is fitted anew inside the fold; pooled
out-of-fold metrics and fold-level means and sample standard deviations
are exported without claiming that the latter are confidence intervals.

![Measured training-only comparison](docs/media/comparison.png)

[Measured summary](docs/media/comparison-summary.json) ·
[Methodology](docs/comparison.md).

## Patch 06 — Cohort evaluation and uncertainty

```sh
python -m explainmed cohorts artifacts/train-data --output artifacts/cohorts
```

At the original fixed 0.5 threshold, evaluate fictional cohorts alpha
and beta on the reconstructed held-out partition. Rate estimates have
95% Wilson intervals; small groups and small denominators are explicitly
suppressed rather than misleadingly reported as zero. Counts are retained
for audit. Artificial cohorts are not demographic or protected groups.

![Measured fictional cohort rates and intervals](docs/media/cohorts.png)

[Measured cohort report](docs/media/cohorts.json) ·
[Methodology and limitations](docs/cohorts.md).

## Patch 07 — Controlled measurement-shift experiments

```sh
python -m explainmed shift artifacts/train-data --output artifacts/shift
```

Five paired scenarios (including unchanged) stress the same frozen model
on its held-out fictional records. Original labels are held fixed; each
scenario reports performance, metric deltas, score changes and flag flips.
The unchanged scenario must exactly reproduce the original baseline.

![Actual paired measurement stress test](docs/media/shift.png)

[Measured report](docs/media/shift.json) · [Methodology](docs/shift.md).

## Patch 08 — Constrained synthetic counterfactuals

```sh
python -m explainmed counterfactual artifacts/train-data --record-id SYN-000010 --output artifacts/counterfactual
```

Find the nearest feasible generator-coordinate vector that meets a fixed
opposite-flag score margin (0.45 or 0.55). The four independent generator
coordinates have bounded ranges; the dependent signal_c remains coupled
to signal_a. Use repeated `--mutable` flags to restrict which generator
coordinates can move; infeasible requests report no witness.

![Actual fictional model witness and coordinate changes](docs/media/counterfactual.png)

[Measured witness](docs/media/counterfactual.json) · [Mathematical method](docs/counterfactual.md).

## Patch 09 — Reproducible experiment registry

```sh
python -m explainmed register artifacts/train-data --registry artifacts/registry --record-id SYN-000010
python -m explainmed verify-run artifacts/registry/run-<run-id> --replay
```

Substitute the printed run directory for the second command. Each run
contains the verified synthetic data, portable baseline, explanation,
calibration, comparison, cohort, shift and counterfactual artifacts.
A SHA-256 content-addressed configuration names the run; its manifest
records hashes and sizes for every file. Verification checks provenance,
file integrity and explanation fidelity; replay checks all structured
outputs byte-for-byte under a matching source and runtime fingerprint.

[Example manifest](docs/media/registry-manifest.json) · [Registry guide](docs/registry.md).

## Patch 10 — Local research dashboard

```sh
python -m explainmed dashboard data/example
```

Open http://127.0.0.1:8765. The read-only loopback interface regenerates
the verified synthetic dataset, refits the training-only baseline, shows
held-out metrics and lets you inspect exact contributions for any
held-out fictional record. No uploads, real data, or external services.
Stop the server with Ctrl+C.

## Patch 11 — Interactive research visualization

The dashboard now shows signed logit contributions, descriptive
fixed-threshold confusion counts/rates, and reliability bins.
Run the optional browser walkthrough to exercise record and threshold
selection and save actual screenshots and a WebM recording:

```sh
python -m pip install playwright
python -m playwright install chromium
python scripts/dashboard_walkthrough.py --output artifacts/walkthrough
```

The script starts and stops its own local synthetic server. Use a fresh
output directory; install the platform's Chromium dependencies if needed.
The Dashboard browser walkthrough GitHub Actions job also runs this script
and uploads its capture artifacts on successful runs.

## Patch 12 — Robustness and validation

```sh
python -m unittest discover -s tests -p 'test_robustness.py'
python -m unittest discover -s tests -p 'test_dashboard.py'
```

Seeded property checks exercise multiple independent fictional datasets,
split isolation, additive fidelity, threshold monotonicity, and bin
accounting. Adversarial tests reject duplicate JSON keys, non-finite
constants, malformed requests and altered schema types. Since the
registry fingerprints source, reproducible replay of earlier runs
requires the original source revision (integrity checks remain separate).

## Patch 13 — Local Docker deployment

With Docker Engine or Docker Desktop running, build and run the
non-root, read-only synthetic dashboard:

```sh
docker build -t explainmed-local .
docker run --rm --name explainmed --read-only --tmpfs /tmp --cap-drop=ALL --security-opt=no-new-privileges -p 127.0.0.1:8765:8765 explainmed-local
```

Open http://127.0.0.1:8765. In another terminal run
`python scripts/dashboard_smoke.py --wait-seconds 40`. The image only
includes the committed fictional example; no mounts, uploads, databases
or real data. Keep port publication restricted to loopback. Do not
deploy this research prototype on public or shared networks.
See [deployment and smoke test details](docs/deployment.md).

## Patch 14 — Verified research report and real dashboard demo

A deterministic report reconciles a registered experiment's split,
held-out metrics, training-only comparison, fictional-cohort intervals,
measurement-shift deltas, explanation and constrained model witness.
It requires exact structured replay before presenting results; it is not
a clinical validation study.

```sh
python -m explainmed register artifacts/train-data --registry artifacts/research-registry --record-id SYN-000010
# Substitute the printed run directory:
python scripts/research_report.py artifacts/research-registry/run-<run-id> --output artifacts/research-report
```

[Measured report](docs/media/research-report.md) ·
[Machine-readable report](docs/media/research-report.json) ·
[Report and capture methodology](docs/research-report.md).

![Actual Chromium overview: verified fictional dataset and contributions](docs/media/dashboard-overview.jpg)

![Actual Chromium threshold selection and reliability table](docs/media/dashboard-threshold.jpg)

[Watch the actual dashboard walkthrough (MP4)](docs/media/dashboard-walkthrough.mp4).
The browser example uses 120 fictional rows; the measured research report
uses a separate 1,000-row seeded simulation. Their scores are not comparable.

## Patch 15 — Source release 1.0.0

The audited source archive includes tracked source code, tests, setup
files, documentation, the verified synthetic example, research reports
and actual demo media. It excludes Git history, credentials, generated
runs, caches and environment files. This milestone is a local educational
research release, not clinical software or a production deployment.

With Git, Python 3.12, the project dependencies, FFmpeg and FFprobe:

```sh
python scripts/release_source.py build --output artifacts/release
python scripts/release_source.py verify artifacts/release/ExplainMed-1.0.0-source.zip
```

The build checks local Markdown links, fully decodes image/video media,
and produces a deterministic ZIP with per-file SHA-256 plus a separate
archive checksum. A successful [Audited source release workflow](https://github.com/mawaz-dev/ExplainMed/actions/workflows/release-source.yml)
publishes the source archive, checksum and audit as Actions artifacts
and tests the unpacked source. See [release guide](docs/release.md).
