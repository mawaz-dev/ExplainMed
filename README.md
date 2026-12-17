# ExplainMed

**Project 04/20** — Explainable machine learning FYP portfolio research.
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
