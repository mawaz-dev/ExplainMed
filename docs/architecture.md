# Architecture

```mermaid
flowchart LR
  S[Seed and row count] --> G[Artificial signal generator]
  G --> V[Schema validation]
  V --> C[Canonical synthetic CSV]
  V --> M[SHA-256 and dataset manifest]
  C --> A[Inspect and summarize]
  M --> R[Seeded verification]
  C --> R
```

The CLI is the orchestration boundary. The dataset module contains
pure seed-based generation, immutable records, strict CSV validation,
summary statistics and deterministic serialization. The export layer
writes a fresh directory; verification regenerates records and checks
the complete bytes, metadata and summary. Test fixtures use artificial
records only, and CI reruns both unit tests and a seeded export/verify.

Future model training will exclude IDs, cohort and target from input
features, separate training and test rows, and expose only synthetic
research explanations.

## Baseline model

The training entry point verifies provenance, separates data with a
stratified split, fits the scaler and classifier only on the training
subset, and independently reproduces the classifier's test probabilities
from exported coefficients. An always-constant prevalence comparator
uses training target frequency; both models are measured on the same
unseen test rows. The exporter writes the portable coefficient model,
test predictions, metrics and an actual comparison plot.

## Exact explanation pipeline

The explainer verifies seed provenance and loads only strict numeric
model JSON. It uses the shared split function to select a held-out
record; then it computes reference logit and signed per-feature terms,
checks the sum and sigmoid against the portable scorer, and exports
JSON, CSV, a final plot and a five-frame animated progression. The
audit independently reconstructs the result from the source dataset
and model instead of trusting stored contributions.
