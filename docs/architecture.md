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
