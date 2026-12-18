# Controlled research report

Generate a seeded synthetic dataset, register a run, and pass its printed
directory to `scripts/research_report.py`. The script requires a successful
exact replay of the run's 14 structured artifacts in its recorded runtime;
it does not trust an arbitrary JSON file as a research result. It then
reconciles dataset and split identities, held-out record membership,
training-only comparison counts, cohort totals, calibration-bin totals,
baseline metrics and the selected explanation/witness score.

The new output directory contains deterministic JSON and human-readable
Markdown. The report has no timestamps or machine-local paths. Its runtime
fingerprint is intentionally retained from the registry. A changed
source/runtime or tampered bundle is rejected before report creation.
The committed example used seed 2026, 1,000 synthetic rows, split seed
2026, noise seed 123, five training-only folds, and record SYN-000010.
Read the report's limitations alongside its numbers; this is not general
clinical evidence or an independently validated model.

## Actual dashboard evidence

[Browser CI run](https://github.com/mawaz-dev/ExplainMed/actions/runs/50360449172)
executed the genuine browser walkthrough against the 120-row example.
It selected a different held-out record and threshold 0.8, and emitted
two JPEG screenshots and a WebM video via the
[artifact](https://github.com/mawaz-dev/ExplainMed/actions/runs/50360449172/artifacts/17253719749).
The committed JPEGs are the captured originals; the recorded WebM was
transcoded to a small H.264 MP4 for playback compatibility.
No mockups or patient data are included. The browser and research report
use different dataset sizes; do not compare their ROC AUC values.

- [Overview](media/dashboard-overview.jpg): held-out metrics and local contributions.
- [Threshold view](media/dashboard-threshold.jpg): fixed-threshold counts and calibration bins.
- [Walkthrough](media/dashboard-walkthrough.mp4): actual browser interactions.
