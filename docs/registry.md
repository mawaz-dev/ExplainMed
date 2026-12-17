# Reproducible experiment registry

The register command creates a local run directory under a user-selected
registry. If no record ID is supplied use the first deterministic
held-out record. Configure the split seed, noise seed and fold count
explicitly. A run identity is the SHA-256 of the canonical JSON
specification (dataset hash and seed/size, settings, selected held-out
record, package versions, Python version, system/machine, and a hash of
all ExplainMed source modules). Same specification means same run ID;
an existing run is never intentionally replaced.

The run includes 22 files: the verified dataset, baseline model and
metrics, explanation, calibration, comparison, cohort, measurement
shift and counterfactual artifacts. Build in a private staging directory,
validate, then rename into place; a lock prevents cooperating writers
from publishing the same identity concurrently. Failed builds remove
staging and the lock; abnormal process termination may leave a lock
or staging directory that can be inspected and removed manually.

The run.json manifest is not a signature. It stores sizes and SHA-256
digests for the exact allowed paths. Verification rejects unexpected
files, directories, symlinks, changed artifacts, inconsistent dataset
and model provenance, and explanation mismatch. It does not establish
author identity or protect against a malicious party rewriting a whole
bundle and its manifest. With --replay, the recorded runtime fingerprint
must match the current one; the pipeline reruns in a temporary directory
and the JSON/CSV artifacts must reproduce byte-for-byte. Images and
animations are verified by stored hash, not required to replay as
identical binary graphics. Even with matching package versions, different
native numerical builds may cause exact replay to fail; this is reported
rather than hidden. No patient data is permitted and no medical
performance or intervention is claimed.

The committed example manifest is evidence from one actual seed-2026
run; it is not a complete runnable bundle by itself. Generate the bundle
using the README commands and inspect the returned directory.
