# Calibration audit

The same stratified split and standardized training-only baseline as
Patch 02 are regenerated from the verified dataset. This is descriptive
analysis of held-out probabilities, not a threshold optimization or
probability recalibration procedure. Scores at or above each fixed
threshold count as positive. Undefined precision or class-dependent rates
are null rather than zero. Equal-width bins use left-closed, right-open
intervals except that the last bin includes 1. Brier loss averages
squared score errors; ECE is the sum of bin-size-weighted absolute gaps
between observed frequency and mean predicted score. ECE depends on bin
choice and sample size; an empty bin contributes nothing. A constant
training prevalence is included as a comparator.

Run the README commands on a seeded 1,000-row dataset to reproduce the
committed example. These fictional review flags do not measure health.
