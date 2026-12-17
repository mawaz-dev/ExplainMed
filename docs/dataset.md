# Fictional dataset

| Column | Type | Meaning |
|---|---|---|
| record_id | SYN-000001 etc. | Identifier local to one synthetic dataset |
| cohort | alpha or beta | Artificial cohort, reserved for analysis |
| signal_a | dimensionless float | Independent uniform random signal |
| signal_b | dimensionless float | Independent uniform random signal |
| signal_c | dimensionless float | Correlated with signal_a plus independent random variation |
| history_index | dimensionless float | Independent simulated index |
| review_flag | 0 or 1 | Bernoulli sample from artificial latent score |

The generator draws a and b uniformly from [-2,2), c from
0.5*a plus uniform noise in [-1,1), and h uniformly from [-1,1).
Signals are rounded to six decimal digits. With synthetic cohort
offset d = -0.2 (alpha) or +0.2 (beta), calculate

```text
z = -0.35 + 1.15*a - 0.9*b + 0.6*c + 0.75*h + 0.5*a*b + d
p = 1/(1+exp(-z))
flag = 1 if a fresh uniform draw is below p, otherwise 0
```

Labels are noisy by design: knowing the equation does not perfectly
identify the sampled target. These constants are invented research
parameters and are unrelated to actual medical conditions.

Accepted CSVs have exactly the documented header, unique IDs,
1–20,000 rows, valid cohorts, finite signals in [-5,5] and integer
binary flags. Generation requires 80–20,000 rows and a signed 32-bit
seed. Export is canonical UTF-8 with LF line endings and six-decimal
signals. File size is bounded before parsing. The manifest is not a
signature; verify independently regenerates the exact data from the
stored seed and checks its SHA-256 and summary.

Run with Python 3.12, the CI runtime. The reproducible seed refers to
this implementation; future incompatible data generators must change
the schema version. Do not input real healthcare records.
