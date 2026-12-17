# Constrained synthetic model witness

Use the original baseline and a verified held-out fictional record.
Represent its independent generator coordinates as (a, b, residual, h),
where signal_c = 0.5*a + residual. Bounds are [-2,2] for a and b,
[-1,1] for history and [-1.000001,1.000001] for residual to admit the
six-decimal rounding of generated signals. The candidate is continuous;
it is not serialized as a new dataset record or assigned a ground-truth
flag. Restrict movement by passing individual --mutable coordinate
names a, b, c_residual, or history. Holding the residual fixed while
changing a still changes signal_c by the generator relationship.

The model's standardized coefficients translate into a linear functional
in these coordinates. For target flag 1 require score >= 0.55; for target
flag 0 require score <= 0.45. Default to the opposite of the original
classification; a caller can explicitly request either flag. These are
artificial demonstration margins, not healthcare thresholds. Check the
extreme reachable logit for feasibility. If already satisfied, the
minimum-distance witness is the original point. Otherwise minimize
squared Euclidean distance subject to the box and target halfspace.
The KKT solution is the original point plus a nonnegative multiple of
the signed logit gradient, clipped to the box. Monotone bisection finds
the closest feasible point; the candidate is independently rescored and
the constraint checked up to numerical tolerance. Infeasible requests
report the best reachable score but do not produce a candidate.

The output describes mathematical model sensitivity, not causal change,
an intervention, or a health recommendation.
