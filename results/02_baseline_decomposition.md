# 02 — Where the predicted magnitude comes from

Run: `python3 analysis/baseline_vs_model.py <rundir> --tag panobinostat`
Data: the `panobinostat` smoke-test run (Tahoe, cell_idx 0). **n = 1.**

## The decomposition

```
predicted_expr  =  baseline  +  residual_vec
                   ↑            ↑
                   free:        from the model's gene ranking:
                   control +    stochastic, re-sampled every run
                   mean_delta
                   deterministic
```

`baseline` costs no inference — it is the control cell plus a stored
dataset-wide average (`mean_delta_global.json`). It is also shown to the model
in the prompt as `Mean Global prediction:`. The model's only job is the
residual.

Since all run-to-run variance lives in the residual, the question is what
share of the magnitude that term carries.

## Result

| | genes touched | L2 | mean size where nonzero |
|---|---|---|---|
| Free hint (`baseline − control`) | 14,273 (72.4%) | 1.161 | 0.0044 |
| Model (`predicted − baseline`) | 3,182 (16.1%) | 6.022 | 0.0612 |
| Total (`predicted − control`) | 14,273 (72.4%) | 6.324 | 0.0171 |

**The model contributes 95.2% of the total change by L2, 79.6% by L1.**

The two norms weight differently — L2 rewards concentrated change, L1 counts
evenly — and the two components have opposite shapes, so the agreement
matters: this is not an artifact of metric choice.

The hint is a broad, tiny nudge across three-quarters of the panel. The model
makes changes ~8× larger on a focused 16%.

## The model is not amplifying the average

Over the 3,073 genes where both terms are nonzero:

- model pushes the **same** direction as the hint: 1,724 (56.1%)
- model pushes **against** the hint: 1,349 (43.9%)
- correlation: **+0.239**

Near a coin flip. The residual is substantially independent of the
dataset-wide mean response.

## Why this cuts against the benchmark

The hypothesis going in was that the model coasts on the free hint. It does
not — and the opposite is worse:

> The model's own contribution is ~95% of the reported effect size. That
> contribution is computed entirely from rank (`float(rank)` is a decoder
> feature). Rank is unstable, with error proportional to rank (see `01`).

Had the hint dominated, rank instability would be a small perturbation on a
stable deterministic quantity. Instead the unstable term *is* the signal. The
decoding-variance result is not a rounding error at the margin — it describes
the mechanism generating nearly all the magnitude.

## Second finding: 84% of the vector carries no model opinion

The model touches 3,182 of 19,720 genes. For the other 16,538, the
"prediction" is the control cell plus the dataset-wide average, with no
cell-specific or drug-specific model input at all.

A 19,720-gene prediction vector is mostly a lookup table with an opinionated
16% layered on top. Anyone reading a predicted value for a gene outside that
16% is reading a constant. This is a reporting problem independent of
variance.

## Limitations

- **n = 1.** Single smoke-test run. The 95% figure needs recomputing across
  rep1–rep5 before it goes anywhere load-bearing.
- One drug, one cell, one dataset.
- L2 and L1 agree here, but both are whole-vector summaries; they say nothing
  about whether the model's contribution is *correct*, only how large it is.
  Accuracy against measured Tahoe data remains unaddressed.
