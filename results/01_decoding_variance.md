# 01 — Decoding variance: the same prompt does not give the same answer

Five replicates of Panobinostat (0.5 µM) on Tahoe control cell 0. Byte-identical
prompt, `do_sample=True, temperature=0.7`, only the sampling seed differed.

Re-derive every number below with:

```bash
python3 analysis/verify_replicates.py <rundir> --tags rep1,rep2,rep3,rep4,rep5
```

No GPU. The script reads the bytes the model emitted and recomputes from
scratch — notebook state is never trusted.

## Overlap between replicates

| | mean Jaccard | min | max | stable core | chance |
|---|---|---|---|---|---|
| up-regulated | 0.555 | 0.530 | 0.568 | 820 of 1,896 unique (43%) | 0.051 |
| down-regulated | 0.766 | 0.749 | 0.785 | 1,176 of 1,613 unique (73%) | 0.043 |

Chance is two random draws of the same size from the 19,720-gene panel. Both
figures sit far above chance and far below reproducible, and both facts matter:
the model is not emitting noise, and it is not emitting an answer either.

Down-regulation is consistently more stable than up-regulation, across every
pair and every statistic. No proposed explanation yet.

### The top of the list is not safer

| | full list | top 50 | worst top-50 pair |
|---|---|---|---|
| up | 0.555 | 0.487 | 0.370 — 27 of 50 genes matched |
| down | 0.766 | 0.702 | 0.613 |

The top 50 is *less* reproducible than the full list, which inverts the usual
assumption that the head of a ranking is its trustworthy part. Taking the top N
does not rescue reliability; it concentrates the variance.

## Rank spread grows in proportion to rank

For each gene in the stable core, the spread of its rank across the five runs,
binned by mean rank.

```
UP  (n=820)  median spread 634 positions
           bin     n  median spread  spread/midrank
          0-25    21             21            1.68
         25-50    18             42            1.11
        50-100    39             80            1.07
       100-200    47            178            1.19
       200-500   150            386            1.10
      500-1000   284            818            1.09
     1000-2048   256            806            0.53  <- censored
  least-squares slope through origin: spread = 0.78 x rank

DOWN (n=1,174)  median spread 286 positions
           bin     n  median spread  spread/midrank
          0-25    21              9            0.72
         25-50    29             24            0.64
        50-100    39             40            0.53
       100-200    97             82            0.55
       200-500   235            134            0.38
      500-1000   436            457            0.61
     1000-2048   317            438            0.29  <- censored
  least-squares slope through origin: spread = 0.50 x rank
```

**There is no stability cliff.** Spread scales smoothly with rank across three
orders of magnitude. The ratio column is near-constant until the last bin, and
that bin is an artifact: the list is cut at 2,048, so a gene that would rank
3,000 in one run simply vanishes and its spread cannot be observed. The
`<- censored` figures are lower bounds on the ruler, not properties of the model.

Two further reasons every number here understates the true instability:

- **Selection on the outcome.** Spread is computed over the stable core only.
  A gene that churned out of the list in any run is excluded by the very act of
  defining the core.
- **Right-censoring**, as above.

### Practical rule

Rank differences carry information only when two genes differ by more than
roughly 2× in rank. Gene #5 against gene #40 is a real difference. Gene #200
against gene #300 is sampling noise.

## Replicated across two inference stacks

The same experiment was rerun on 27 Dec 2026 on entirely different
infrastructure — a rented A40 serving through vLLM 0.36.0, driven by
`client/run_replicates.py` instead of the notebook. Different GPU, different
precision path, different inference engine, different prompt-assembly code,
independent sampling draws.

| | Colab · L4 · transformers | RunPod · A40 · vLLM |
|---|---|---|
| UP Jaccard | 0.555 | 0.549 |
| DOWN Jaccard | 0.766 | 0.757 |
| UP stable core | 820 / 1,896 (43%) | 815 / 1,899 (43%) |
| DOWN stable core | 1,176 / 1,613 (73%) | 1,174 / 1,629 (72%) |
| UP median spread | 634 | 658 |
| DOWN median spread | 294 | 286 |
| out-of-panel genes | 0 | 0 |

Agreement to about one percent on every statistic that rests on thousands of
genes. The one figure that moved materially is UP top-50 Jaccard (0.487 →
0.526), which is a Jaccard over roughly 73 genes from ten pairwise comparisons
and is by far the noisiest number on the sheet.

**Why this matters beyond reassurance.** Other public audits of this model
report decoding-variance figures that cannot be reconciled with each other —
0.467 against 0.124 for the same nominal measurement. Showing the measurement
is stable across hardware and serving engine locates that disagreement in
**prompt construction**, not infrastructure. Consistent with the separate
observation that omitting the turn wrapper moves the same figure from 0.467 to
0.035, an order-of-magnitude error produced by a single missing prefix.

That is also why `client/cellgemma_client.py` asserts on the wrapper rather
than leaving it to the caller.

## What this does and does not establish

It establishes that a single generation is one draw from a distribution rather
than a prediction, that the distribution is wide, and that its width scales
with rank with no safe region.

It does not establish that the model is inaccurate. Accuracy against measured
data is untested here — everything in this repo is internal consistency, which
needs no ground truth. A model can be both noisy and, on average, right.

See also: `results/01a_corrections.md` for three corrections to the original
writeup of these numbers, including a real bug in `reconstruct()`.
