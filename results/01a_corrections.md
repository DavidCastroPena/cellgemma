# Corrections to 01_decoding_variance.md

Re-derived 2026-12-22 from `text_rep1..rep5.txt` and `genes_panobinostat.json`
with `analysis/verify_replicates.py`. No GPU, no notebook state — the script
reads the bytes the model emitted and recomputes from scratch.

## Reproduced exactly

Every overlap figure in the writeup checks out to three decimals:

| | reported | re-derived |
|---|---|---|
| UP full-list Jaccard | 0.555 | 0.555 (min 0.530, max 0.568) |
| UP top-50 Jaccard | 0.487 | 0.487 (min 0.370, max 0.587) |
| UP stable core | 820 | 820 |
| DOWN full-list Jaccard | 0.766 | 0.766 (min 0.749, max 0.785) |
| DOWN top-50 Jaccard | 0.702 | 0.702 (min 0.613, max 0.786) |
| DOWN stable core | 1,176 | 1,176 |
| UP median rank spread | 634 | 634 |
| DOWN median rank spread | 294 | 294 |
| UP top-50 spread | 33 | 33 |
| DOWN top-50 spread | 18 | 18 |

Also confirmed: the top-50 is genuinely less stable than the full list, and
the worst UP pair really does share only 27 of 50 — 0.370 Jaccard is 27/73.

## Three corrections

### 1. The 2,048 is the token budget, not the output format

> "a hard cap in the output format, not a count of what moved"

Right that it isn't a count of what moved; wrong about where the cap lives.

Every run emits exactly **4,096** signed tokens — 2,048 up and 2,048 down,
strictly alternating `+GENE -GENE`, terminating mid-stream on a `-` gene with
no EOS. `generate()` passes `max_new_tokens=8192`. At two tokens per gene
(sign + name), 4,096 genes is exactly 8,192 tokens.

The giveaway is the zero variance. Five *sampled* runs at `temperature=0.7`
agreeing to the token on list length is not a model behaviour; it is a budget.
Unique-gene counts, which the budget doesn't pin, vary normally across runs
(1,867–1,928 up; 1,561–1,667 down).

Consequence: **list length is a knob you set, not a finding.** Raising
`max_new_tokens` will produce longer lists. Any statement of the form "the
model moved N genes" is a statement about the config. This also means the
rank-spread analysis is right-censored at 2,048 by a boundary you chose.

### 2. The stable-core denominator is wrong, and it favours DOWN

2,048 is *emitted tokens*. Unique genes are fewer, because the model repeats
itself — and it repeats downregulated genes about three times as often:

| | emitted | unique (mean) | repeats | % of slots wasted |
|---|---|---|---|---|
| UP | 2,048 | 1,896 | ~150 | 7.4% |
| DOWN | 2,048 | 1,613 | ~435 | 21.2% |

So the stable core is:

- UP: **820 of ~1,896 = 43%** (reported as 820/2,048 = 40%)
- DOWN: **1,176 of ~1,613 = 73%** (reported as 1,176/2,048 = 57%)

DOWN is substantially more reproducible than the original framing implies —
73%, not 57%. The headline "upregulation is about twice as noisy as
downregulation" survives and arguably strengthens.

Worth noting separately: the repetition asymmetry (21.2% vs 7.4%, a factor of
~2.9) is *larger* than the overlap asymmetry, and it isn't mentioned in the
writeup at all. Whatever makes UP unstable in rank makes DOWN redundant in
content. Those may be the same mechanism seen from two sides.

Individual genes repeat up to 5×, and the same ones recur across independent
runs — `SMAP1` and `TBK1` are high-repeat down-genes in multiple replicates.
That is not random resampling.

### 3. `reconstruct()` lets repeated genes overwrite their own effect size

`parse_genes()` does not deduplicate. `reconstruct()` builds one decoder row
per *emitted* mention, each with a different `rank` feature, then does:

```python
residual_vec[idxs] = deltas.cpu().numpy().flatten()
```

A NumPy fancy-index assignment with duplicate indices keeps the **last** write.
So a gene emitted at ranks 40 and 1,600 gets the effect size for rank 1,600,
silently. This touches ~150 UP and ~435 DOWN genes per run — 21% of the DOWN
list.

Given the writeup's own argument that rank *becomes* effect size, this is
directly on the critical path. It is a bug in the pipeline, not in the model.

Up/down collisions across the two lists are a separate possible failure and
turn out to be negligible (0–2 genes per run), so that one can be set aside.

## Verified clean

Every gene the model emitted is inside the 19,720-gene panel. The
`if g in gene_to_idx` filter in `parse_genes()` drops nothing, in any run.
There is no out-of-panel hallucination to worry about.

## One caveat the writeup should carry

The proportional-spread result is the paper's best finding and it holds, but
two things inflate confidence in the exact slope:

**Censoring.** The 1,000–2,048 bin shows spread/midrank of 0.52 (UP) and 0.30
(DOWN), well below the ~1.0 and ~0.5 of every bin beneath it. That is not the
relationship breaking down at high rank; it is the list ending. A gene at mean
rank 1,500 cannot spread ±1,500 without leaving the list. Fitting through the
origin across all core genes gives 0.75 × rank (UP) and 0.53 × rank (DOWN) —
the UP figure is dragged down by that censored bin. **The ~1.0 and ~0.5
figures from the uncensored middle bins are the honest ones to quote.**

**Core-only restriction.** All spread statistics are computed on genes present
in all five runs. Genes that churn out of the list entirely — the least stable
ones — are excluded by construction. Every instability number here is a lower
bound.

Neither undermines the conclusion. The practical rule ("rank differences mean
something only beyond ~2× separation") is, if anything, conservative.

## Chance baseline

For completeness, since it's the first objection anyone will raise to the
UP/DOWN comparison: two independent random draws of 1,896 genes from a
19,720-gene panel have expected Jaccard 0.051; for 1,613 genes, 0.043. Both
observed values (0.555, 0.766) are an order of magnitude above chance, and the
283-gene difference in list size shifts the chance baseline by 0.008 — nowhere
near enough to explain a 0.211 gap.
