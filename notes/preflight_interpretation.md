# Test A pre-work: what was measured, and how to read it

Notes from 2026-12-22. Covers the two CPU-only scripts run before Test A
(`test_a_preflight.py`, `test_a_select_cells.py`), what each result means,
and the concepts needed to read them.

Neither script runs CellGemma. Both only characterise the *input data*.

---

## 1. The three Jaccards — keep these apart

Most confusion in this project came from mixing these up. They are not
interchangeable and only two of them get compared to each other.

| # | Name | What it compares | Value | Source |
|---|---|---|---|---|
| 1 | **Input Jaccard** | two cells' Source gene lists | 0.476 (cells 0–3)<br>0.405 (cells 0, 18, 70) | pre-flight / selector |
| 2 | **Within-cell output Jaccard** | predictions from *reruns of one prompt* | 0.555 UP<br>0.766 DOWN | the n=5 replicate run |
| 3 | **Across-cell output Jaccard** | predictions from *different cells* | **not measured yet** | Test A will produce this |

**The comparison is 3 against 2.** Both are Jaccards between model outputs —
same kind of object, same size range, directly comparable.

**Row 1 never gets compared to row 2.** They measure different things: 1,000
input gene names versus ~1,900 output gene names, different populations,
different sizes. A low input Jaccard does *not* predict a low output Jaccard,
because the model could amplify a 50% input change into a 90% output change or
compress it to 5%. That transfer function is unknown — measuring it is the
entire point of Test A.

Row 1's only job was to rule out "the cells were identical, so the test was
meaningless."

---

## 2. What a Jaccard number means here

Each prompt lists 1,000 gene names. Compare two cells:

```
Jaccard = |genes in both| / |genes in either|
0.476   ≈ 600 shared, ~400 unique to each
```

**Direction: lower = more different.** 1.0 is identical, 0.0 is no overlap.
So 0.405 describes cells that differ *more* than 0.476 does, even though the
number is smaller. Easy to invert by accident — always restate it as a
percentage when writing results up.

Chance level, for scale: two random 1,900-gene draws from the 19,720-gene
panel overlap at about 0.05. Everything observed here is far above chance.

---

## 3. What the `Source:` list actually is

From the real cell 0 prompt (12,900 characters total; `Source:` occupies
characters 49–6,267, about half):

```
SERPINE1 FNDC3B NDRG1 GAPDH MDM2 MT-ND4 ANXA2 SPTBN1 PDE4D SMAD3 ...
```

Built by `top_genes()`: sort the cell's 19,720 expression values descending,
drop zeros, keep the top 1,000 **names**.

**There are no expression values in the prompt.** `SERPINE1` is expressed more
than `FNDC3B`, but the prompt never says by how much. The numbers are used to
sort, then discarded. (Digits that appear — `ANXA2`, `MT-ND4` — are part of
gene symbols, not measurements.)

So all quantitative information about the cell is compressed into *position in
a list*. This matters beyond the pre-flight:

> The input is pure rank. The output is pure rank (`+GENE -GENE`). The decoder
> turns output rank into magnitude using `float(rank)` as a feature.
> **Rank in, rank out, magnitudes synthesised at the end from position.**

The decoding-variance finding — rank error proportional to rank — is therefore
not a quirk of the output format. It is a property of the only channel the
model has.

Side note: `Mean Global prediction:` is the other ~6,000 characters and its
first 20 genes are `SERPINE1 FNDC3B NDRG1 MDM2 SPTBN1 GAPDH …` — nearly the
same list, mildly reshuffled, because `baseline = max(0, cell_expr + mean_vec)`
adds the same vector to every cell. Half the prompt restates the other half.
Relevant to the open question of how much the model adds over the free hint.

---

## 4. What 0.555 is, and what it is not

**It is not natural variation in genes or cells.** Across those five
replicate runs the prompt was byte-identical — not one gene changed. The only
thing that varied was the random seed inside `do_sample=True, temperature=0.7`.

0.555 is the model's **sampling noise**: the same question asked five times,
five different answers. Pure decoding stochasticity, zero biology.

**It is the ruler.** Any two outputs that differ by less than this differ by
nothing. Like a bathroom scale that wobbles ±2 kg: a 1 kg change is
uninterpretable until you know the wobble.

This is why every analysis in this project reports the within-cell number
alongside everything else. It isn't a result — it's the measurement error on
all the other results.

---

## 5. Test 1 — the pre-flight

**Question.** Are the control cells Test A was going to use actually
distinguishable in the prompt?

**Method.** Build the prompts for `cell_idx` 0, 1, 2, 3 and compare them. Four
cells, six pairs. No model.

**What varies, what doesn't.** Exactly one thing changes: `cell_idx`.

| Prompt component | Varies? |
|---|---|
| `PREAMBLE` instruction text | fixed |
| Drug block (name, SMILES, 0.5 µM) | fixed |
| `Source:` top-1000 | **changes** |
| `Mean Global prediction:` top-1000 | **changes** (baseline depends on the cell) |
| `mean_vec` dataset-wide deltas | fixed |
| Gene panel (19,720) | fixed |
| `Target: ` | fixed |

Nothing stochastic runs. The pre-flight is deterministic — run it twice, get
identical output to the digit.

**Result.** Mean Source Jaccard **0.476**. 431 genes appear in all four lists;
1,735 different genes appear in at least one. More than half of what the model
is told about the cell changes when the cell changes.

**Verdict: PROCEED.** The cells are not near-duplicates, so a null result from
Test A would mean something rather than reflecting identical inputs.

**Also discovered:** 100 control cells exist, not 4.

**What it did not tell us:** anything about CellGemma, and nothing that
predicts where Test A will land.

### On sampling only 4 of 100

The pre-flight was not estimating variation across the 100 cells. Test A was
written with `cell_idx = 1, 2, 3`, so those four *were* the population of
interest. No extrapolation.

The selector later swept all 4,950 pairs and put 0.476 in context: the most
distant pairs sit around 0.29–0.35, so cells 0–3 were on the similar end but
unremarkable.

---

## 6. Test 2 — the selector

**Question.** Given 100 cells, which should Test A use?

**Method.** Full 100×100 Source Jaccard matrix, ranked by Jaccard rather than
raw expression correlation (expression r is a proxy; the top-1000 Source list
is what the model actually reads). Plus a depth screen.

**Result.** Cells **18 and 70**, anchored on cell 0.

| Option | Cells | Input Jaccard | Depth (nonzero) |
|---|---|---|---|
| A depth-matched | 0, 18, 70 | **0.405** | 7723, 7788, 7788 |
| B most distant | 0, 57, 86 | 0.327 | 7723, 5601, 4877 |
| C original plan | 0, 1, 2, 3 | 0.476 | 7723, 7574, 7504, 6637 |

Option A: more distinguishable than the original plan, and honest.

**Cost saving.** Cell 0 already has five replicates, so only cells 18 and 70
need generating — 6 generations instead of 9.

### The depth confound

**Depth** = how many genes were detected in a cell. Range here: 4,877 to
10,006 nonzero genes.

That range is mostly *not* biology. Single-cell RNA-seq captures only a
fraction of a cell's mRNA. A cell showing 4,877 genes doesn't have fewer genes
switched on — sequencing wasn't deep enough to see the rest, and the missing
ones read as zero. This is **dropout**.

**Why it corrupts the Jaccard.** The Source list is a *ranking*. Shallow
sequencing means fewer counts per gene, so the ranking is noisier — worst near
position 1,000, where genes are lowest-expressed. A poorly-measured cell
produces an unreliable top-1,000 list that overlaps less with *everything*.

So a shallow cell looks maximally different from every other cell — not
because it is, but because its measurement is noisy.

> Two photographs, one sharp and one blurry. The blurry one looks unlike every
> other photo in the set. That's the camera, not the subject.

**What the screen found.** Across all 4,950 pairs,
`corr(depth difference, dissimilarity) = 0.198` — weak, so most cells are fine.
But of the ten cells most distant from the anchor, **every one that failed the
depth filter was shallower** (5,601, 4,877, 6,075, 6,559, 5,345) and none was
deeper.

The average is clean while the tail is confounded, and "pick the most distant
cells" is exactly the operation that reaches into that tail. Hence A over B.

### On cherry-picking

Selecting cells by input dissimilarity *is* selection, and it biases the two
possible outcomes in opposite directions:

- **Null result** (no cell-reading): selection makes the null *harder* to
  obtain. "Cannot distinguish the two most dissimilar control cells in the
  dataset" is stronger than "cannot distinguish cells 1, 2, 3." Conservative.
- **Positive result**: selection is doing the damage. It would only show the
  model responds when inputs are maximally different, which says nothing about
  typical cells. Must not be overclaimed.

The working hypothesis here is the null, so maximising input difference is the
*severe* version of the test, not the convenient one. **State the selection
explicitly in any writeup** — a reader can't verify it otherwise.

**Planned mitigation:** add a typical pair (two randomly chosen depth-matched
cells) alongside the extreme pair. That converts a single comparison into a
dose-response and removes the objection: if both extreme and typical land at
the noise floor, the null holds across the whole range.

---

## 7. How to read Test A when it runs

Test A produces **one number per direction**: the mean Jaccard between
predictions generated from *different* cells. Read it against the noise floor.

| Across-cell output Jaccard | Reading |
|---|---|
| ≈ 0.555 (UP) / 0.766 (DOWN) | Different cells produce no more variation than rerunning one cell. **The model is not reading cell state.** The Kang plan dies. |
| clearly below the floor | Output variation tracks input variation. **The model reads the cell.** Kang stays viable. |
| in between | Partial reading — report the degree, don't round to a yes or no. |

UP and DOWN are read separately against their own floors.

---

## 8. Open items

- Test A still needs the 6 generations (cells 18, 70 × 3 reps), plus 3 more
  for the typical-pair control.
- The `--n k` batching change means these are 2–3 requests, not 9 runs.
- Free baseline comparison (`|predicted − baseline|` vs `|baseline − control|`)
  is still unrun and costs no GPU — the `.npy` files are already on Drive.
- `max_new_tokens=8192` truncates every list at 2,048/2,048. Context ceiling
  is 16,384 tokens, so there is room to test past it, but not far past it.
