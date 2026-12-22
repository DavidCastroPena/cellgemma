# 03 — Test A pre-work: can the experiment detect anything, and on which cells

Two CPU-only scripts, no model loaded. Both characterise the input data only.
Interpretation and concepts: `notes/preflight_interpretation.md`.

## Pre-flight — `experiments/test_a_preflight.py`

Question: are the control cells Test A was written to use distinguishable in
the prompt? Deterministic; no sampling.

```
dataset 'tahoe': 19,720 genes, 100 control cells available
comparing cell_idx [0, 1, 2, 3]
prompt lengths: {0: 12900, 1: 12853, 2: 12848, 3: 12836}
nonzero genes per cell: {0: 7723, 1: 7574, 2: 7504, 3: 6637}

pair         Src J   Src top50  Src rho  MeanG J  expr r  genes only in A/B
cell 0 vs 1  0.403     0.205      0.387   0.403    0.757       426 / 426
cell 0 vs 2  0.493     0.333      0.463   0.486    0.847       340 / 340
cell 0 vs 3  0.493     0.408      0.452   0.489    0.837       340 / 340
cell 1 vs 2  0.478     0.370      0.540   0.479    0.833       353 / 353
cell 1 vs 3  0.467     0.333      0.470   0.444    0.804       363 / 363
cell 2 vs 3  0.522     0.408      0.556   0.516    0.871       314 / 314

Source genes shared by ALL 4 cells: 431 of 1000
Source genes appearing in ANY cell:        1735
mean Source Jaccard 0.476   mean rank correlation 0.478
VERDICT: PROCEED
```

**Reading.** About half the 1,000 gene names change between any two cells, and
the shared ones are substantially reordered (rho 0.478). The cells are not
near-duplicates, so a null result from Test A would mean something rather than
reflecting identical inputs.

**Also discovered:** 100 control cells exist, not 4.

**Does not tell us:** anything about CellGemma. Input Jaccard is not
comparable to the output noise floor — different objects, different set
sizes. Its only job was to rule out "the cells were identical."

## Selection — `experiments/test_a_select_cells.py`

Question: given 100 cells, which should Test A use? Ranked by Source Jaccard
(not expression correlation) over the full 4,950-pair matrix, with a depth
screen.

```
depth (nonzero genes): min 4877  median 7529  max 10006
anchor cell 0: 7723 nonzero
corr(depth difference, Source dissimilarity) = 0.198   (weak)

Option  cells        Source J   depth (nonzero)
A       0, 18, 70      0.405    7723, 7788, 7788     <- selected
B       0, 57, 86      0.327    7723, 5601, 4877
C       0, 1, 2, 3     0.476    7723, 7574, 7504, 6637
```

**Selected: cells 18 and 70, anchored on cell 0.**

More distinguishable than the original plan, at matched sequencing depth.
Cell 0 already has five replicates, so Test A costs 6 generations, not 9.

### Why not Option B, despite its lower Jaccard

The global depth confound is weak (0.198), which argues for taking the most
distant cells outright. But of the ten cells most distant from the anchor,
**every one that failed the depth filter was shallower** — 5,601, 4,877,
6,075, 6,559, 5,345 — and none was deeper.

Dropout makes a shallow cell's top-1,000 ranking unreliable, so it overlaps
less with everything, so it looks maximally different without being so. The
average is clean while the tail is confounded, and selecting on extremes is
exactly the operation that reaches into that tail.

Option B's 0.327 is substantially dropout. Option A's 0.405 is content.

### Selection effects, stated

Choosing cells by input dissimilarity is selection, and it biases the two
outcomes oppositely:

- **Null** (no cell-reading): selection makes the null harder to obtain, so
  obtaining it is stronger evidence. Conservative.
- **Positive**: selection is load-bearing. Would show only that the model
  responds to maximally different inputs. Must not be generalised.

The working hypothesis is the null, so this is the severe version of the test.
**Any writeup must state the selection explicitly.**

Planned mitigation: add a typical pair (two random depth-matched cells)
alongside the extreme pair, converting a single comparison into a
dose-response.

## Status

Test A is specified and justified. It needs 6 generations on cells 18 and 70,
plus 3 for the typical-pair control. Not yet run — requires GPU.
