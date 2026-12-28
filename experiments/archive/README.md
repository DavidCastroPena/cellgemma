# Archived experiment scripts

Kept for provenance. Neither should be run as written.

## `test_a_cell_identity.py` — superseded

The original Test A, written as Colab cells before the selector existed and
before the vLLM client existed. Two reasons it is obsolete:

- It targets control cells **1, 2 and 3**. `test_a_select_cells.py` later
  rejected those: their sequencing depths are 7574 / 7504 / 6637 against cell
  0's 7723, so a measured difference would be partly dropout rather than
  biology. The selector chose the depth-matched triple 0 / 18 / 70 instead.
- It calls the notebook's `predict()`, which runs HuggingFace transformers
  locally. Test A was run against a vLLM endpoint via
  `client/run_replicates.py`.

Its cost model is also wrong by two orders of magnitude — it budgets ~13.5
minutes per generation, which was true one-at-a-time on an L4. Batched `n=5`
through vLLM takes 2.9 minutes for five.

Replaced by `client/run_replicates.py --cell-idx` for generation and
`analysis/test_a_analyze.py` for the comparison.

## `test_b_drug_identity.py` — answered elsewhere

Test B asked whether the model reads the drug identity or pattern-matches the
SMILES string. Three independent public audits had already answered it before
this one ran:

- A published writeup removed panobinostat's **name** from the prompt with no
  loss of accuracy, then re-spelled the same molecule equivalently (reordered,
  explicit double bonds) and watched the response collapse — the model keys on
  the SMILES string, not the molecule.
- Two further audits ran this design directly: a false drug name paired with
  panobinostat's SMILES reproduces panobinostat's response in full.

Running it again would spend GPU time confirming a settled result. Kept here
because the design is sound and the finding matters for interpreting
everything else in this repo: the perturbation signal rides on the SMILES, and
for a cytokine or knockdown it rides on the knowledge-graph sentence instead.
