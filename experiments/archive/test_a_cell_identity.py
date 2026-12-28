# =============================================================================
# TEST A — same drug, different control cells
# =============================================================================
# Question: does CellGemma read the control cell at all?
#
# If the overlap between predictions for DIFFERENT cells sits at the same
# ~0.555 UP / ~0.766 DOWN floor we measured between replicates of the SAME
# cell, then the cell contributes nothing and the Kang plan dies -- Kang's
# whole finding is cell-type specificity.
#
# Paste each block as its own Colab cell, after the notebook's predict() cell.
# =============================================================================


# -----------------------------------------------------------------------------
# CELL A0 -- PRE-FLIGHT. No GPU, no generation, runs in seconds.
# -----------------------------------------------------------------------------
# Run this FIRST. The only thing the cell identity can change is the prompt,
# and the prompt sees the cell through two top-1000 gene lists. If those lists
# are nearly identical across cells, there is almost nothing for the model to
# read and Test A is close to pointless -- you would be measuring sampling
# noise with extra steps. This check tells you that for free, before you spend
# ~2 hours of L4 time.

import numpy as np, itertools

PANO_TEXT = (
    "Drug name: Panobinostat\n"
    "Drug SMILES: Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1\n"
    "Concentration: 0.5 uM"
)

CELL_IDXS = [0, 1, 2, 3]
_decoder, _mean_deltas = load_decoder("tahoe")

prompts, srcs, means = {}, {}, {}
for ci in CELL_IDXS:
    g, ctrl, base = load_control_cell("tahoe", ci, _mean_deltas)
    prompts[ci] = build_prompt(PANO_TEXT, g, ctrl, base)
    srcs[ci]  = top_genes(ctrl, g).split()
    means[ci] = top_genes(base, g).split()

print(f"{'pair':10} {'prompt identical':>17} {'Source Jaccard':>15} "
      f"{'Source top50':>13} {'MeanGlobal Jaccard':>19}")
for a, b in itertools.combinations(CELL_IDXS, 2):
    j  = len(set(srcs[a]) & set(srcs[b])) / len(set(srcs[a]) | set(srcs[b]))
    j50 = len(set(srcs[a][:50]) & set(srcs[b][:50])) / len(set(srcs[a][:50]) | set(srcs[b][:50]))
    jm = len(set(means[a]) & set(means[b])) / len(set(means[a]) | set(means[b]))
    print(f"cell {a} vs {b} {str(prompts[a] == prompts[b]):>17} "
          f"{j:>15.3f} {j50:>13.3f} {jm:>19.3f}")

print(f"\nprompt lengths: {[len(prompts[c]) for c in CELL_IDXS]}")
print("\nHow to read this:")
print("  Source Jaccard near 1.00  -> the cells look the same to the model.")
print("                               Test A cannot detect cell-reading; pick")
print("                               more dissimilar cells or a different dataset.")
print("  Source Jaccard well below -> there is real signal to read. Proceed.")
print("  MeanGlobal should be ~1.00 either way: it is dataset-wide, not per-cell.")


# -----------------------------------------------------------------------------
# CELL A1 -- the runs. ~13.5 min each; 9 runs is roughly 2 hours on an L4.
# -----------------------------------------------------------------------------
# Design note: one run per cell would confound the cell effect with sampling
# noise -- we already know a single pair of same-cell runs differs by 0.445
# Jaccard. You need replicates WITHIN each cell to have a baseline to compare
# the ACROSS-cell distance against. 3 cells x 3 reps is the cheapest design
# that separates them.
#
# max_new_tokens stays at the notebook default so these are comparable to the
# existing cell_idx=0 run. Remember every list is truncated at 2,048/2,048.

# PANO_TEXT is defined in CELL A0 above.

CELLS   = [1, 2, 3]
N_REPS  = 3

import time
done = []
t0 = time.time()
for ci in CELLS:
    for r in range(1, N_REPS + 1):
        tag = f"A_c{ci}_r{r}"
        print(f"--- {tag}  ({len(done)+1}/{len(CELLS)*N_REPS})  "
              f"elapsed {(time.time()-t0)/60:.0f} min ---")
        text, _, _ = predict("tahoe", PANO_TEXT, cell_idx=ci, tag=tag)
        toks = text.split()
        up = [t[1:].upper() for t in toks if t.startswith("+")]
        dn = [t[1:].upper() for t in toks if t.startswith("-")]
        print(f"    up {len(up)} emitted / {len(set(up))} unique"
              f"   down {len(dn)} emitted / {len(set(dn))} unique")
        done.append(tag)
print(f"\ndone: {done}")


# -----------------------------------------------------------------------------
# CELL A2 -- the analysis that actually answers the question
# -----------------------------------------------------------------------------
# Compares the WITHIN-cell Jaccard distribution against the ACROSS-cell one.
# If the two distributions overlap, the model is not reading the cell.

import re, itertools
import numpy as np

def load_tag(tag):
    with open(f"{SAVE_DIR}/text_{tag}.txt") as f:
        text = f.read()
    up, dn = [], []
    for tok in re.findall(r"[+-][A-Za-z0-9_.-]+", text):
        (up if tok[0] == "+" else dn).append(tok[1:].upper())
    def dedup(s):
        seen, out = set(), []
        for g in s:
            if g not in seen: seen.add(g); out.append(g)
        return out
    return dedup(up), dedup(dn)

# cell 0 reps come from the original experiment
GROUPS = {0: [f"rep{i}" for i in range(1, 6)]}
for ci in CELLS:
    GROUPS[ci] = [f"A_c{ci}_r{r}" for r in range(1, N_REPS + 1)]

L = {t: load_tag(t) for g in GROUPS.values() for t in g}

def jac(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 0.0

for name, idx in [("UP", 0), ("DOWN", 1)]:
    within, across = [], []
    for ci, tags in GROUPS.items():
        within += [jac(L[x][idx], L[y][idx]) for x, y in itertools.combinations(tags, 2)]
    for ca, cb in itertools.combinations(GROUPS, 2):
        across += [jac(L[x][idx], L[y][idx]) for x in GROUPS[ca] for y in GROUPS[cb]]
    w, a = np.array(within), np.array(across)
    print(f"\n=== {name} ===")
    print(f"  WITHIN-cell  n={len(w):>3}  mean {w.mean():.3f}  "
          f"sd {w.std():.3f}  range [{w.min():.3f}, {w.max():.3f}]")
    print(f"  ACROSS-cell  n={len(a):>3}  mean {a.mean():.3f}  "
          f"sd {a.std():.3f}  range [{a.min():.3f}, {a.max():.3f}]")
    gap = w.mean() - a.mean()
    pooled = np.sqrt((w.var() + a.var()) / 2)
    print(f"  separation   {gap:+.3f}   Cohen's d {gap/pooled if pooled else float('nan'):+.2f}")
    if a.max() >= w.min():
        print("  -> distributions OVERLAP. No clean evidence the model reads the cell.")
    else:
        print("  -> distributions SEPARATE. Different cells give reliably different")
        print("     predictions, so there is cell-reading to build Kang on.")

print("\nReminder: the WITHIN baseline for cell 0 was 0.555 UP / 0.766 DOWN.")
print("If ACROSS lands at that same floor, the cell index is doing no work.")
