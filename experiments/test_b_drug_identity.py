# =============================================================================
# TEST B — invented drug name, real SMILES
# =============================================================================
# Question: which half of the perturbation text is the model actually using?
#
# The prompt hands the model two redundant descriptions of the same molecule:
# a name it may have memorised from pretraining, and a SMILES string it would
# have to read structurally. Swapping the name for one that cannot exist in any
# training corpus, while leaving the SMILES byte-identical, separates them.
#
# Outcomes:
#   output ~unchanged from the real-name runs  -> name is ignored; the model is
#       working from SMILES (or from neither, see B3).
#   output shifts beyond the replicate floor   -> the name carries information,
#       i.e. the model is partly doing lookup rather than inference. For a
#       benchmark that matters: name-driven output on a known drug is not
#       prediction.
#
# Paste each block as its own Colab cell, after the notebook's predict() cell.
# =============================================================================


# -----------------------------------------------------------------------------
# CELL B1 -- the runs
# -----------------------------------------------------------------------------
# Same control cell (0) and same concentration as the original 5 replicates, so
# the only changed bytes are the name. 3 reps, because a single run cannot be
# distinguished from sampling noise -- the comparison is against a floor of
# 0.555 UP / 0.766 DOWN, and you need a distribution to compare to it.
#
# The invented name is deliberately not a real compound, not a plausible INN
# stem for an HDAC inhibitor, and not a near-miss spelling of Panobinostat.
# A near-miss would test tokeniser robustness, not drug identity.

REAL_SMILES = "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1"

COND = {
    # tag suffix      drug name line
    "realname": "Panobinostat",
    "fakename": "Quivaraxine",
}

def perturbation(name, smiles=REAL_SMILES):
    return (f"Drug name: {name}\n"
            f"Drug SMILES: {smiles}\n"
            "Concentration: 0.5 uM")

# sanity: the two prompts must differ ONLY in the name
_a, _b = perturbation(COND["realname"]), perturbation(COND["fakename"])
print("prompt diff check:")
print(f"  real: {_a.splitlines()[0]}")
print(f"  fake: {_b.splitlines()[0]}")
print(f"  SMILES lines identical: {_a.splitlines()[1] == _b.splitlines()[1]}")
print(f"  conc lines identical:   {_a.splitlines()[2] == _b.splitlines()[2]}\n")

N_REPS = 3
import time
t0 = time.time()
for r in range(1, N_REPS + 1):
    tag = f"B_fakename_r{r}"
    print(f"--- {tag}  ({r}/{N_REPS})  elapsed {(time.time()-t0)/60:.0f} min ---")
    text, _, _ = predict("tahoe", perturbation(COND["fakename"]),
                         cell_idx=0, tag=tag)
    toks = text.split()
    up = [t[1:].upper() for t in toks if t.startswith("+")]
    dn = [t[1:].upper() for t in toks if t.startswith("-")]
    print(f"    up {len(up)} emitted / {len(set(up))} unique"
          f"   down {len(dn)} emitted / {len(set(dn))} unique")


# -----------------------------------------------------------------------------
# CELL B2 -- analysis
# -----------------------------------------------------------------------------
# The real-name baseline is the existing rep1..rep5 on the same cell, so this
# costs no extra generation.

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

REAL = [f"rep{i}" for i in range(1, 6)]
FAKE = [f"B_fakename_r{r}" for r in range(1, N_REPS + 1)]
L = {t: load_tag(t) for t in REAL + FAKE}

def jac(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 0.0

for name, idx in [("UP", 0), ("DOWN", 1)]:
    within_real = [jac(L[x][idx], L[y][idx]) for x, y in itertools.combinations(REAL, 2)]
    within_fake = [jac(L[x][idx], L[y][idx]) for x, y in itertools.combinations(FAKE, 2)]
    across      = [jac(L[x][idx], L[y][idx]) for x in REAL for y in FAKE]
    wr, wf, a = np.array(within_real), np.array(within_fake), np.array(across)
    print(f"\n=== {name} ===")
    print(f"  within real-name  n={len(wr):>2}  mean {wr.mean():.3f}  "
          f"range [{wr.min():.3f}, {wr.max():.3f}]")
    print(f"  within fake-name  n={len(wf):>2}  mean {wf.mean():.3f}  "
          f"range [{wf.min():.3f}, {wf.max():.3f}]")
    print(f"  real vs fake      n={len(a):>2}  mean {a.mean():.3f}  "
          f"range [{a.min():.3f}, {a.max():.3f}]")
    floor = (wr.mean() + wf.mean()) / 2
    print(f"  replicate floor (mean of the two within groups): {floor:.3f}")
    print(f"  name effect: {floor - a.mean():+.3f}")
    if a.min() >= min(wr.min(), wf.min()):
        print("  -> real-vs-fake is INSIDE the replicate band: the name is doing")
        print("     nothing detectable. Model is reading SMILES or neither.")
    else:
        print("  -> real-vs-fake sits BELOW the replicate band: the drug name")
        print("     carries information. On a drug this well known, that is")
        print("     lookup, not prediction -- a contamination problem.")

# Also check the top of the list specifically. A memorised drug should show up
# as a shifted HEAD even if the long tail washes out.
print("\n=== top-50 only ===")
for name, idx in [("UP", 0), ("DOWN", 1)]:
    wr = np.array([jac(L[x][idx][:50], L[y][idx][:50]) for x, y in itertools.combinations(REAL, 2)])
    a  = np.array([jac(L[x][idx][:50], L[y][idx][:50]) for x in REAL for y in FAKE])
    print(f"  {name}: within real {wr.mean():.3f}   real vs fake {a.mean():.3f}   "
          f"delta {wr.mean()-a.mean():+.3f}")


# -----------------------------------------------------------------------------
# OPTIONAL -- B3 / B4, to make it a proper 2x2
# -----------------------------------------------------------------------------
# B1 alone has a blind spot: if the output is unchanged, you cannot tell
# "reads SMILES, ignores name" from "ignores the whole perturbation block and
# just regurgitates the control cell". These two conditions close it. Each is
# 3 more runs (~40 min).
#
#   B3  real name, NO SMILES line      -> does SMILES alone carry it?
#   B4  fake name, scrambled SMILES    -> does ANY of it matter? If B4 still
#                                          matches, the perturbation text is
#                                          decorative and the model is
#                                          predicting from the control cell.
#
# SCRAMBLED = "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1"[::-1]  # NOT valid
# ^ do not use a reversed string: it is not parseable SMILES and the model may
#   react to malformedness rather than to a different molecule. Use a real
#   SMILES for an unrelated compound of similar size instead, e.g. ibuprofen:
# UNRELATED_SMILES = "CC(C)Cc1ccc(cc1)C(C)C(=O)O"
#
# for r in range(1, 4):
#     predict("tahoe", perturbation("Panobinostat", smiles=None_line_removed),
#             cell_idx=0, tag=f"B3_nosmiles_r{r}")
# for r in range(1, 4):
#     predict("tahoe", perturbation("Quivaraxine", smiles=UNRELATED_SMILES),
#             cell_idx=0, tag=f"B4_both_fake_r{r}")
