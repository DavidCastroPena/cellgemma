# =============================================================================
# TEST A — CELL SELECTION  (run after test_a_preflight.py; CPU only, no model)
# =============================================================================
# The pre-flight said PROCEED and revealed 100 control cells, of which 0-3 are
# among the more SIMILAR ones (r = 0.757-0.871, against ~0.59 for the most
# distant pairs). This picks better ones.
#
# Two things it does that the pre-flight did not:
#
#   1. Ranks by Source Jaccard, not raw expression correlation. Expression r
#      is a proxy; the top-1000 Source list is what the model actually reads.
#
#   2. Screens the depth confound. Nonzero genes per cell ranged 6,637-7,723
#      across cells 0-3 alone. If two cells look different mainly because one
#      was sequenced more shallowly, then "the model ignores the difference"
#      is a weak result -- you want cells that differ in CONTENT at
#      COMPARABLE depth.
#
# Output: the cell_idx values to put in Test A.
# =============================================================================

!pip install -q huggingface_hub

import itertools, json
import numpy as np
from huggingface_hub import hf_hub_download

MODEL_ID  = "google/cellgemma-e4b"
DATASET   = "tahoe"
TOP_K     = 1000
ANCHOR    = 0        # you already have 5 replicates here -- keep it free
DEPTH_TOL = 0.15     # candidates must be within +/-15% of anchor's depth


def load_hf_json(fn):
    with open(hf_hub_download(MODEL_ID, fn), encoding="utf-8") as f:
        return json.load(f)


print("loading ...")
controls = load_hf_json("controls_sample.json")[DATASET]
genes    = [g.upper() for g in controls["genes"]]
n_cells  = len(controls["cells"])
E = np.array([c["expression"] for c in controls["cells"]], dtype=np.float32)
print(f"{n_cells} cells x {len(genes):,} genes")

# ---- depth ------------------------------------------------------------------
nonzero = (E > 0).sum(1)
total   = E.sum(1)
print(f"\ndepth (nonzero genes): min {nonzero.min()}  median "
      f"{int(np.median(nonzero))}  max {nonzero.max()}")
print(f"anchor cell {ANCHOR}: {nonzero[ANCHOR]} nonzero, total expr {total[ANCHOR]:.0f}")

# ---- Source membership matrix, vectorised -----------------------------------
M = np.zeros((n_cells, len(genes)), dtype=bool)
for i in range(n_cells):
    idx = np.argsort(E[i])[::-1]
    idx = [j for j in idx if E[i, j] > 0][:TOP_K]
    M[i, idx] = True

inter = (M.astype(np.int32) @ M.astype(np.int32).T)
sizes = M.sum(1)
union = sizes[:, None] + sizes[None, :] - inter
J = inter / np.maximum(union, 1)          # Source Jaccard, every pair

# ---- is dissimilarity just depth? -------------------------------------------
iu = np.triu_indices(n_cells, 1)
depth_gap = np.abs(nonzero[iu[0]] - nonzero[iu[1]]).astype(float)
dissim    = 1.0 - J[iu]
r_conf    = float(np.corrcoef(depth_gap, dissim)[0, 1])
print(f"\ncorr(depth difference, Source dissimilarity) = {r_conf:.3f}")
if r_conf > 0.5:
    print("  STRONG depth confound: cells that look different are largely cells")
    print("  sequenced differently. Depth-matching below is essential.")
elif r_conf > 0.25:
    print("  MODERATE depth confound. Depth-matched picks are safer.")
else:
    print("  Weak depth confound: dissimilarity is mostly not a depth artifact.")

# ---- candidates at comparable depth to the anchor ---------------------------
lo, hi = nonzero[ANCHOR] * (1 - DEPTH_TOL), nonzero[ANCHOR] * (1 + DEPTH_TOL)
ok = np.where((nonzero >= lo) & (nonzero <= hi))[0]
ok = ok[ok != ANCHOR]
print(f"\n{len(ok)} cells within +/-{DEPTH_TOL:.0%} of the anchor's depth "
      f"({int(lo)}-{int(hi)} nonzero genes)")


def report(name, cells):
    cells = list(cells)
    pairs = list(itertools.combinations(cells, 2))
    js = [J[a, b] for a, b in pairs]
    print(f"\n  {name}: cell_idx {cells}")
    print(f"    Source Jaccard: mean {np.mean(js):.3f}  "
          f"min {min(js):.3f}  max {max(js):.3f}")
    print(f"    depth (nonzero): {[int(nonzero[c]) for c in cells]}")
    return float(np.mean(js))


print("\n" + "=" * 70)
print("OPTION A — anchor + 2 most distant, DEPTH-MATCHED  (recommended)")
print("=" * 70)
cand = sorted(ok, key=lambda c: J[ANCHOR, c])
pick = [ANCHOR, int(cand[0])]
for c in cand[1:]:
    if J[pick[1], c] < 0.75:                 # also distant from the second pick
        pick.append(int(c)); break
else:
    pick.append(int(cand[1]))
ja = report("depth-matched", pick)

print("\n" + "=" * 70)
print("OPTION B — most distant overall, depth IGNORED")
print("=" * 70)
allc = sorted([c for c in range(n_cells) if c != ANCHOR], key=lambda c: J[ANCHOR, c])
pick_b = [ANCHOR, int(allc[0]), int(allc[1])]
jb = report("unmatched", pick_b)

print("\n" + "=" * 70)
print("OPTION C — your original plan, for comparison")
print("=" * 70)
jc = report("cells 0,1,2,3", [0, 1, 2, 3])

print("\n" + "=" * 70)
print(f"Option A input Jaccard {ja:.3f}   B {jb:.3f}   C {jc:.3f}")
print(f"(lower = more different inputs = more power to detect cell-reading)")
print(f"Replicate noise floor to beat: UP 0.555, DOWN 0.766")
print("=" * 70)
print("\nUse Option A unless the depth confound came back weak, in which case B")
print("gives slightly more contrast. Either way, keep the anchor: you already")
print("have 5 replicates on it, so you only pay for the other two cells.")
print(f"\n  CELLS  = {pick[1:]}      # in test_a_cell_identity.py")
print(f"  N_REPS = 3")
print(f"  -> 6 generations, not 9, and better separated.")

# ---- 10 most distant cells from the anchor, for reference -------------------
print(f"\n10 cells most distant from anchor {ANCHOR} (by Source Jaccard):")
print(f"  {'cell':>6}{'Jaccard':>10}{'nonzero':>10}{'depth-ok':>10}")
for c in allc[:10]:
    print(f"  {c:>6}{J[ANCHOR, c]:>10.3f}{int(nonzero[c]):>10}"
          f"{'yes' if c in ok else 'no':>10}")
