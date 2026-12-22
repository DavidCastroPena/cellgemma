# =============================================================================
# TEST A PRE-FLIGHT  —  no GPU, no compute units, no model
# =============================================================================
# Paste into a Colab notebook set to a CPU runtime (Runtime > Change runtime
# type > CPU). Takes under a minute. Downloads two small JSON files.
#
# WHAT THIS DOES AND DOES NOT DO
# It never runs CellGemma. It builds the PROMPTS that Test A would send for
# cell_idx 0,1,2,3 and compares them to each other.
#
# WHY
# The model perceives the control cell only through the prompt, and the prompt
# renders the cell as a top-1000 gene list in `Source:`. If those lists are
# near-identical across cells, Test A feeds the model near-identical inputs and
# will return near-identical outputs no matter how much GPU time you buy --
# you would be measuring sampling noise and calling it a cell effect.
#
# This tells you, for free, whether Test A can detect anything at all.
# =============================================================================

!pip install -q huggingface_hub

import itertools, json
import numpy as np
from huggingface_hub import hf_hub_download

MODEL_ID = "google/cellgemma-e4b"
DATASET  = "tahoe"
TOP_K    = 1000          # must match build_prompt's top_genes(k=1000)

PANO = ("Drug name: Panobinostat\n"
        "Drug SMILES: Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1\n"
        "Concentration: 0.5 uM")

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression.")


def load_hf_json(fn):
    with open(hf_hub_download(MODEL_ID, fn), encoding="utf-8") as f:
        return json.load(f)


def top_genes(v, genes, k=TOP_K):
    return [genes[i] for i in np.argsort(v)[::-1] if v[i] > 0][:k]


def spearman(a_rank, b_rank):
    """Pearson on ranks, numpy only."""
    a, b = np.asarray(a_rank, float), np.asarray(b_rank, float)
    a, b = a - a.mean(), b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d else float("nan")


print("downloading control cells and mean deltas ...")
controls_all = load_hf_json("controls_sample.json")
mean_deltas  = load_hf_json(f"decoders/{DATASET}/mean_delta_global.json")

controls = controls_all[DATASET]
genes    = [g.upper() for g in controls["genes"]]
n_cells  = len(controls["cells"])
md       = {k.upper(): float(v) for k, v in mean_deltas.items()}
mean_vec = np.array([md[g] for g in genes], dtype=np.float32)

print(f"dataset '{DATASET}': {len(genes):,} genes, {n_cells} control cells available")
CELLS = list(range(min(4, n_cells)))
if n_cells < 4:
    print(f"  !! Test A assumed cell_idx 1,2,3 exist. Only {n_cells} present.")
print(f"comparing cell_idx {CELLS}\n")

# ---- build everything each cell contributes to the prompt -------------------
E, SRC, MG, PROMPT = {}, {}, {}, {}
for ci in CELLS:
    expr = np.array(controls["cells"][ci]["expression"], dtype=np.float32)
    base = np.maximum(0.0, expr + mean_vec)
    E[ci], SRC[ci], MG[ci] = expr, top_genes(expr, genes), top_genes(base, genes)
    PROMPT[ci] = (f"{PREAMBLE}\n\n{PANO}\n\n"
                  f"Source: {' '.join(SRC[ci])}\n\n"
                  f"Mean Global prediction: {' '.join(MG[ci])}\n"
                  "Target: ")

print("prompt lengths:", {c: len(PROMPT[c]) for c in CELLS})
print("nonzero genes per cell:", {c: int((E[c] > 0).sum()) for c in CELLS})

def jac(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 0.0

# ---- pairwise ---------------------------------------------------------------
print(f"\n{'pair':12}{'identical':>10}{'Src J':>8}{'Src top50':>11}"
      f"{'Src rho':>9}{'MeanG J':>9}{'expr r':>8}{'genes only in A/B':>19}")
rows = []
for a, b in itertools.combinations(CELLS, 2):
    sj   = jac(SRC[a], SRC[b])
    s50  = jac(SRC[a][:50], SRC[b][:50])
    mj   = jac(MG[a], MG[b])
    shared = set(SRC[a]) & set(SRC[b])
    if len(shared) > 2:
        ra = {g: i for i, g in enumerate(SRC[a])}
        rb = {g: i for i, g in enumerate(SRC[b])}
        sh = sorted(shared)
        rho = spearman([ra[g] for g in sh], [rb[g] for g in sh])
    else:
        rho = float("nan")
    r = float(np.corrcoef(E[a], E[b])[0, 1])
    only_a = len(set(SRC[a]) - set(SRC[b]))
    only_b = len(set(SRC[b]) - set(SRC[a]))
    rows.append((sj, s50, rho, mj, r, only_a + only_b))
    print(f"cell {a} vs {b} {str(PROMPT[a] == PROMPT[b]):>10}{sj:>8.3f}{s50:>11.3f}"
          f"{rho:>9.3f}{mj:>9.3f}{r:>8.3f}{f'{only_a} / {only_b}':>19}")

# ---- across all cells -------------------------------------------------------
allsrc = [set(SRC[c]) for c in CELLS]
print(f"\nSource genes shared by ALL {len(CELLS)} cells: "
      f"{len(set.intersection(*allsrc))} of {TOP_K}")
print(f"Source genes appearing in ANY cell:        "
      f"{len(set.union(*allsrc))}")

# ---- verdict ----------------------------------------------------------------
sj_mean = float(np.mean([r[0] for r in rows]))
uniq_mean = float(np.mean([r[5] for r in rows]))
rho_mean = float(np.nanmean([r[2] for r in rows]))
print("\n" + "=" * 68)
print(f"mean Source Jaccard across cell pairs    : {sj_mean:.3f}")
print(f"mean rank correlation of shared genes    : {rho_mean:.3f}")
print(f"mean genes differing between two prompts : {uniq_mean:.0f} of {2*TOP_K}")
print("=" * 68)
if sj_mean > 0.95 and rho_mean > 0.95:
    print("STOP. The control cells are nearly identical as the model sees them:")
    print("same genes, same order.")
    print("Test A cannot detect cell-reading: you would spend ~2h of GPU time")
    print("measuring sampling noise. Pick more dissimilar cells, or a dataset")
    print("whose control cells actually differ, before running Test A.")
elif sj_mean > 0.95:
    print("MIXED. The cells name almost the same genes, but in a different")
    print(f"order (rank correlation {rho_mean:.2f}). Whether the model reads")
    print("ORDER rather than membership is now the open question -- Test A")
    print("would actually be testing that, which is a narrower claim than")
    print("'does it read the cell'. Worth running, but frame it that way.")
elif sj_mean > 0.80:
    print("MARGINAL. The cells overlap heavily. Test A can still run, but a")
    print("null result will be ambiguous -- you will not be able to tell")
    print("'model ignores the cell' from 'the cells were too alike'. Consider")
    print("choosing the most dissimilar available cells instead of 1,2,3.")
else:
    print("PROCEED. The cells are materially different in the prompt, so a")
    print("null result in Test A would be real evidence the model is not")
    print("reading cell state.")
print("\nFor reference, the within-cell replicate floor from the n=5 run was")
print("0.555 (UP) / 0.766 (DOWN). If Test A's across-cell prediction overlap")
print("lands at that floor, the cell index is doing no work.")

# ---- pick the most dissimilar pairs, if you want to re-target Test A --------
if n_cells > 4:
    print(f"\n{n_cells} cells available. Most dissimilar pairs by expression r:")
    pairs = []
    for a, b in itertools.combinations(range(n_cells), 2):
        ea = np.array(controls["cells"][a]["expression"], dtype=np.float32)
        eb = np.array(controls["cells"][b]["expression"], dtype=np.float32)
        pairs.append((float(np.corrcoef(ea, eb)[0, 1]), a, b))
    for r, a, b in sorted(pairs)[:5]:
        print(f"  cell {a} vs {b}: r = {r:.3f}")
