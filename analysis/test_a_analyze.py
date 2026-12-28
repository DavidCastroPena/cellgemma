#!/usr/bin/env python3
"""Test A -- does CellGemma read the control cell?

Compares the WITHIN-cell replicate Jaccard distribution against the
ACROSS-cell one. Same drug, same prompt template, same decoding settings;
the only thing that differs between groups is which control cell's
expression profile went into the prompt.

If the two distributions coincide, the cell index did no work: the model
is emitting the same ranked list regardless of which cell it was shown,
and any downstream claim about cell-type specificity is unsupported.

CPU only. Reads the text_*.txt files written by run_replicates.py.
"""
import argparse
import itertools
import os
import re
import sys

import numpy as np


def load_tag(path):
    """Parse one generation into deduplicated up/down gene lists.

    First occurrence wins, matching reconstruct(dedup='first').
    """
    with open(path) as f:
        text = f.read()
    up, dn = [], []
    for tok in re.findall(r"[+-][A-Za-z0-9_.\-]+", text):
        (up if tok[0] == "+" else dn).append(tok[1:].upper())

    def dedup(seq):
        seen, out = set(), []
        for g in seq:
            if g not in seen:
                seen.add(g)
                out.append(g)
        return out

    return dedup(up), dedup(dn)


def jac(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if (a or b) else 0.0


def jaccard_matrix(keys, runs, idx):
    """Full pairwise Jaccard matrix for one stream.

    Computed once. Relabelling cells permutes which pairs count as
    within or across, but never changes a pair's Jaccard, so the
    permutation test indexes this matrix instead of recomputing sets.
    """
    sets = [set(runs[k][idx]) for k in keys]
    n = len(keys)
    M = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            a, b = sets[i], sets[j]
            inter = len(a & b)
            M[i, j] = M[j, i] = inter / (len(a) + len(b) - inter)
    return M


def split(M, assign, sizes):
    """Within and across Jaccards given an assignment of rows to groups."""
    n = M.shape[0]
    bounds, start = [], 0
    for s in sizes:
        bounds.append(assign[start:start + s])
        start += s
    within, across = [], []
    for g in bounds:
        for i, j in itertools.combinations(g, 2):
            within.append(M[i, j])
    for ga, gb in itertools.combinations(bounds, 2):
        for i in ga:
            for j in gb:
                across.append(M[i, j])
    return np.array(within), np.array(across)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="/content/drive/MyDrive/cellgemma/runs")
    p.add_argument("--cells", default="0:smoke,18:A_c18,70:A_c70",
                   help="comma list of cellidx:subdirectory")
    p.add_argument("--tags", default="rep1,rep2,rep3,rep4,rep5")
    p.add_argument("--n-perm", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    tags = args.tags.split(",")
    groups, runs = {}, {}
    for spec in args.cells.split(","):
        cell, sub = spec.split(":")
        keys = []
        for t in tags:
            path = os.path.join(args.base, sub, f"text_{t}.txt")
            if not os.path.exists(path):
                sys.exit(f"missing: {path}")
            key = f"c{cell}_{t}"
            runs[key] = load_tag(path)
            keys.append(key)
        groups[cell] = keys

    print("=== TEST A -- does the model read the control cell? ===\n")
    print(f"  {len(groups)} cells x {len(tags)} replicates = {len(runs)} generations")
    for cell, keys in groups.items():
        u, d = runs[keys[0]]
        print(f"    cell {cell:>3}: {len(u):,} unique up / {len(d):,} unique down (rep1)")

    rng = np.random.default_rng(args.seed)

    keys = [k for g in groups.values() for k in g]
    sizes = [len(g) for g in groups.values()]
    cell_names = list(groups)
    base_assign = np.arange(len(keys))

    for name, idx in [("UP", 0), ("DOWN", 1)]:
        M = jaccard_matrix(keys, runs, idx)
        w, a = split(M, base_assign, sizes)
        gap = w.mean() - a.mean()

        hits = 0
        for _ in range(args.n_perm):
            if (lambda pw, pa: pw.mean() - pa.mean() >= gap)(
                    *split(M, rng.permutation(base_assign), sizes)):
                hits += 1
        pval = (hits + 1) / (args.n_perm + 1)
        pooled = np.sqrt((w.var(ddof=1) + a.var(ddof=1)) / 2)

        print(f"\n=== {name} ===")
        print(f"  WITHIN-cell  n={len(w):>3}  mean {w.mean():.3f}  "
              f"sd {w.std(ddof=1):.3f}  range [{w.min():.3f}, {w.max():.3f}]")
        print(f"  ACROSS-cell  n={len(a):>3}  mean {a.mean():.3f}  "
              f"sd {a.std(ddof=1):.3f}  range [{a.min():.3f}, {a.max():.3f}]")
        print(f"  separation   {gap:+.3f}   Cohen's d "
              f"{gap / pooled if pooled else float('nan'):+.2f}")
        print(f"  permutation  p = {pval:.4f}  ({args.n_perm:,} relabellings)")

        # The verdict is the permutation p-value, NOT whether the two
        # distributions happen to be separable. An earlier version of this
        # script led with the overlap check and printed "no evidence the cell
        # is read" on data where p = 0.0001. Overlap and significance answer
        # different questions: overlap asks whether a single pair could be
        # classified, significance asks whether the means differ.
        if pval < 0.05:
            print(f"  -> cell identity CHANGES the output (p = {pval:.4f})")
            if a.max() >= w.min():
                print(f"     ...but the distributions overlap "
                      f"({(a >= w.min()).sum()} of {len(a)} across-pairs fall "
                      f"within the within-cell range), so a single pair of runs "
                      f"cannot be classified by cell.")
            else:
                print("     ...and the distributions separate cleanly.")
            noise = 1.0 - w.mean()
            if gap > 0:
                print(f"     scale: decoding noise costs {noise:.3f} of overlap, "
                      f"cell identity a further {gap:.3f} -- noise is "
                      f"{noise/gap:.0f}x the signal")
        else:
            print(f"  -> no evidence the cell is read (p = {pval:.4f})")

        print("  per cell pair:")
        off = np.cumsum([0] + sizes)
        for x, y in itertools.combinations(range(len(sizes)), 2):
            v = M[np.ix_(range(off[x], off[x+1]), range(off[y], off[y+1]))]
            print(f"    cell {cell_names[x]:>3} vs {cell_names[y]:>3}   "
                  f"mean {v.mean():.3f}")

    print("\n--- how to read this ---")
    print("  A gap near zero means the cell index did no work: the model")
    print("  emits the same ranked list whatever cell it is shown, and any")
    print("  claim resting on cell-type specificity is unsupported.")
    print("  A large gap with p < 0.05 means different cells give reliably")
    print("  different predictions, and cell-reading is real.")
    print("\n  The prompts differ by Source Jaccard 0.405 (selector output),")
    print("  so this asks: does a 0.405-dissimilar input produce a")
    print("  measurably dissimilar output?")


if __name__ == "__main__":
    main()
