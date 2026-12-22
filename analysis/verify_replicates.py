#!/usr/bin/env python3
"""Re-derive every published decoding-variance number from raw model output.

No GPU, no model, no notebook state. Takes a directory containing
text_<tag>.txt files plus genes.json and recomputes the lot, so a claim in a
writeup can be checked against the bytes the model actually emitted.

    python3 verify_replicates.py RUNDIR [--tags rep1,rep2,...]
"""
import argparse, itertools, json, re, sys
from collections import Counter
from pathlib import Path

import numpy as np


def parse(path, panel):
    """Return the four readings of one output file that differ in practice."""
    text = Path(path).read_text()
    toks = text.split()
    emitted_up = [t[1:].upper() for t in toks if t.startswith("+")]
    emitted_dn = [t[1:].upper() for t in toks if t.startswith("-")]

    rx_up, rx_dn = [], []
    for tok in re.findall(r"[+-][A-Za-z0-9_.-]+", text):
        (rx_up if tok[0] == "+" else rx_dn).append(tok[1:].upper())

    def dedup(seq):
        seen, out = set(), []
        for g in seq:
            if g not in seen:
                seen.add(g)
                out.append(g)
        return out

    uniq_up, uniq_dn = dedup(rx_up), dedup(rx_dn)
    signs = [t[0] for t in toks if t and t[0] in "+-"]
    return {
        "emitted": (emitted_up, emitted_dn),
        "unique": (uniq_up, uniq_dn),
        "in_panel": ([g for g in uniq_up if g in panel],
                     [g for g in uniq_dn if g in panel]),
        "n_signed": len(signs),
        "alternating": all(signs[i] != signs[i + 1] for i in range(len(signs) - 1)),
        "last": toks[-1] if toks else None,
    }


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rundir", type=Path)
    ap.add_argument("--tags", default="rep1,rep2,rep3,rep4,rep5")
    ap.add_argument("--genes", default="genes.json")
    ap.add_argument("--max-new-tokens", type=int, default=8192,
                    help="the value generate() was called with")
    args = ap.parse_args()

    gpath = args.rundir / args.genes
    if not gpath.exists():
        cands = sorted(args.rundir.glob("genes*.json"))
        if not cands:
            sys.exit(f"no gene panel json found in {args.rundir}")
        gpath = cands[0]
    panel = {g.upper() for g in json.loads(gpath.read_text())}

    tags = args.tags.split(",")
    R = {}
    for t in tags:
        p = args.rundir / f"text_{t}.txt"
        if not p.exists():
            sys.exit(f"missing {p}")
        R[t] = parse(p, panel)

    print(f"gene panel: {len(panel):,} genes   ({gpath.name})")
    print(f"replicates: {', '.join(tags)}\n")

    # ---- 1. counts and the truncation question -----------------------------
    print("=== 1. COUNTS ===")
    print(f"{'run':8}{'signed':>8}{'up emit':>9}{'up uniq':>9}{'up rep':>8}"
          f"{'dn emit':>9}{'dn uniq':>9}{'dn rep':>8}{'alt':>6}{'ends':>12}")
    for t in tags:
        r = R[t]
        (ue, de), (uu, du) = r["emitted"], r["unique"]
        print(f"{t:8}{r['n_signed']:>8}{len(ue):>9}{len(uu):>9}{len(ue)-len(uu):>8}"
              f"{len(de):>9}{len(du):>9}{len(de)-len(du):>8}"
              f"{str(r['alternating']):>6}{str(r['last']):>12}")

    signed = {R[t]["n_signed"] for t in tags}
    print()
    if len(signed) == 1:
        n = signed.pop()
        print(f"  All {len(tags)} runs emitted exactly {n:,} signed tokens.")
        print(f"  Zero variance across *sampled* runs means deterministic truncation,")
        print(f"  not a natural stop. max_new_tokens={args.max_new_tokens:,}; "
              f"{n:,} genes x {args.max_new_tokens/n:.0f} tokens each "
              f"= {args.max_new_tokens:,}.")
        print(f"  => list length is a property of the sampling config, not the model.")
    else:
        print(f"  Signed-token counts vary ({sorted(signed)}), so generation is "
              f"stopping naturally, not at the budget.")

    # ---- 2. panel containment ----------------------------------------------
    print("\n=== 2. PANEL CONTAINMENT ===")
    leaked = 0
    for t in tags:
        for idx in (0, 1):
            leaked += len(R[t]["unique"][idx]) - len(R[t]["in_panel"][idx])
    if leaked == 0:
        print("  Every emitted gene is inside the panel. parse_genes()'s filter")
        print("  drops nothing; no out-of-panel hallucination.")
    else:
        print(f"  {leaked} out-of-panel gene mentions dropped by the filter.")

    # ---- 3. overlap, with a chance baseline --------------------------------
    print("\n=== 3. OVERLAP ===")
    N = len(panel)
    for name, idx in [("UP", 0), ("DOWN", 1)]:
        lists = {t: R[t]["in_panel"][idx] for t in tags}
        pairs = list(itertools.combinations(tags, 2))
        full = [jaccard(lists[x], lists[y]) for x, y in pairs]
        t50 = [jaccard(lists[x][:50], lists[y][:50]) for x, y in pairs]
        core = set.intersection(*[set(lists[t]) for t in tags])
        n = int(np.mean([len(lists[t]) for t in tags]))
        chance = (n * n / N) / (2 * n - n * n / N)
        print(f"\n  {name}")
        print(f"    full-list Jaccard : mean {np.mean(full):.3f}  "
              f"min {min(full):.3f}  max {max(full):.3f}")
        print(f"    top-50   Jaccard : mean {np.mean(t50):.3f}  "
              f"min {min(t50):.3f}  max {max(t50):.3f}")
        print(f"    stable core      : {len(core)} of {n} unique "
              f"({100*len(core)/n:.0f}%)")
        print(f"    chance Jaccard   : {chance:.3f}  "
              f"(two random draws of {n} from {N:,})")

    # ---- 4. rank spread vs rank --------------------------------------------
    print("\n=== 4. RANK SPREAD vs RANK ===")
    print("  Core genes only, so these UNDERSTATE instability: a gene that")
    print("  churns out of the list in any run is excluded by construction.")
    bins = [(0, 25), (25, 50), (50, 100), (100, 200),
            (200, 500), (500, 1000), (1000, 2048)]
    for name, idx in [("UP", 0), ("DOWN", 1)]:
        maps = [{g: i for i, g in enumerate(R[t]["in_panel"][idx])} for t in tags]
        core = sorted(set.intersection(*[set(m) for m in maps]))
        rows = np.array([[m[g] for m in maps] for g in core])
        mean_rank, spread = rows.mean(1), rows.max(1) - rows.min(1)
        print(f"\n  {name}  (n={len(core)})  median spread "
              f"{np.median(spread):.0f} positions")
        top = mean_rank < 50
        if top.sum():
            print(f"    mean rank < 50: n={top.sum()}  median spread "
                  f"{np.median(spread[top]):.0f}")
        print(f"    {'bin':>14}{'n':>6}{'median spread':>15}{'spread/midrank':>16}")
        for lo, hi in bins:
            sel = (mean_rank >= lo) & (mean_rank < hi)
            if sel.sum():
                ms, mid = np.median(spread[sel]), (lo + hi) / 2
                flag = "  <- censored" if hi >= 2048 else ""
                print(f"    {f'{lo}-{hi}':>14}{sel.sum():>6}{ms:>15.0f}"
                      f"{ms/mid:>16.2f}{flag}")
        ok = mean_rank > 0
        slope = np.sum(mean_rank[ok] * spread[ok]) / np.sum(mean_rank[ok] ** 2)
        print(f"    least-squares slope through origin: spread = "
              f"{slope:.2f} x rank")

    # ---- 5. the repeat-overwrite bug ---------------------------------------
    print("\n=== 5. REPEAT -> EFFECT-SIZE OVERWRITE ===")
    print("  reconstruct() does not dedup before building decoder rows, and")
    print("  residual_vec[idxs] = deltas is a duplicate-index assignment where")
    print("  the LAST write wins. A repeated gene silently takes the rank of")
    print("  its final occurrence.")
    for t in tags:
        (ue, de) = R[t]["emitted"]
        cu, cd = Counter(ue), Counter(de)
        collide = set(ue) & set(de)
        print(f"    {t}: up repeats {len(ue)-len(set(ue)):>4} "
              f"(max x{max(cu.values())})   "
              f"dn repeats {len(de)-len(set(de)):>4} (max x{max(cd.values())})"
              f"   up/dn collisions {len(collide)}")


if __name__ == "__main__":
    main()
