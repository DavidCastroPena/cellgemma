"""Decompose a prediction into the free mean-delta hint and the model's own
contribution. No GPU, no model -- reads three .npy files written by predict().

    python3 baseline_vs_model.py RUNDIR --tag panobinostat

predicted_expr = baseline + residual
                 ^^^^^^^^   ^^^^^^^^
                 free,      from the model's gene ranking,
                 deterministic, stochastic
                 same every run

This asks which term carries the magnitude. If the free term dominates, rank
instability is a garnish on a stable number. If the residual dominates, the
instability IS the number.
"""
import argparse, json
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("rundir")
ap.add_argument("--tag", default="panobinostat")
ap.add_argument("--genes", default=None, help="gene json; default genes_<tag>.json")
a = ap.parse_args()
d = a.rundir

def pick(*names):
    from pathlib import Path
    for n in names:
        if (Path(d) / n).exists():
            return str(Path(d) / n)
    raise SystemExit(f"none of {names} found in {d}")

ctrl = np.load(pick(f"ctrl_expr_{a.tag}.npy", "ctrl.npy"))
base = np.load(pick(f"baseline_{a.tag}.npy", "baseline.npy"))
pred = np.load(pick(f"predicted_expr_{a.tag}.npy", "pred.npy"))
gf   = a.genes or pick(f"genes_{a.tag}.json", "genes.json")
genes = [g.upper() for g in json.load(open(gf))]
print(f"{len(genes):,} genes\n")

free  = base - ctrl      # the dataset-wide mean-delta hint, given for free
model = pred - base      # the model's own contribution
total = pred - ctrl      # what gets reported as the prediction

print("=== HOW MANY GENES EACH PART TOUCHES ===")
for nm, v in [("free hint (baseline-control)", free),
              ("model      (predicted-baseline)", model),
              ("total      (predicted-control)", total)]:
    n = int(np.count_nonzero(v))
    print(f"  {nm:34} {n:>6,} genes ({100*n/len(genes):>5.1f}%)")

print("\n=== HOW BIG EACH PART IS ===")
for nm, v in [("free hint ", free), ("model     ", model), ("total     ", total)]:
    nz = v[v != 0]
    print(f"  {nm} mean|.| {np.abs(v).mean():8.4f}   "
          f"L2 {np.linalg.norm(v):9.3f}   "
          f"mean|.| over nonzero {np.abs(nz).mean() if nz.size else 0:8.4f}")

print("\n=== THE SHARE QUESTION ===")
print("  Of the total predicted change from control, how much is the model's?")
print(f"    L2(model) / L2(total)      = {np.linalg.norm(model)/np.linalg.norm(total):.3f}")
print(f"    L2(free)  / L2(total)      = {np.linalg.norm(free)/np.linalg.norm(total):.3f}")
print(f"    sum|model| / sum|total|    = {np.abs(model).sum()/np.abs(total).sum():.3f}")

print("\n  Restricted to the genes the model actually moved:")
m = model != 0
print(f"    n = {m.sum():,}")
print(f"    mean|free hint| there      = {np.abs(free[m]).mean():.4f}")
print(f"    mean|model delta| there    = {np.abs(model[m]).mean():.4f}")
print(f"    ratio model/free           = {np.abs(model[m]).mean()/np.abs(free[m]).mean():.3f}")

print("\n=== DOES THE MODEL AGREE OR DISAGREE WITH THE HINT? ===")
both = (free != 0) & (model != 0)
same = int(np.sum(np.sign(free[both]) == np.sign(model[both])))
print(f"  genes where both are nonzero : {both.sum():,}")
print(f"    model pushes SAME direction as hint : {same:,} ({100*same/both.sum():.1f}%)")
print(f"    model pushes AGAINST the hint       : {both.sum()-same:,} "
      f"({100*(both.sum()-same)/both.sum():.1f}%)")
print(f"  corr(free, model) over those genes    : {np.corrcoef(free[both], model[both])[0,1]:+.3f}")

print("\n=== CONTROL-ONLY NULL ===")
print("  If you predicted 'nothing changes' (pred = control), how far off would")
print("  you be, versus predicting the free hint with no model at all?")
print(f"    L2(total change from control)        = {np.linalg.norm(total):.3f}")
print(f"    L2 if you just used the free hint    = {np.linalg.norm(free):.3f}")
print(f"    -> the hint alone recovers {100*np.linalg.norm(free)/np.linalg.norm(total):.1f}% of the")
print( "       reported change, in L2 terms, with no model involved.")
