#!/usr/bin/env python3
"""Run a replicate experiment against a served CellGemma and save artifacts
in the same layout the existing analysis scripts expect.

    python3 run_replicates.py --base-url http://<ip>:8000/v1 \
        --tag-prefix rep --n 20 --out ./runs/consensus20

Writes per-sample text_<tag>.txt plus genes.json, so
analysis/verify_replicates.py reads the output with no changes.
"""
import argparse, json, os, sys
import numpy as np

from cellgemma_client import CellGemmaClient
import decoder as D

PANO = ("Drug name: Panobinostat\n"
        "Drug SMILES: Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1\n"
        "Concentration: 0.5 uM")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", required=True)
    p.add_argument("--api-key", default="EMPTY")
    p.add_argument("--dataset", default="tahoe")
    p.add_argument("--cell-idx", type=int, default=0)
    p.add_argument("--perturbation", default=PANO)
    p.add_argument("--n", type=int, default=5, help="replicates, in ONE request")
    p.add_argument("--batch", type=int, default=0,
                   help="split n into chunks this size if VRAM is tight (0=one request)")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--tag-prefix", default="rep")
    p.add_argument("--out", default="./runs/out")
    p.add_argument("--dedup", default="first", choices=["first", "last", "none"])
    p.add_argument("--no-decode", action="store_true",
                   help="skip stage 2; just save the text")
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    cg = CellGemmaClient(base_url=args.base_url, api_key=args.api_key)
    if not cg.health():
        sys.exit("endpoint not serving the model; check the pod")

    print("loading decoder + controls (CPU)...")
    dec, mean_deltas = D.load_decoder(args.dataset)
    controls_all = D.load_hf_json("controls_sample.json")
    genes, ctrl_expr, baseline = D.load_control_cell(
        controls_all, args.dataset, args.cell_idx, mean_deltas)
    prompt = D.build_prompt(args.perturbation, genes, ctrl_expr, baseline)
    print(f"prompt: {len(prompt):,} chars   panel: {len(genes):,} genes")

    # save inputs before the slow part, as the notebook does
    with open(f"{args.out}/prompt.txt", "w") as f:
        f.write(prompt)
    with open(f"{args.out}/genes.json", "w") as f:
        json.dump(genes, f)
    np.save(f"{args.out}/baseline.npy", baseline)
    np.save(f"{args.out}/ctrl_expr.npy", ctrl_expr)
    with open(f"{args.out}/config.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    chunks = ([args.batch] * (args.n // args.batch) +
              ([args.n % args.batch] if args.n % args.batch else [])) \
        if args.batch else [args.n]

    texts = []
    for ci, k in enumerate(chunks):
        print(f"generating chunk {ci+1}/{len(chunks)}, n={k} ...")
        texts += cg.generate(prompt, n=k, temperature=args.temperature,
                             max_tokens=args.max_tokens)

    for i, text in enumerate(texts, 1):
        tag = f"{args.tag_prefix}{i}"
        with open(f"{args.out}/text_{tag}.txt", "w") as f:
            f.write(text)
        toks = text.split()
        up = [t[1:].upper() for t in toks if t.startswith("+")]
        dn = [t[1:].upper() for t in toks if t.startswith("-")]
        print(f"  {tag}: up {len(up)}/{len(set(up))} uniq   "
              f"dn {len(dn)}/{len(set(dn))} uniq")
        if not args.no_decode:
            pred, lfc = D.reconstruct(text, genes, ctrl_expr, baseline,
                                      dec, dedup=args.dedup)
            np.save(f"{args.out}/predicted_expr_{tag}.npy", pred)
            np.save(f"{args.out}/predicted_lfc_{tag}.npy", lfc)

    print(f"\nwrote {len(texts)} replicates to {args.out}")
    print(f"now run:  python3 analysis/verify_replicates.py {args.out} "
          f"--tags {','.join(f'{args.tag_prefix}{i}' for i in range(1, len(texts)+1))}")


if __name__ == "__main__":
    main()
