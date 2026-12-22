"""Stage 2: the ExpressionDecoder, standalone and CPU-only.

An endpoint gives you the +GENE/-GENE text. It does NOT give you magnitudes:
the decoder is a separate per-dataset MLP with its own safetensors weights.
It is small, so it runs on your laptop in milliseconds.

The ExpressionDecoder class is copied VERBATIM from the notebook so the maths
is identical. The thing that changed is reconstruct(), which had a bug.

The bug
-------
The notebook's parse_genes() does not deduplicate, so a gene emitted twice
produced two decoder rows with different `rank` features, and then

    residual_vec[idxs] = deltas          # duplicate indices -> LAST write wins

silently gave the gene the effect size of its final occurrence. Measured on
rep1-rep5: ~150 UP and ~435 DOWN genes per run, i.e. 21% of the DOWN list.

`dedup` controls this:
    "first" -- keep each gene's first (best) rank. Correct. Default.
    "last"  -- reproduce the notebook's behaviour exactly, bug included.
               Use this to reproduce the original writeup's numbers.
    "none"  -- emit every occurrence and let NumPy overwrite. Identical to
               "last" in effect; kept so the failure mode is nameable.
"""
from __future__ import annotations

import json

import numpy as np
import safetensors.torch
import torch
from huggingface_hub import hf_hub_download
from torch import nn

MODEL_ID = "google/cellgemma-e4b"


def load_hf_json(filename: str):
    with open(hf_hub_download(MODEL_ID, filename), encoding="utf-8") as f:
        return json.load(f)


class ExpressionDecoder(nn.Module):
    """Verbatim from the model card / notebook. Do not modify."""

    def __init__(self, input_dim, hidden_dims, max_exp_arg=88.0):
        super().__init__()
        self.input_dim = input_dim
        self.max_exp_arg = max_exp_arg
        self.bn0 = nn.BatchNorm1d(input_dim + 1)
        layers, d = [self.bn0], input_dim + 1
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(self, features, control_expression):
        eps, ctrl = 1e-6, control_expression.view(-1, 1)
        x = self.mlp(torch.cat([features, ctrl], dim=1))
        ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
        exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
        neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
        return torch.where(x > 0, x, neg_delta) + eps


def load_decoder(name: str):
    cfg = load_hf_json(f"decoders/{name}/config.json")
    decoder = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
    weights = hf_hub_download(MODEL_ID, f"decoders/{name}/model.safetensors")
    decoder.load_state_dict(safetensors.torch.load_file(weights))
    mean_deltas = load_hf_json(f"decoders/{name}/mean_delta_global.json")
    return decoder.eval(), mean_deltas


def parse_genes(text: str, gene_to_idx: dict, dedup: str = "first"):
    """Split output into (up, down), in rank order, filtered to the panel."""
    toks = text.split()
    up = [t[1:].upper() for t in toks if t.startswith("+")]
    down = [t[1:].upper() for t in toks if t.startswith("-")]
    up = [g for g in up if g in gene_to_idx]
    down = [g for g in down if g in gene_to_idx]

    if dedup == "first":
        def keep(seq):
            seen, out = set(), []
            for g in seq:
                if g not in seen:
                    seen.add(g)
                    out.append(g)
            return out
        up, down = keep(up), keep(down)
    elif dedup == "last":
        def keep(seq):
            last = {}
            for i, g in enumerate(seq):
                last[g] = i
            return [g for g in sorted(last, key=last.get)]
        up, down = keep(up), keep(down)
    elif dedup != "none":
        raise ValueError(f"dedup must be first/last/none, got {dedup!r}")
    return up, down


def reconstruct(text, genes, ctrl_expr, baseline, decoder, dedup="first"):
    """Return (predicted_expr, predicted_lfc)."""
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    up, down = parse_genes(text, gene_to_idx, dedup=dedup)

    residual_vec = np.zeros_like(baseline)
    if up or down:
        task_oh = [0.0] * 7 + [1.0]          # mean_global residual task
        feats, ctrl_vals, idxs = [], [], []
        for is_up, g_list in ((1.0, up), (0.0, down)):
            for rank, g in enumerate(g_list):
                idx = gene_to_idx[g]
                feats.append([is_up, float(rank), float(len(up)),
                              float(len(down))] + task_oh)
                ctrl_vals.append(baseline[idx])
                idxs.append(idx)

        if len(set(idxs)) != len(idxs):
            n_dup = len(idxs) - len(set(idxs))
            print(f"  warning: {n_dup} duplicate gene indices reaching the "
                  f"decoder (dedup={dedup!r}); later rows overwrite earlier")

        with torch.no_grad():
            deltas = decoder(torch.tensor(feats), torch.tensor(ctrl_vals))
        residual_vec[idxs] = deltas.cpu().numpy().flatten()

    predicted_expr = baseline + residual_vec
    return predicted_expr, predicted_expr - ctrl_expr


# ---------------------------------------------------------------- prompt side
PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)


def load_control_cell(controls_all, dataset: str, cell_idx: int, mean_deltas):
    controls = controls_all[dataset]
    genes = [g.upper() for g in controls["genes"]]
    cell = controls["cells"][cell_idx]
    ctrl_expr = np.array(cell["expression"], dtype=np.float32)
    md = {k.upper(): float(v) for k, v in mean_deltas.items()}
    mean_vec = np.array([md[g] for g in genes], dtype=np.float32)
    baseline = np.maximum(0.0, ctrl_expr + mean_vec)
    return genes, ctrl_expr, baseline


def top_genes(v, genes, k: int = 1000) -> str:
    ranked = [genes[i] for i in np.argsort(v)[::-1] if v[i] > 0]
    return " ".join(ranked[:k])


def build_prompt(perturbation_text, genes, ctrl_expr, baseline) -> str:
    return (
        f"{PREAMBLE}\n\n{perturbation_text}\n\n"
        f"Source: {top_genes(ctrl_expr, genes)}\n\n"
        f"Mean Global prediction: {top_genes(baseline, genes)}\n"
        "Target: "
    )
