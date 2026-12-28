# CellGemma: where the predicted numbers come from

[google/cellgemma-e4b](https://huggingface.co/google/cellgemma-e4b) is Google
DeepMind's open model for predicting how cells respond to drugs, released
1 December 2026. It emits a ranked list of genes (`+GENE -GENE ...`) and a
small decoder turns each gene's **rank** into an effect size.

This repo measures two things about that pipeline and finds they compose
badly:

1. Rank is unstable. Two runs of a byte-identical prompt agree on 55% of
   up-regulated genes.
2. Rank is almost the whole answer. 95% of the predicted change comes from
   the model's ranked list, not from the free baseline it is given.

So the unstable term is the signal, not noise around a stable estimate.

Everything here is reproducible from saved output. The analysis scripts need
no GPU and no model download.

---

## Findings

### Rank error is proportional to rank

Five replicates of Panobinostat on one Tahoe control cell. Identical prompt,
`temperature=0.7`, only the sampling seed differed.

| | overlap between runs | stable core |
|---|---|---|
| up-regulated | 0.555 | 820 of ~1,896 unique genes |
| down-regulated | 0.766 | 1,176 of ~1,613 unique genes |

Chance overlap for lists this size is about 0.05, so both are well above
random. Upregulation is consistently noisier than downregulation.

Binning rank spread by rank shows no stability cliff. Spread grows roughly
linearly with rank throughout, about 0.78 × rank for up and 0.50 × rank for
down (least-squares through the origin). The model places a gene within about a factor of two of its rank,
anywhere in the list.

**Practical rule: rank differences mean something only when two genes are
separated by more than about 2× in rank.** #5 against #40 is real. #200
against #300 is noise.

The top 50 is *less* stable than the full list (0.487 vs 0.555). At the worst
pair, only 27 of 50 top up-genes matched.

### The model, not the baseline, produces the magnitude

`predicted_expr = baseline + residual`. The baseline is free: the control cell
plus a stored dataset-wide average. The residual comes from the ranked list
and is resampled every run.

| | genes touched | L2 | mean size where nonzero |
|---|---|---|---|
| free baseline | 14,273 (72%) | 1.161 | 0.0044 |
| model residual | 3,182 (16%) | 6.022 | 0.0612 |

The model contributes 95% of the change by L2, 80% by L1. It also pushes
against the baseline 44% of the time, correlation +0.24. It is not amplifying
the average response.

Two consequences. Instability is not a rounding error on a stable number; it
generates nearly all the magnitude. And 84% of the output vector carries no
model opinion at all — for 16,538 of 19,720 genes the prediction is a constant.

Single run. Replication across all five replicates is pending.

### Three corrections to the first writeup

- The 2,048-gene cap is the `max_new_tokens=8192` budget, not an output
  format. Every run emitted exactly 4,096 signed tokens with no EOS. Zero
  variance across sampled runs is the giveaway.
- The stable-core denominator should be unique genes, not emitted tokens. The
  model repeats itself, and repeats down-genes three times as often (21% of
  slots vs 7%).
- `reconstruct()` lets a repeated gene overwrite its own effect size.
  `parse_genes()` does not deduplicate, so a gene emitted twice produces two
  decoder rows, and `residual_vec[idxs] = deltas` keeps only the last. About
  435 down-genes per run.

Verified clean: every emitted gene is inside the 19,720-gene panel. No
out-of-panel hallucination.

---

## Reproduce it without a GPU

The analysis reads saved model output. No weights, no inference, no CUDA.

```bash
pip install numpy
python3 analysis/verify_replicates.py <dir with text_rep*.txt and genes.json>
python3 analysis/baseline_vs_model.py <same dir> --tag panobinostat
```

`verify_replicates.py` recomputes every overlap, core size, rank-spread bin
and chance baseline above. `baseline_vs_model.py` recomputes the
decomposition. `test_a_analyze.py` compares within-cell against across-cell
replicate overlap with a permutation test.

Two more CPU-only scripts decide an experiment before it costs anything:

```bash
python3 experiments/test_a_preflight.py      # are the control cells even distinguishable?
python3 experiments/test_a_select_cells.py   # which cells should a cell-identity test use?
```

The pre-flight found cells 0–3 differ at Source Jaccard 0.476, so a
cell-identity test can detect something. The selector swept all 100 control
cells and picked 18 and 70, more distinguishable than the default choice and
at matched sequencing depth. Depth matters: of the ten cells most distant from
the anchor, every one that failed the depth filter was shallower, so
"most different" quietly means "most poorly sequenced" unless you screen
for it.

---

## What's here

```
notebooks/01_setup_t4_4bit.ipynb      get the model running on free Colab
notebooks/02_replicates_l4_bf16.ipynb the L4 run behind results/01 and 02
notebooks/03_runpod_client_and_test_a.ipynb
                                      the A40/vLLM run, annotated throughout
client/                               serve once, drive it from anywhere
analysis/                             CPU only, re-derives every number
experiments/                          pre-flight and cell selection
experiments/archive/                  superseded or answered elsewhere, with reasons
notes/                                how to read the results, and what breaks
results/                              findings
```

| Script | GPU | What it does |
|---|---|---|
| `analysis/verify_replicates.py` | no | re-derives the variance results |
| `analysis/baseline_vs_model.py` | no | splits a prediction into baseline vs model |
| `experiments/test_a_preflight.py` | no | can a cell-identity test detect anything |
| `experiments/test_a_select_cells.py` | no | picks cells for it |
| `analysis/test_a_analyze.py` | no | within-cell vs across-cell overlap, permutation test |
| `client/run_replicates.py` | remote | batched replicates against an endpoint |

Generation now goes through `client/run_replicates.py --cell-idx`; the old
GPU-local Test A script is in `experiments/archive/` with an explanation.

### Two configurations

`01` is 4-bit NF4 on a T4, which is how you get the model running at all.
`02` is full bf16 on an L4 and produced `results/01` and `results/02`.
Quantization shifts the numbers, so the quantitative work was redone
unquantized. `03` is a rented A40 served by vLLM, with Colab reduced to a
client holding no model at all — the setup for that is `client/SETUP.md`, and
`notes/operations.md` records what goes wrong on rented hardware.

The 01→02 results replicate on the 02→03 stack swap to about one percent,
across a different GPU, precision path and inference engine. Details in
`results/01_decoding_variance.md`.

The T4 setup guide below is kept because it is the wall most people hit first.

---

## Running it on a free Colab T4

Upload `notebooks/01_setup_t4_4bit.ipynb`, set Runtime → T4 GPU, Run all.
First run downloads ~15.5 GB. Outputs go to `/content/drive/MyDrive/cellgemma/`
so they survive a runtime reset.

### The auto-generated Hugging Face notebook is the wrong code

The model page's snippet uses a plain `pipeline("text-generation", ...)`.
CellGemma is non-conversational and expects a strict five-part prompt. Feed it
plain text and you get confident-looking nonsense with no error. Use the code
from the Getting Started section of the model card.

### A T4 cannot do bfloat16

T4 is Turing. `bfloat16` needs Ampere or newer. The published example asks for
bf16.

### 8B parameters at 16-bit does not fit in 15 GB

8 × 10⁹ params × 2 bytes is about 16 GB of weights against roughly 15 GB
usable. With `device_map="auto"`, accelerate silently offloads layers to disk
and generation becomes unusably slow. The only sign is a warning that is easy
to scroll past:

```
Some parameters are on the meta device because they were offloaded to the disk.
```

Fix with 4-bit quantization, which brings it to roughly 4–5 GB:

```python
bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, quantization_config=bnb, device_map={"": 0}
).eval()
```

Confirm it worked:

```python
print(torch.cuda.memory_allocated() / 1e9, "GB")
print(model.hf_device_map)   # no "disk" entries
```

Quantization shifts the numbers. Fine for exploration, worth declaring in
anything quantitative.

### Other traps

`transformers` now wants `dtype=`, not `torch_dtype=`. Colab wipes everything
on reset, so write to Drive. The model card's example writes every run to the
same filename, so a second call silently overwrites the first; the notebooks
here tag each run.

---

## The prompt format

Reconstructed from `build_prompt` in the model card:

```
<PREAMBLE>

<perturbation_text>

Source: GENE1 GENE2 GENE3 ...        (top 1000 expressed, highest first)

Mean Global prediction: GENE1 ...    (top 1000 of the baseline)
Target: 
```

Details that matter if you rebuild it:

- Two newlines after the preamble, the perturbation and the Source block, but
  only one before `Target:`
- `Target: ` ends with a trailing space
- Gene names are uppercased, space-separated, highest expressed first
- Genes with zero expression are dropped before taking the top 1000
- The turn wrapper (`<bos><|turn>user ...`) is applied inside `generate()`,
  not in the prompt. Do not double-add it
- A full prompt runs to roughly 13,000 characters

The `Source:` block contains gene names only. No expression values. All
quantitative information about the cell is carried by position in the list.
Rank goes in, rank comes out, magnitudes are synthesised at the end from
position.

Output is interleaved rather than two blocks: `+GENE -GENE +GENE -GENE ...`,
alternating by rank.

`generate()` uses `do_sample=True, temperature=0.7`, so output is not
deterministic. This is the subject of the first finding above.

---

## Status

Done: decoding variance, the baseline decomposition, three corrections,
pre-flight and cell selection for a cell-identity test.

Next: replicate the decomposition across all five runs (no GPU needed), then
a cell-identity test on cells 18 and 70, then a consensus curve measuring how
many generations are needed before a rank is trustworthy.

---

## Notes

A personal learning project. Not affiliated with or endorsed by any employer,
and not affiliated with Google DeepMind.

Corrections welcome, open an issue.
