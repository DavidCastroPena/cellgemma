# Running CellGemma on a free Colab T4
 
Setup notes and a working notebook for
[google/cellgemma-e4b](https://huggingface.co/google/cellgemma-e4b),
Google DeepMind's open model for predicting cellular responses to
perturbations, released 1 December 2026.
 
The published example does not run as-is on free hardware. This repo
documents what goes wrong and how to get past it.
 
---
 
## Quickstart
 
1. Upload `cellgemma_clean.ipynb` to [Colab](https://colab.research.google.com)
2. Runtime → Change runtime type → **T4 GPU**
3. Runtime → **Run all**
 
First run downloads ~15.5 GB of weights. Budget 15–20 minutes.
 
Outputs are written to `/content/drive/MyDrive/cellgemma/` so they survive a
runtime reset.
 
---
 
## What goes wrong, and how to fix it
 
### The auto-generated Hugging Face notebook is the wrong code
 
The model page's auto-generated snippet uses a plain
`pipeline("text-generation", ...)`. CellGemma is **non-conversational** — it
expects a strict five-part prompt. Feed it plain text and you get
confident-looking nonsense, with no error to tell you.
 
Use the code from the **Getting Started** section of the model card instead.
 
### A T4 cannot do bfloat16
 
The T4 is Turing architecture. `bfloat16` requires Ampere or newer. The
published example asks for bf16.
 
### 8B parameters at 16-bit does not fit in 15 GB
 
8 × 10⁹ params × 2 bytes ≈ **16 GB** of weights. A T4 has roughly 15 GB
usable. With `device_map="auto"`, accelerate silently offloads layers to
**disk**, and generation becomes unusably slow. The only sign is a warning
that is easy to scroll past:
 
```
Some parameters are on the meta device because they were offloaded to the disk.
```
 
**Fix: 4-bit quantization**, which brings it to roughly 4–5 GB.
 
```python
from transformers import BitsAndBytesConfig
 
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
 
Quantization shifts the numbers slightly. Fine for exploration; worth
declaring in anything quantitative.
 
To confirm it worked:
 
```python
print(torch.cuda.memory_allocated() / 1e9, "GB")
print(model.hf_device_map)   # no "disk" entries
```
 
### Colab wipes everything on reset
 
Save to Drive, not the local filesystem. The notebook mounts Drive and writes
all artifacts there.
 
### Save outputs under distinct names
 
The model card's example writes every run to the same filename, so a second
call silently overwrites the first. The notebook here tags each run.
 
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
 
- Two newlines after the preamble, the perturbation, and the Source block —
  but only **one** before `Target:`
- `Target: ` ends with a **trailing space**
- Gene names are **uppercased**, space-separated, highest expressed first
- Genes with zero expression are dropped before taking the top 1000
- The turn wrapper (`<bos><|turn>user ...`) is applied separately inside
  `generate()` — do not double-add it
- A full prompt runs to roughly 13,000 characters
 
Output is a ranked, interleaved list: `+GENE -GENE +GENE -GENE ...`, with
the up and down lists alternating by rank rather than coming in two blocks.
 
Note that `generate()` uses `do_sample=True, temperature=0.7`, so the output
is **not deterministic**. Repeated calls on the same prompt return different
gene lists.
 
---
 
## Repo contents
 
| File | What it is |
|---|---|
| `cellgemma_clean.ipynb` | Runs the two stock examples end to end on a T4, saving prompts, inputs and outputs to Drive |
 
Generated artifacts (`*.npy`, prompt and output text) are gitignored. Re-run
the notebook to regenerate them.
 
---
 
## Notes
 
A personal learning project. Not affiliated with or endorsed by any employer,
and not affiliated with Google DeepMind.
 
Corrections welcome — open an issue.
 
