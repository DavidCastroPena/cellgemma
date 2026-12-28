# Getting off Colab in about 20 minutes

Serve the model once on a rented GPU, then drive it from anywhere — a laptop, a
script, or a Colab notebook with no GPU runtime at all. Everything in
`analysis/` stays CPU-only.

Verified 27 Dec 2026 on RunPod. For the failure modes behind each choice here,
see `notes/operations.md`.

## 1. Pod

RunPod → Deploy. An **A40 48GB** at ~$0.60/hr is enough and was what this work
used; any 48 GB card works. The 15.46 GB of weights fit in 24 GB, but batching
replicates needs headroom for concurrent KV caches, and batching is where the
speed comes from.

Attach a **Network Volume** (~50 GB) first. Without one every new pod
re-downloads 15.5 GB.

Container image: **`vllm/vllm-openai:latest`**.

> Use that image, not the PyTorch template. Installing vLLM into the PyTorch
> template costs hours in dependency conflicts and the environment does not
> survive a container restart. Pin a version for reproducible work — this used
> vLLM **0.36.0**.

Set, under the template's overrides:

| field | value |
|---|---|
| HTTP port | `8000` |
| env `HF_HOME` | `/workspace/hf` — cache on the volume, not the container |
| start command | *bare arguments only*, see below |

```
--model google/cellgemma-e4b --max-model-len 16384 --port 8000 --host 0.0.0.0
```

> RunPod **appends** the start command to the image entrypoint. Writing
> `vllm serve google/cellgemma-e4b ...` produces `vllm serve vllm serve ...`
> and the container exits with code 2.

## 2. Wait for it to serve

First start downloads ~14.4 GB; later starts are near-instant thanks to the
volume. Watch the container log for:

```
Application startup complete.
```

Then confirm from outside the pod — a "Running" status does not mean it is
serving:

```bash
curl https://<pod-id>-8000.proxy.runpod.net/v1/models
```

> If the model fails to load with `config.json is not a valid JSON file`, a
> killed container left a zero-byte file in the cache. Do not try to repair it.
> Point `HF_HOME` at a fresh directory (`/workspace/hf2`) and let it re-download.

## 3. Drive it

```bash
pip install openai safetensors huggingface_hub numpy
```

```python
from cellgemma_client import CellGemmaClient

cg = CellGemmaClient(base_url="https://<pod-id>-8000.proxy.runpod.net/v1")
assert cg.health()

texts = cg.generate(prompt, n=5, temperature=0.7)   # 5 replicates, ONE request
```

`n=5` shares a single prefill of the ~13,000-character prompt and decodes
concurrently: 2.9 minutes for five samples on an A40, barely more than one.
Request replicates as `n=k`, never as k sequential calls.

Streaming is on by default and you want it. A non-streamed request sends no
bytes for the whole generation, and RunPod's proxy sits behind Cloudflare,
which closes any connection silent for 120 seconds — so a non-streamed `n=5`
reliably dies with **HTTP 524** while the GPU is working normally. Pass
`stream=False` only on a direct `ip:port` with no proxy in between.

## 4. Replicates end to end

```bash
python3 client/run_replicates.py \
    --base-url https://<pod-id>-8000.proxy.runpod.net/v1 \
    --cell-idx 0 --n 5 --out <outdir> --tag-prefix rep
```

Writes `prompt.txt`, `genes.json`, `baseline.npy`, `ctrl_expr.npy`,
`config.json`, and per-replicate `text_rep*.txt` plus decoded `.npy`. Then,
with no GPU:

```bash
python3 analysis/verify_replicates.py <outdir> --tags rep1,rep2,rep3,rep4,rep5
```

Expect UP ≈ 0.549 and DOWN ≈ 0.757 on Tahoe cell 0 with Panobinostat. Those are
the reproduction gate: they match the original Colab/L4 run to about one
percent, so hitting them means the client is byte-equivalent to the notebook and
later results are comparable to the published ones.

Run `--help` before assuming a flag name. argparse converts hyphens to
underscores, so the code reads `args.cell_idx` while the flag is `--cell-idx`.

## 5. Stop the pod

Billing runs while the pod is *running*, configuration and idle time included.
An A40 left up overnight is $14.40. Stop it between sessions — the volume and
its model cache persist, and a restart serves in about five minutes.

An idle stopped pod does not hold its GPU. If the card is gone when you return,
accept RunPod's offer to migrate the pod data; only the pod ID changes, which
means the proxy URL above changes with it.
