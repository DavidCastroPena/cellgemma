# Getting off Colab in about 20 minutes

## 1. Pod

RunPod → Deploy → pick **L40S 48GB** (the card that lets you batch; an L4's
24 GB fits the 15.46 GB model but leaves no room for concurrent KV caches).

Before deploying, create a **Network Volume** (~50 GB) and attach it. Without
one, every new pod re-downloads 15.5 GB of weights.

Template: any `vllm/vllm-openai` image, or the PyTorch template and install
vLLM yourself. Expose port 8000.

## 2. Serve

On the pod:

```bash
export HF_HOME=/workspace/hf          # cache on the network volume
vllm serve google/cellgemma-e4b \
    --max-model-len 16384 \
    --port 8000 \
    --host 0.0.0.0
```

First start downloads the weights; later starts are instant because of the
volume. Confirm with `curl localhost:8000/v1/models`.

## 3. Drive the thing from your laptop

```bash
pip install openai numpy torch safetensors huggingface_hub
python3 run_replicates.py \
    --base-url http://<POD_IP>:<MAPPED_PORT>/v1 \
    --n 5 --tag-prefix rep --out ./runs/smoke
```

Start with `--n 5` and compare against the original Colab run before trusting
anything. Then `--n 20` for the consensus curve.

If 20 concurrent 8K-token sequences is too much for the card, use
`--batch 5` to split into chunks — still four requests instead of twenty.

## Things that will bite you

**`/v1/completions`, never `/v1/chat/completions`.** The repo has no chat
template. The client uses the right one.

**The turn wrapper.** vLLM will not add `<bos><|turn>user…` for you. The
client does it; `wrap_prompt()` is the only place it's defined.

**Context ceiling.** 16,384 tokens total. Your prompt is ~4,000, leaving
~12,000 for output — about 3,000 genes per direction. You can test past the
2,048 truncation, but not far past it.

**`finish_reason == "length"`** means the list was cut off, not finished. The
client prints a warning when it happens. That is the 2,048 artifact, and now
you can see it per-sample instead of inferring it.

**Stop the pod when you're done.** Billed per second while running; the
volume persists so you lose nothing.

## Cost

L40S around $0.79/hr. The whole remaining program — Test A, Test B, and the
n=20 consensus run — is a couple of evenings, call it $10.
