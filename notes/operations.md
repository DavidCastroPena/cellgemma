# Running CellGemma on a rented GPU: what actually goes wrong

Written after two days of it. Every item below cost at least an hour.
Companion to `client/SETUP.md`, which is the short version that works.

## Use the vLLM image, not the PyTorch template

RunPod's PyTorch template looks like the flexible choice. It is the expensive
one. Installing vLLM into it produced, in order:

- `pip` refusing to uninstall a Debian-packaged `PyJWT` that has no `RECORD`
  file (`--ignore-installed PyJWT` gets past it)
- `vllm --version` dying with `AssertionError: duplicate template name` in
  `torch/_inductor/select_algorithm.py`, from a torch version mismatch, with
  doubled `torchaudio` `.so` files on disk
- the whole environment vanishing when the container was recreated

`vllm/vllm-openai:latest` has none of these. Pin the version for anything you
intend to reproduce — this work used **vLLM 0.36.0**.

Pass arguments to that image as *bare arguments*, not as a full command.
RunPod **appends** the start command to the image's entrypoint, so
`vllm serve google/cellgemma-e4b ...` becomes `vllm serve vllm serve ...` and
exits with code 2 on argparse. Exit code 1 means the server started and then
failed; exit code 2 means you broke the command line.

## The network volume is object storage, not a disk

The single fact that explains the most failures. `/workspace` is mounted
**FUSE.GEESEFS** — S3-style object storage with partial POSIX semantics. It
appears in the vLLM startup log as:

```
Filesystem type for checkpoints: FUSE.GEESEFS
Could not set the permissions ... Operation not permitted
```

Three separate failures, one cause:

| symptom | why |
|---|---|
| `pip` cache ownership warnings | no real file ownership |
| `python -m venv /workspace/venv` → `[Errno 1] Operation not permitted: Activate.ps1` | cannot set the permission bits a venv needs |
| `config.json is not a valid JSON file` / `JSONDecodeError: Expecting value: line 1 column 1` | **writes are not atomic** — a container killed mid-download leaves a zero-byte file that looks present and valid to every later run |

Consequences worth adopting:

- Build virtualenvs on the **container** filesystem (`/root/venv`), never on
  the volume. Accept that they vanish on container recreation; that is cheaper
  than debugging the alternative.
- When a cached download misbehaves in any way, **point `HF_HOME` at a fresh
  directory** rather than trying to repair it. A corrupt zero-byte file in the
  HuggingFace cache is invisible until something parses it, and
  `huggingface_hub` will not re-fetch a file that exists. `HF_HOME=/workspace/hf2`
  with a clean 14.4 GB download resolved a crash loop that looked, from the
  container logs alone, like an image problem.
- The volume itself is the thing worth keeping: a restarted pod with a warm
  cache serves in ~5 minutes instead of ~40.

## The 120-second proxy timeout

RunPod's HTTP ports are served through `<pod-id>-<port>.proxy.runpod.net`,
which sits behind Cloudflare. Cloudflare closes any connection whose origin has
sent **no bytes for 120 seconds**:

```
openai.InternalServerError: Error code: 524
The origin web server did not return a complete response within the
120-second Proxy Read Timeout window.
```

A non-streamed `n=5 × 8,192` generation is silent for roughly three minutes
while the GPU works normally, so it always dies. Nothing is wrong with the pod;
the proxy stopped waiting, and the aborted request wastes the GPU time.

Two fixes, in order of preference:

1. **Stream.** `client/cellgemma_client.py` does this by default. Same work,
   same duration, but tokens cross the wire continuously so the silence timer
   never expires.
2. **Expose the port as TCP** instead of HTTP. That gives a direct `ip:port`
   with no Cloudflare in the path and no timeout rule, at the cost of a port
   number that changes whenever the pod is recreated.

A patch applied in a notebook kernel will not help if generation runs in a
subprocess. `run_replicates.py` is a subprocess; the fix has to be in the file
on disk, which is why streaming now lives in the client itself.

## Keep the server alive after you close the terminal

A process started in RunPod's web terminal dies with the terminal.

```bash
nohup vllm serve google/cellgemma-e4b --max-model-len 16384 \
      --port 8000 --host 0.0.0.0 > /workspace/vllm.log 2>&1 &
```

## Pods get reclaimed

An idle stopped pod does not hold its GPU. Coming back to a stopped A40 after a
few hours, the card was gone. RunPod offers "automatically migrate your Pod
data" — take it; the network volume and its model cache come across, and only
the pod ID changes. Everything keyed to the old ID (the proxy URL in
particular) must be updated.

Billing runs while the pod is *running*, including while you configure it and
while it sits idle between experiments — $0.60/hr for an A40 is $14.40/day for
nothing. Stop it between sessions. All the analysis in `analysis/` is CPU-only
and deliberately so.

## Batching is free, so use it

vLLM shares one prefill of the ~13,000-character prompt across all samples in a
request:

```
Running: 5 reqs    Prefix cache hit rate: 89.3%    GPU KV cache usage: 1-2.4%
```

Five replicates cost 2.9 minutes, barely more than one. KV cache usage under
3% means `n=20` fits comfortably on a single A40. Request replicates as `n=k`
in one call, never as k sequential calls.

## Colab Enterprise does not help

`google.colab.drive.mount` raises `not supported in Colab Enterprise`, and the
custom-GCE-VM path fails identically. If a Drive-mounted workflow matters,
staying on consumer Colab as a thin client against a remote endpoint — which is
what `notebooks/03_runpod_client_and_test_a.ipynb` does — is simpler than
migrating it.
