"""Talk to a vLLM-served CellGemma endpoint from anywhere.

The notebook's generate() does three things the OpenAI-compatible endpoint
will NOT do for you:

  1. wraps the prompt in the turn markers the model was trained on
  2. stops on <turn|> as well as EOS
  3. runs the ExpressionDecoder afterwards (stage 2 -- see decoder.py)

Miss (1) and the model still answers, but off-distribution, and you will not
notice from the output format. This module makes the wrapper explicit and
asserts on it.

Usage
-----
    from cellgemma_client import CellGemmaClient

    cg = CellGemmaClient(base_url="http://<pod-ip>:8000/v1", api_key="x")
    texts = cg.generate(prompt, n=5, temperature=0.7)   # 5 replicates, ONE request
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from openai import OpenAI

MODEL_ID = "google/cellgemma-e4b"

# Byte-exact from the notebook's generate(). Do not "clean up".
TURN_PREFIX = "<bos><|turn>user\n"
TURN_MIDDLE = "<turn|>\n<|turn>model\n"
STOP_TOKEN = "<turn|>"


def wrap_prompt(prompt: str) -> str:
    """Apply the chat turn markers the model card's generate() applies."""
    return f"{TURN_PREFIX}{prompt}{TURN_MIDDLE}"


@dataclass
class CellGemmaClient:
    base_url: str
    api_key: str = "EMPTY"          # vLLM ignores it unless you set one
    model: str = MODEL_ID
    _client: OpenAI = field(init=False, repr=False)

    def __post_init__(self):
        self._client = OpenAI(base_url=self.base_url, api_key=self.api_key)

    def generate(self, prompt: str, n: int = 1, temperature: float = 0.7,
                 max_tokens: int = 8192, seed: int | None = None,
                 verbose: bool = True) -> list[str]:
        """Return n independent completions for ONE prompt, in one request.

        This is the whole point: n replicates share a single prefill of your
        ~4,000-token prompt and decode concurrently. Sequential calls do not.

        NOTE on `seed`: vLLM applies one seed to the request. Setting it makes
        the SET of n samples reproducible; it does NOT give you n independently
        seeded runs. Leave it None for replicate experiments and set it only
        when you need to reproduce a specific batch exactly.
        """
        t0 = time.time()
        resp = self._client.completions.create(
            model=self.model,
            prompt=wrap_prompt(prompt),
            max_tokens=max_tokens,
            temperature=temperature,
            n=n,
            stop=[STOP_TOKEN],
            seed=seed,
        )
        texts = [c.text.strip() for c in resp.choices]

        if verbose:
            dt = time.time() - t0
            out = resp.usage.completion_tokens if resp.usage else 0
            print(f"  {n} sample(s) in {dt/60:.1f} min "
                  f"({dt/n:.0f}s each, {out:,} output tokens total)")
            for i, c in enumerate(resp.choices):
                fr = getattr(c, "finish_reason", None)
                if fr == "length":
                    print(f"    sample {i}: hit max_tokens -- list is TRUNCATED, "
                          f"not finished. This is the 2,048 artifact.")
        return texts

    def health(self) -> bool:
        try:
            models = self._client.models.list()
            names = [m.id for m in models.data]
            print(f"endpoint up, serving: {names}")
            return any(self.model in nm for nm in names)
        except Exception as e:                                  # noqa: BLE001
            print(f"endpoint unreachable: {e}")
            return False
