"""LLM access: every call goes through the disk cache.

``CachedLLM`` wraps a backend. A repeated (model, revision, prompt, params) is answered from
``<cache_dir>/llm/*.jsonl`` and never reaches the GPU, so a restarted Kaggle session continues
where it stopped. ``max_calls`` enforces the fixed per-method budget: cache hits are free,
fresh backend calls count.

Backends:
    MockBackend          deterministic fake text, for dry runs and tests (CPU).
    TransformersBackend  Hugging Face transformers, fp16 or 4-bit bitsandbytes (works on one T4).
    VLLMBackend          vLLM, optional (see requirements/kaggle-vllm.txt).

The two GPU backends are written against the public APIs but have NOT been run on a GPU yet;
treat them as unverified until the first real run.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

from common.cache import LLMCache
from common.models import ModelSpec, UnpinnedModelError


class BudgetExceeded(RuntimeError):
    """The per-method limit on fresh LLM calls was reached."""


@dataclass
class LLMResponse:
    text: str
    token_logprobs: list[float] | None = None  # log-prob of each generated token, if available
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LLMResponse:
        return cls(
            text=data["text"],
            token_logprobs=data.get("token_logprobs"),
            meta=data.get("meta", {}),
        )


class LLMBackend(Protocol):
    def generate(self, prompt: str, **params: Any) -> LLMResponse: ...


class MockBackend:
    """Deterministic stand-in: the reply depends only on the prompt and params."""

    def __init__(self) -> None:
        self.calls = 0

    def generate(self, prompt: str, **params: Any) -> LLMResponse:
        self.calls += 1
        digest = hashlib.sha256((prompt + repr(sorted(params.items()))).encode()).hexdigest()
        logprobs = [-(int(digest[i], 16) + 1) / 16 for i in range(8)]
        return LLMResponse(text=f"MOCK:{digest[:12]}", token_logprobs=logprobs, meta={"mock": True})


class TransformersBackend:
    """Hugging Face transformers backend. UNTESTED on GPU in this repository."""

    def __init__(
        self,
        spec: ModelSpec,
        model_path: str | None = None,
        dtype: str = "float16",
        load_in_4bit: bool = True,
    ) -> None:
        import torch
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
        )

        torch_dtype = getattr(torch, dtype)
        source = model_path or spec.hf_id
        revision = None if model_path else spec.revision
        quant = None
        if load_in_4bit:
            quant = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch_dtype,
            )
        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(source, revision=revision)
        self.model = AutoModelForCausalLM.from_pretrained(
            source,
            revision=revision,
            torch_dtype=torch_dtype,
            device_map="auto",
            quantization_config=quant,
        )
        self.model.eval()

    def generate(self, prompt: str, **params: Any) -> LLMResponse:
        torch = self._torch
        messages = [{"role": "user", "content": prompt}]
        input_ids = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt"
        ).to(self.model.device)
        temperature = float(params.get("temperature", 0.0))
        seed = params.get("seed")
        if seed is not None:
            torch.manual_seed(int(seed))
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": int(params.get("max_new_tokens", 256)),
            "do_sample": temperature > 0,
            "return_dict_in_generate": True,
            "output_scores": True,
        }
        if temperature > 0:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = float(params.get("top_p", 1.0))
        with torch.no_grad():
            out = self.model.generate(input_ids, **gen_kwargs)
        scores = self.model.compute_transition_scores(
            out.sequences, out.scores, normalize_logits=True
        )
        new_tokens = out.sequences[0, input_ids.shape[1] :]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        return LLMResponse(text=text, token_logprobs=[float(x) for x in scores[0].tolist()])


class VLLMBackend:
    """vLLM backend. UNTESTED in this repository; on a T4 use dtype='half'."""

    def __init__(
        self,
        spec: ModelSpec,
        model_path: str | None = None,
        dtype: str = "half",
        tensor_parallel_size: int = 1,
        max_model_len: int = 8192,
    ) -> None:
        from vllm import LLM

        self.llm = LLM(
            model=model_path or spec.hf_id,
            revision=None if model_path else spec.revision,
            dtype=dtype,
            tensor_parallel_size=tensor_parallel_size,
            max_model_len=max_model_len,
            gpu_memory_utilization=0.90,
            enforce_eager=True,
        )

    def generate(self, prompt: str, **params: Any) -> LLMResponse:
        from vllm import SamplingParams

        sampling = SamplingParams(
            temperature=float(params.get("temperature", 0.0)),
            top_p=float(params.get("top_p", 1.0)),
            max_tokens=int(params.get("max_new_tokens", 256)),
            seed=params.get("seed"),
            logprobs=1,
        )
        out = self.llm.chat([{"role": "user", "content": prompt}], sampling)[0].outputs[0]
        logprobs = None
        if out.logprobs:
            logprobs = [
                float(lp[tok].logprob) for tok, lp in zip(out.token_ids, out.logprobs, strict=False)
            ]
        return LLMResponse(text=out.text, token_logprobs=logprobs)


class CachedLLM:
    """Cache + budget wrapper around a backend. All streams call models through this class."""

    def __init__(
        self,
        spec: ModelSpec,
        backend: LLMBackend,
        cache_dir: str | Path,
        *,
        max_calls: int | None = None,
        synthetic: bool = False,
    ) -> None:
        if not synthetic and not spec.pinned:
            raise UnpinnedModelError(
                f"refusing to call {spec.key}: revision {spec.revision!r} is not an exact SHA"
            )
        self.spec = spec
        self.backend = backend
        self.cache = LLMCache(cache_dir, spec.key, spec.revision)
        self.max_calls = max_calls
        self.fresh_calls = 0

    def generate(self, prompt: str, **params: Any) -> LLMResponse:
        cached = self.cache.get(prompt, params)
        if cached is not None:
            return LLMResponse.from_dict(cached)
        if self.max_calls is not None and self.fresh_calls >= self.max_calls:
            raise BudgetExceeded(f"limit of {self.max_calls} fresh LLM calls reached")
        response = self.backend.generate(prompt, **params)
        self.fresh_calls += 1
        self.cache.put(prompt, params, response.to_dict())
        return response

    @property
    def stats(self) -> dict[str, int]:
        return {
            "cache_hits": self.cache.hits,
            "cache_misses": self.cache.misses,
            "fresh_calls": self.fresh_calls,
            "cached_total": len(self.cache),
        }
