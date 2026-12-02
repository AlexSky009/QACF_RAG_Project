"""Apple Silicon MLX Small Language Model (SLM) deterministic inference & latency/memory profiler."""

from __future__ import annotations

import gc
import time
from typing import Dict, Optional
import mlx.core as mx
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler


SYSTEM_PROMPT_RAG = (
    "You are a precise factual question-answering assistant. "
    "Based on the provided context (and general knowledge if needed), output ONLY the exact concise answer "
    "(entity, name, date, number, or 'yes'/'no' ONLY when the question is a yes/no question), with no explanation."
)

SYSTEM_PROMPT_NORAG = (
    "You are a precise factual question-answering assistant. "
    "Output ONLY the exact concise answer "
    "(entity, name, date, number, or 'yes'/'no' ONLY when the question is a yes/no question), with no explanation."
)


class MLXEdgeSLMRunner:
    """Deterministic (temperature=0.0) inference wrapper for quantized SLMs via Apple MLX."""

    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        self.model, self.tokenizer = load(model_id)
        self.greedy_sampler = make_sampler(temp=0.0)

    def build_prompt(self, question: str, context: Optional[str] = None) -> str:
        if context is not None and context.strip():
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT_RAG},
                {
                    "role": "user",
                    "content": f"Context:\n{context}\n\nQuestion: {question}\nAnswer:",
                },
            ]
        else:
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT_NORAG},
                {"role": "user", "content": f"Question: {question}\nAnswer:"},
            ]
        if hasattr(self.tokenizer, "apply_chat_template"):
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        if context:
            return f"{SYSTEM_PROMPT_RAG}\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer:"
        return f"{SYSTEM_PROMPT_NORAG}\n\nQuestion: {question}\nAnswer:"

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        return len(self.tokenizer.encode(text))

    def answer_question(
        self,
        question: str,
        context: Optional[str] = None,
        max_new_tokens: int = 32,
    ) -> Dict:
        prompt_str = self.build_prompt(question, context=context)
        prompt_tokens = len(self.tokenizer.encode(prompt_str))

        if hasattr(mx, "reset_peak_memory"):
            mx.reset_peak_memory()
        elif hasattr(mx.metal, "reset_peak_memory"):
            mx.metal.reset_peak_memory()

        t0 = time.perf_counter()
        response = generate(
            self.model,
            self.tokenizer,
            prompt=prompt_str,
            max_tokens=max_new_tokens,
            sampler=self.greedy_sampler,
            verbose=False,
        )
        mx.eval()
        gen_ms = (time.perf_counter() - t0) * 1000.0

        if hasattr(mx, "get_peak_memory"):
            peak_gb = mx.get_peak_memory() / (1024 ** 3)
        elif hasattr(mx.metal, "get_peak_memory"):
            peak_gb = mx.metal.get_peak_memory() / (1024 ** 3)
        else:
            peak_gb = 0.0

        return {
            "prediction": response.strip(),
            "prompt_tokens": prompt_tokens,
            "gen_ms": gen_ms,
            "peak_memory_gb": peak_gb,
        }

    def close(self) -> None:
        del self.model
        del self.tokenizer
        gc.collect()
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
        elif hasattr(mx.metal, "clear_cache"):
            mx.metal.clear_cache()
