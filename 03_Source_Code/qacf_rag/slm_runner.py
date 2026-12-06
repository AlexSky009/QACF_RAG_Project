"""Apple Silicon MLX Small Language Model (SLM) deterministic inference & latency/memory profiler,
with automatic cross-platform PyTorch/Transformers fallback on Linux/CUDA/CPU systems."""

from __future__ import annotations

import gc
import time
from typing import Dict, Optional

try:
    import mlx.core as mx
    from mlx_lm import generate as mlx_generate, load as mlx_load
    from mlx_lm.sample_utils import make_sampler
    HAS_MLX = True
except ImportError:
    mx = None
    HAS_MLX = False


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

# Automatic mapping from MLX 4-bit repo IDs to standard HuggingFace Transformers IDs when running on non-Apple-Silicon
PYTORCH_FALLBACK_MAP = {
    "mlx-community/Qwen2.5-1.5B-Instruct-4bit": "Qwen/Qwen2.5-1.5B-Instruct",
    "mlx-community/Qwen2.5-3B-Instruct-4bit": "Qwen/Qwen2.5-3B-Instruct",
    "mlx-community/Qwen2.5-7B-Instruct-4bit": "Qwen/Qwen2.5-7B-Instruct",
    "mlx-community/Llama-3.2-3B-Instruct-4bit": "meta-llama/Llama-3.2-3B-Instruct",
}


class MLXEdgeSLMRunner:
    """Deterministic (temperature=0.0) inference wrapper for quantized SLMs via Apple MLX (with PyTorch fallback)."""

    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        self.use_mlx = HAS_MLX
        self._call_count = 0
        if self.use_mlx:
            if hasattr(mx, "set_cache_limit"):
                mx.set_cache_limit(512 * 1024 * 1024)
            elif hasattr(mx.metal, "set_cache_limit"):
                mx.metal.set_cache_limit(512 * 1024 * 1024)
            self.model, self.tokenizer = mlx_load(model_id)
            self.greedy_sampler = make_sampler(temp=0.0)
        else:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            hf_id = PYTORCH_FALLBACK_MAP.get(model_id, model_id)
            self._torch = torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = torch.float16 if self.device == "cuda" else torch.float32
            self.tokenizer = AutoTokenizer.from_pretrained(hf_id)
            self.model = AutoModelForCausalLM.from_pretrained(hf_id, torch_dtype=dtype).to(self.device)
            self.model.eval()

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

        if self.use_mlx:
            self._call_count += 1
            if self._call_count % 32 == 0:
                if hasattr(mx, "clear_cache"):
                    mx.clear_cache()
                elif hasattr(mx.metal, "clear_cache"):
                    mx.metal.clear_cache()
            if hasattr(mx, "reset_peak_memory"):
                mx.reset_peak_memory()
            elif hasattr(mx.metal, "reset_peak_memory"):
                mx.metal.reset_peak_memory()

            t0 = time.perf_counter()
            response = mlx_generate(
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
        else:
            torch = self._torch
            if self.device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            inputs = self.tokenizer(prompt_str, return_tensors="pt").to(self.device)
            t0 = time.perf_counter()
            with torch.inference_mode():
                out_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            if self.device == "cuda":
                torch.cuda.synchronize()
            gen_ms = (time.perf_counter() - t0) * 1000.0
            new_tokens = out_ids[0][inputs["input_ids"].shape[1]:]
            response = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
            peak_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if self.device == "cuda" else 0.0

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
        if self.use_mlx:
            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
            elif hasattr(mx.metal, "clear_cache"):
                mx.metal.clear_cache()
        elif hasattr(self, "_torch") and self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()
