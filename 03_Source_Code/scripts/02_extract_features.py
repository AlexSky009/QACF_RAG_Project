"""
Step 2: Offline Feature & Baseline Compression Pre-Extraction on Apple Silicon MPS
Extracts and caches for every Dev (300) and Test (1,500) sample:
  1. Discourse-anchored candidate sentences & exact Qwen2.5 token counts per sentence
  2. Chunk-level & sentence-level Cross-Encoder logits (BAAI/bge-reranker-base, FP16 MPS)
  3. Chunk-level & sentence-level normalized BM25 + lexical entity salience scores
  4. Sentence-level & query L2-normalized dense embeddings (BAAI/bge-small-en-v1.5, FP16 MPS)
  5. Official Microsoft LLMLingua-2 compressed contexts (rate=0.33) & per-query compression latency (ms)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import pickle
import sys
import time
from typing import Any, Dict, List

_HF_CACHE = Path.home() / ".cache" / "huggingface" / "hub"
if "HF_HUB_OFFLINE" not in os.environ:
    _has_cached = (_HF_CACHE / "models--BAAI--bge-reranker-base").exists() and (
        _HF_CACHE / "models--mlx-community--Qwen2.5-3B-Instruct-4bit"
    ).exists()
    if _has_cached:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
from tqdm import tqdm
from transformers import AutoTokenizer

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR / "03_Source_Code"))

from qacf_rag.decomposition import decompose_passages
from qacf_rag.scoring import DualSignalFeatureExtractor
from qacf_rag.selector import build_naive_rag_context


RAW_DIR = ROOT_DIR / "02_Datasets_and_Cache" / "raw_splits"
CACHE_DIR = ROOT_DIR / "02_Datasets_and_Cache" / "feature_cache"


def load_jsonl(path: Path) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def process_split(
    split_path: Path,
    out_pkl: Path,
    extractor: DualSignalFeatureExtractor,
    qwen_tokenizer: AutoTokenizer,
    llmlingua_compressor: Any = None,
    run_llmlingua: bool = True,
) -> None:
    samples = load_jsonl(split_path)
    cached_items: List[Dict] = []

    # Warmup MPS kernels once before timing
    if samples:
        w_cands = decompose_passages(samples[0]["passages"])
        _ = extractor.extract_sample_features(samples[0]["question"], samples[0]["passages"], w_cands)

    for row in tqdm(samples, desc=split_path.stem):
        candidates = decompose_passages(row["passages"], max_sentences_total=120)
        sent_tok_counts = [len(qwen_tokenizer.encode(c.anchored_text, add_special_tokens=False)) for c in candidates]
        feats = extractor.extract_sample_features(row["question"], row["passages"], candidates, batch_size=64)

        llmlingua_ctx = ""
        llmlingua_ms = 0.0
        if run_llmlingua and llmlingua_compressor is not None:
            naive_ctx = build_naive_rag_context(row["passages"])
            t_l0 = time.perf_counter()
            res = llmlingua_compressor.compress_prompt(
                naive_ctx,
                rate=0.33,
                force_tokens=["\n", "?", ".", "[", "]"],
            )
            if torch.backends.mps.is_available():
                torch.mps.synchronize()
            llmlingua_ms = (time.perf_counter() - t_l0) * 1000.0
            llmlingua_ctx = res["compressed_prompt"]

        cached_items.append(
            {
                "sample_id": row["sample_id"],
                "dataset": row["dataset"],
                "question": row["question"],
                "answers": row["answers"],
                "question_type": row["question_type"],
                "level": row["level"],
                "supporting_titles": row.get("supporting_titles", []),
                "passages": row["passages"],
                "candidates": candidates,
                "sent_tok_counts": sent_tok_counts,
                "features": feats,
                "llmlingua2_context": llmlingua_ctx,
                "llmlingua2_ms": llmlingua_ms,
            }
        )

    out_pkl.parent.mkdir(parents=True, exist_ok=True)
    with open(out_pkl, "wb") as wf:
        pickle.dump(cached_items, wf, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved {len(cached_items)} cached feature records -> {out_pkl} ({out_pkl.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-llmlingua", action="store_true", help="Skip LLMLingua-2 when B7 JSONL predictions are already cached")
    args = parser.parse_args()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Initializing DualSignalFeatureExtractor on {device} ...")
    extractor = DualSignalFeatureExtractor(device=device)
    qwen_tok = AutoTokenizer.from_pretrained("mlx-community/Qwen2.5-3B-Instruct-4bit")

    llmlingua_comp = None
    if not args.skip_llmlingua:
        from llmlingua import PromptCompressor
        print("Initializing Microsoft LLMLingua-2 compressor on MPS/CPU ...")
        llmlingua_comp = PromptCompressor(
            model_name="microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank",
            use_llmlingua2=True,
            device_map=device,
        )

    for ds in ("hotpotqa", "2wikimultihopqa", "triviaqa"):
        dev_in = RAW_DIR / f"{ds}_dev_100.jsonl"
        dev_out = CACHE_DIR / f"{ds}_dev_100_features.pkl"
        if not dev_out.exists():
            process_split(dev_in, dev_out, extractor, qwen_tok, llmlingua_comp, run_llmlingua=False)

        test_in = RAW_DIR / f"{ds}_test_500.jsonl"
        test_out = CACHE_DIR / f"{ds}_test_500_features.pkl"
        if not test_out.exists():
            process_split(test_in, test_out, extractor, qwen_tok, llmlingua_comp, run_llmlingua=not args.skip_llmlingua)

    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    print("All feature caches generated successfully!")


if __name__ == "__main__":
    main()
