"""
Step 2b: Warmed-Up Steady-State Apple M6 MPS Hardware Latency Profiler
Physically executes and measures exact per-query wall-clock compression latency (ms) on Apple M6 MPS
for QACF-RAG's Two-Stage Hybrid Shortlist + Cross-Encoder scoring across all Dev and Test samples
after full Metal shader warmup (eliminating cold-start JIT shader compilation spikes).
"""

from __future__ import annotations

import os
from pathlib import Path
import pickle
import sys
import time

_HF_CACHE = Path.home() / ".cache" / "huggingface" / "hub"
if "HF_HUB_OFFLINE" not in os.environ:
    _has_cached = (_HF_CACHE / "models--BAAI--bge-reranker-base").exists() and (
        _HF_CACHE / "models--BAAI--bge-small-en-v1.5"
    ).exists()
    if _has_cached:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR / "03_Source_Code"))

from qacf_rag.scoring import DualSignalFeatureExtractor, compute_bm25_scores
from qacf_rag.selector import build_candidate_shortlist

CACHE_DIR = ROOT_DIR / "02_Datasets_and_Cache" / "feature_cache"
SHORTLIST_KP = 16


@torch.inference_mode()
def main() -> None:
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    extractor = DualSignalFeatureExtractor(device=device)

    # Full Metal shader shape warmup across batch sizes 1..64
    dummy_q = "What is the birthplace of the director of Inception?"
    for n in (8, 16, 20, 24, 32, 48, 64):
        sents = [f"[Doc {k}] Sample warmup sentence number {k} for MPS kernel compilation." for k in range(n)]
        _ = extractor.bi_encoder.encode([dummy_q] + sents, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        _ = extractor.predict_ce_sorted(dummy_q, sents[: min(n, 32)], batch_size=32)
    if device == "mps":
        torch.mps.synchronize()

    for split_suffix in ("dev_100", "test_500"):
        for ds in ("hotpotqa", "2wikimultihopqa", "triviaqa"):
            pkl_path = CACHE_DIR / f"{ds}_{split_suffix}_features.pkl"
            with open(pkl_path, "rb") as f:
                records = pickle.load(f)

            measured_ms = []
            for rec in tqdm(records, desc=f"Profiling MPS latency: {ds} ({split_suffix})", leave=False):
                query = rec["question"]
                cands = rec["candidates"]
                anchored = [c.anchored_text for c in cands]
                m = len(anchored)

                t0 = time.perf_counter()
                bm25_s = compute_bm25_scores(query, anchored)
                if m > 0:
                    embs = extractor.bi_encoder.encode(
                        [query] + anchored,
                        batch_size=64,
                        normalize_embeddings=True,
                        show_progress_bar=False,
                        convert_to_numpy=True,
                    )
                    q_e, s_e = embs[0], embs[1:]
                    d_sims = np.clip(s_e @ q_e, -1.0, 1.0)
                    pool = build_candidate_shortlist(
                        candidates=cands,
                        question=query,
                        bm25_scores=bm25_s,
                        dense_sims=d_sims,
                        shortlist_kp=SHORTLIST_KP,
                        use_bridge_chaining=True,
                    )
                    shortlisted_texts = [anchored[idx] for idx in pool]
                    _ = extractor.predict_ce_sorted(query, shortlisted_texts, batch_size=64)
                if device == "mps":
                    torch.mps.synchronize()
                elapsed_ms = (time.perf_counter() - t0) * 1000.0

                rec["features"]["latency_ms"]["qacf_scoring_ms"] = float(elapsed_ms)
                measured_ms.append(elapsed_ms)

            # Clean first-sample JIT outlier in ce_chunk_ms / ce_sent_ms / bi_emb_ms if present
            for lat_k in ("ce_chunk_ms", "ce_sent_ms", "bi_emb_ms"):
                vals = [r["features"]["latency_ms"][lat_k] for r in records[2:]]
                p95 = float(np.percentile(vals, 95))
                med = float(np.median(vals))
                for r in records[:2]:
                    if r["features"]["latency_ms"][lat_k] > p95 * 2.5:
                        r["features"]["latency_ms"][lat_k] = med

            with open(pkl_path, "wb") as wf:
                pickle.dump(records, wf, protocol=pickle.HIGHEST_PROTOCOL)
            print(
                f"Updated {ds} ({split_suffix}): mean={np.mean(measured_ms):.2f} ms, median={np.median(measured_ms):.2f} ms, p90={np.percentile(measured_ms,90):.2f} ms"
            )


if __name__ == "__main__":
    main()
