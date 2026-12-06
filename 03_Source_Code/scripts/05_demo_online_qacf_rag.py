"""
Step 5 (Optional Online Demo): Co-Resident End-to-End QACF-RAG Inference Pipeline
Runs genuine single-process online QACF-RAG (decomposition + two-stage MPS encoders +
EC-Hinge selection + quantized SLM generation) directly on raw_splits/*.jsonl without
requiring pre-extracted .pkl caches, reporting accuracy, wall-clock latency breakdown,
and co-resident memory footprint.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

_HF_CACHE = Path.home() / ".cache" / "huggingface" / "hub"
if "HF_HUB_OFFLINE" not in os.environ:
    _has_cached = (_HF_CACHE / "models--BAAI--bge-reranker-base").exists()
    if _has_cached:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR / "03_Source_Code"))

from qacf_rag.decomposition import decompose_passages, estimate_query_complexity
from qacf_rag.metrics import evaluate_prediction
from qacf_rag.scoring import DualSignalFeatureExtractor, compute_bm25_scores
from qacf_rag.selector import QACFConfig, build_candidate_shortlist, run_qacf_selection
from qacf_rag.slm_runner import MLXEdgeSLMRunner


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description="Run true online co-resident QACF-RAG inference.")
    parser.add_argument("--dataset", default="hotpotqa", choices=["hotpotqa", "2wikimultihopqa", "triviaqa"])
    parser.add_argument("--num-samples", type=int, default=20)
    parser.add_argument("--model", default="mlx-community/Qwen2.5-3B-Instruct-4bit")
    args = parser.parse_args()

    cal_path = ROOT_DIR / "04_Experimental_Results_and_Logs" / "logs" / "dev_hyperparameter_calibration.json"
    cfg = QACFConfig(**json.loads(cal_path.read_text(encoding="utf-8"))["selected_config"])

    split_path = ROOT_DIR / "02_Datasets_and_Cache" / "raw_splits" / f"{args.dataset}_test_500.jsonl"
    with open(split_path, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for _, line in zip(range(args.num_samples), f) if line.strip()]

    extractor = DualSignalFeatureExtractor()
    runner = MLXEdgeSLMRunner(args.model)

    # Warmup encoders & SLM
    w_cands = decompose_passages(rows[0]["passages"])
    _ = extractor.bi_encoder.encode(["warmup"] + [c.anchored_text for c in w_cands[:16]], show_progress_bar=False)
    _ = extractor.cross_encoder.predict([["warmup", c.anchored_text] for c in w_cands[:16]], show_progress_bar=False)
    _ = runner.answer_question("Warmup?", context="Warmup context.", max_new_tokens=8)
    if extractor.device == "mps":
        torch.mps.synchronize()

    ems, f1s, toks, comp_lats, gen_lats = [], [], [], [], []
    for r in rows:
        t0 = time.perf_counter()
        query = r["question"]
        cands = decompose_passages(r["passages"], max_sentences_total=120)
        tok_fn = getattr(runner.tokenizer, "_tokenizer", runner.tokenizer)
        sent_toks = [len(tok_fn.encode(c.anchored_text, add_special_tokens=False)) for c in cands]
        anchored = [c.anchored_text for c in cands]
        m = len(anchored)
        bm25_s = compute_bm25_scores(query, anchored)
        embs = extractor.bi_encoder.encode(
            [query] + anchored, batch_size=64, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True
        ).astype(np.float32)
        q_e, s_e = embs[0], embs[1:]
        d_sims = np.clip(s_e @ q_e, -1.0, 1.0)
        pool = build_candidate_shortlist(
            cands, query, bm25_s, d_sims, shortlist_kp=cfg.shortlist_kp, use_bridge_chaining=cfg.use_bridge_chaining
        )
        ce_logits = np.full(m, -20.0, dtype=np.float32)
        if pool:
            preds = extractor.predict_ce_sorted(query, [anchored[idx] for idx in pool], batch_size=64)
            for idx, val in zip(pool, preds):
                ce_logits[idx] = val
        if extractor.device == "mps":
            torch.mps.synchronize()
        feats = {
            "query_complexity": estimate_query_complexity(query),
            "sent_bm25_anchored": bm25_s,
            "sent_bm25_raw": bm25_s,
            "sent_ce_logits_anchored": ce_logits,
            "sent_ce_logits_raw": ce_logits,
            "q_emb": q_e,
            "sent_embs": s_e,
            "latency_ms": {"qacf_scoring_ms": 0.0},
        }
        sel = run_qacf_selection(cands, sent_toks, feats, cfg, question=query)
        comp_ms = (time.perf_counter() - t0) * 1000.0

        out = runner.answer_question(query, context=sel["context"], max_new_tokens=20)
        ev = evaluate_prediction(out["prediction"], r["answers"])
        ems.append(ev["em"])
        f1s.append(ev["f1"])
        toks.append(out["prompt_tokens"])
        comp_lats.append(comp_ms)
        gen_lats.append(out["gen_ms"])

    mps_gb = torch.mps.current_allocated_memory() / (1024 ** 3) if extractor.device == "mps" else 0.0
    slm_gb = out["peak_memory_gb"]
    print(
        f"[Online QACF-RAG | {args.dataset} (N={len(rows)})] "
        f"EM={np.mean(ems):.2f}% | F1={np.mean(f1s):.2f}% | AvgTokens={np.mean(toks):.1f} | "
        f"T_comp={np.mean(comp_lats):.1f}ms + T_gen={np.mean(gen_lats):.1f}ms = T_total={np.mean(comp_lats)+np.mean(gen_lats):.1f}ms | "
        f"SLM_Mem={slm_gb:.2f}GB + MPS_Enc_Mem={mps_gb:.2f}GB = {slm_gb+mps_gb:.2f}GB co-resident"
    )
    runner.close()


if __name__ == "__main__":
    main()
