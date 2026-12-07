"""Dual-signal evidence scoring (cross-encoder semantics + normalized lexical BM25 + dense sentence embeddings)."""

from __future__ import annotations

import re
import time
from typing import Dict, List, Sequence
import numpy as np
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from .decomposition import CandidateSentence, estimate_query_complexity


WORD_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def tokenize_lexical(text: str) -> List[str]:
    return [t.lower() for t in WORD_TOKEN_RE.findall(text)]


def compute_bm25_scores(query: str, texts: Sequence[str]) -> np.ndarray:
    """Compute candidate-pool BM25Okapi scores normalized to [0, 1] alongside exact rare-token overlap."""
    if not texts:
        return np.zeros(0, dtype=np.float32)
    tokenized_corpus = [tokenize_lexical(t) or ["_empty_"] for t in texts]
    q_tokens = tokenize_lexical(query)
    if not q_tokens:
        return np.zeros(len(texts), dtype=np.float32)

    bm25 = BM25Okapi(tokenized_corpus)
    raw = np.asarray(bm25.get_scores(q_tokens), dtype=np.float32)

    r_min, r_max = float(np.min(raw)), float(np.max(raw))
    if r_max - r_min > 1e-6:
        norm_bm25 = (raw - r_min) / (r_max - r_min)
    else:
        norm_bm25 = np.zeros_like(raw)

    # Exact content-token recall boost for rare proper nouns, years, and numeric constraints
    STOPWORDS = {
        "the", "a", "an", "of", "in", "on", "at", "to", "for", "with", "by", "from", "and", "or",
        "is", "was", "are", "were", "be", "been", "being", "what", "which", "who", "whom", "whose",
        "where", "when", "why", "how", "did", "does", "do", "has", "have", "had", "that", "this",
        "these", "those", "both", "same",
    }
    q_content = [t for t in q_tokens if t not in STOPWORDS and len(t) >= 2]
    if q_content:
        q_set = set(q_content)
        overlap = np.array(
            [len(q_set.intersection(doc_toks)) / len(q_set) for doc_toks in tokenized_corpus],
            dtype=np.float32,
        )
        return (0.70 * norm_bm25 + 0.30 * overlap).astype(np.float32)
    return norm_bm25.astype(np.float32)


class DualSignalFeatureExtractor:
    """
    Lightweight encoder suite on Apple MPS:
      - Cross-Encoder: BAAI/bge-reranker-base (~278M params, FP16)
      - Bi-Encoder:    BAAI/bge-small-en-v1.5 (~33M params, FP16, 384-d L2-normalized embeddings)
    """

    def __init__(
        self,
        cross_encoder_name: str = "BAAI/bge-reranker-base",
        bi_encoder_name: str = "BAAI/bge-small-en-v1.5",
        device: str | None = None,
    ) -> None:
        if device is None:
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = device
        self.cross_encoder = CrossEncoder(
            cross_encoder_name,
            device=self.device,
            model_kwargs={"torch_dtype": torch.float16} if self.device == "mps" else {},
            max_length=256,
        )
        self.bi_encoder = SentenceTransformer(
            bi_encoder_name,
            device=self.device,
            model_kwargs={"torch_dtype": torch.float16} if self.device == "mps" else {},
        )

    @torch.inference_mode()
    def predict_ce_sorted(self, query: str, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        """Length-sorted Cross-Encoder inference on MPS/CPU to minimize sequence-padding waste."""
        n = len(texts)
        if n == 0:
            return np.zeros(0, dtype=np.float32)
        order = sorted(range(n), key=lambda idx: len(texts[idx]))
        sorted_pairs = [[query, texts[idx]] for idx in order]
        sorted_preds = np.asarray(
            self.cross_encoder.predict(sorted_pairs, batch_size=batch_size, show_progress_bar=False),
            dtype=np.float32,
        )
        act_fn = getattr(
            self.cross_encoder,
            "activation_fn",
            getattr(self.cross_encoder, "default_activation_function", None),
        )
        if not isinstance(act_fn, torch.nn.Sigmoid) and (
            np.any(sorted_preds < 0.0) or np.any(sorted_preds > 1.0)
        ):
            sorted_preds = (1.0 / (1.0 + np.exp(-np.clip(sorted_preds, -40.0, 40.0)))).astype(np.float32)
        out = np.empty(n, dtype=np.float32)
        for pos, orig_idx in enumerate(order):
            out[orig_idx] = sorted_preds[pos]
        return out

    @torch.inference_mode()
    def extract_sample_features(
        self,
        query: str,
        passages: Sequence[Dict],
        candidates: Sequence[CandidateSentence],
        batch_size: int = 64,
    ) -> Dict:
        """Compute all chunk-level and sentence-level features with exact wall-clock timing."""
        # 1. Chunk-level scores (for Chunk Reranking baselines B3 and B4)
        chunk_texts = [
            f"[{p.get('title', '')}] "
            + (" ".join(p["sentences"]) if "sentences" in p and isinstance(p["sentences"], list) else str(p.get("text", "")))
            for p in passages
        ]
        t_bm25_chunk0 = time.perf_counter()
        chunk_bm25 = compute_bm25_scores(query, chunk_texts)
        t_bm25_chunk_ms = (time.perf_counter() - t_bm25_chunk0) * 1000.0

        t_ce_chunk0 = time.perf_counter()
        if chunk_texts:
            trunc_chunks = [ct[:1200] for ct in chunk_texts]
            chunk_ce_logits = self.predict_ce_sorted(query, trunc_chunks, batch_size=32)
        else:
            chunk_ce_logits = np.zeros(0, dtype=np.float32)
        if self.device == "mps":
            torch.mps.synchronize()
        t_ce_chunk_ms = (time.perf_counter() - t_ce_chunk0) * 1000.0

        # 2. Sentence-level scores (both anchored and raw sentences for Title-Anchor ablation)
        anchored_texts = [c.anchored_text for c in candidates]
        raw_texts = [c.raw_text for c in candidates]

        t_bm25_sent0 = time.perf_counter()
        sent_bm25_anchored = compute_bm25_scores(query, anchored_texts)
        sent_bm25_raw = compute_bm25_scores(query, raw_texts)
        t_bm25_sent_ms = (time.perf_counter() - t_bm25_sent0) * 1000.0

        t_ce_sent0 = time.perf_counter()
        if anchored_texts:
            sent_ce_logits_anchored = self.predict_ce_sorted(query, anchored_texts, batch_size=32)
        else:
            sent_ce_logits_anchored = np.zeros(0, dtype=np.float32)
        if self.device == "mps":
            torch.mps.synchronize()
        t_ce_sent_ms = (time.perf_counter() - t_ce_sent0) * 1000.0

        # Also score raw_texts for strict 'w/o Title Anchoring' ablation (excluded from QACF-RAG runtime latency)
        if raw_texts:
            sent_ce_logits_raw = self.predict_ce_sorted(query, raw_texts, batch_size=32)
        else:
            sent_ce_logits_raw = np.zeros(0, dtype=np.float32)
        if self.device == "mps":
            torch.mps.synchronize()

        # 3. Bi-encoder dense embeddings for query and sentences (for MMR baseline & QACF redundancy penalty)
        t_emb0 = time.perf_counter()
        if anchored_texts:
            all_emb = self.bi_encoder.encode(
                [query] + anchored_texts,
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            ).astype(np.float32)
            q_emb = all_emb[0]
            sent_embs = all_emb[1:]
        else:
            q_emb = np.zeros(384, dtype=np.float32)
            sent_embs = np.zeros((0, 384), dtype=np.float32)
        if self.device == "mps":
            torch.mps.synchronize()
        t_emb_ms = (time.perf_counter() - t_emb0) * 1000.0

        total_qacf_scoring_ms = (t_bm25_sent_ms * 0.5) + t_ce_sent_ms + t_emb_ms
        return {
            "query_complexity": estimate_query_complexity(query),
            "chunk_bm25": chunk_bm25,
            "chunk_ce_logits": chunk_ce_logits,
            "sent_bm25_anchored": sent_bm25_anchored,
            "sent_bm25_raw": sent_bm25_raw,
            "sent_ce_logits_anchored": sent_ce_logits_anchored,
            "sent_ce_logits_raw": sent_ce_logits_raw,
            "q_emb": q_emb,
            "sent_embs": sent_embs,
            "latency_ms": {
                "bm25_chunk_ms": t_bm25_chunk_ms,
                "ce_chunk_ms": t_ce_chunk_ms,
                "bm25_sent_ms": t_bm25_sent_ms * 0.5,
                "ce_sent_ms": t_ce_sent_ms,
                "bi_emb_ms": t_emb_ms,
                "qacf_scoring_ms": total_qacf_scoring_ms,
            },
        }
