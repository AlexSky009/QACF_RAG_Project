"""Context refinement, redundancy-penalized greedy selection, dynamic budgeting, and U-shaped block anchoring."""

from __future__ import annotations

from dataclasses import dataclass
import re
import time
from typing import Dict, List, Literal, Sequence
import numpy as np

from .decomposition import CandidateSentence


@dataclass
class QACFConfig:
    alpha: float = 0.75                # Dual-signal convex weight on passage-calibrated Cross-Encoder probability vs gated lexical salience
    beta: float = 0.35                 # Hinge-thresholded cross-sentence redundancy penalty coefficient
    dup_thresh: float = 0.76           # Intra-entity / fact-congruent semantic duplicate cosine hinge threshold theta_dup
    cross_dup_thresh: float = 0.90     # Disjoint-entity parallel-template safeguard cosine threshold theta_cross
    lex_congruence_tau: float = 0.50   # Content-token Jaccard threshold for cross-passage fact congruence
    bridge_weight: float = 0.38        # Cross-document entity-bridge propagation weight
    discourse_eta: float = 0.22        # Intra-passage local ±1 discourse neighbor smoothing weight
    gamma_0: float = 0.18              # Dev-calibrated base relative dynamic stopping threshold ratio
    lambda_c: float = 0.45             # Query-complexity & dispersion relaxation coefficient
    shortlist_kp: int = 16             # Hybrid BM25 U Bi-Encoder pre-filter top-Kp per channel
    min_sentences: int = 3             # Minimum retained evidence sentences (when available)
    max_sentences: int = 15            # Upper cap on retained evidence sentences
    max_tokens_budget: int = 740       # Upper safety cap on refined context tokens
    base_budget_ratio: float = 0.33    # Base adaptive context token budget fraction of retrieved pool
    comp_budget_slope: float = 0.12    # Additional budget fraction allocated to high-complexity queries
    fixed_sentence_count: int = 5      # Fixed sentence count used only when use_dynamic_budget=False
    use_title_anchor: bool = True      # Prepend [Document Title] anchor for entity grounding
    use_bridge_chaining: bool = True   # Enable cross-document entity-bridge score propagation
    use_entity_congruence: bool = True # Enable Entity-Congruent Hinge (EC-Hinge) parallel-predicate protection
    use_dynamic_budget: bool = True    # Enable query-complexity-aware dynamic stopping & token scaling
    reordering_mode: Literal["u_shaped", "descending", "document_order", "random"] = "u_shaped"
    random_seed: int = 42


CONTENT_STOPWORDS = {
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "with", "by", "from", "and", "or",
    "is", "was", "are", "were", "be", "been", "being", "as", "into", "that", "this", "which",
    "who", "whom", "whose", "where", "when", "his", "her", "its", "their", "he", "she", "it",
    "they", "also", "later", "first", "known", "born", "died",
}


def extract_content_tokens(text: str) -> set[str]:
    return {
        t.lower()
        for t in re.findall(r"[A-Za-z0-9]+", text)
        if len(t) >= 2 and t.lower() not in CONTENT_STOPWORDS
    }


COMMON_SHORT_TITLES = {
    "the", "and", "for", "are", "but", "not", "you", "all", "any", "can", "had", "her", "was",
    "one", "our", "out", "day", "get", "has", "him", "his", "how", "man", "new", "now", "old",
    "see", "two", "way", "who", "boy", "did", "its", "let", "put", "say", "she", "too", "use",
    "act", "age", "air", "art", "bad", "big", "car", "cut", "end", "era", "far", "few", "god",
    "law", "low", "may", "men", "off", "own", "red", "run", "sea", "set", "six", "sun", "ten",
    "top", "war", "win", "yes", "yet",
}


def _contains_whole_entity(haystack_low: str, entity_low: str) -> bool:
    """Match an entity surface form strictly at alphanumeric word boundaries."""
    if not entity_low or entity_low not in haystack_low:
        return False
    return re.search(rf"(?<![a-z0-9]){re.escape(entity_low)}(?![a-z0-9])", haystack_low) is not None


def _is_valid_bridge_title(tc_low: str) -> bool:
    if len(tc_low) < 3:
        return False
    if len(tc_low) == 3 and tc_low in COMMON_SHORT_TITLES:
        return False
    return True


def build_candidate_shortlist(
    candidates: Sequence[CandidateSentence],
    question: str,
    bm25_scores: np.ndarray,
    dense_sims: np.ndarray,
    shortlist_kp: int = 16,
    use_bridge_chaining: bool = True,
) -> List[int]:
    """
    Stage 1a: Two-stage hybrid lexical-dense candidate shortlisting with local neighbor
    and word-boundary title-bridge expansion prior to Cross-Encoder inference.
    """
    m = len(candidates)
    if shortlist_kp <= 0 or m <= shortlist_kp:
        return list(range(m))

    eff_kp = min(shortlist_kp, max(10, int(round(0.44 * m))))
    top_lex = set(np.argsort(bm25_scores)[::-1][:eff_kp].tolist())
    top_den = set(np.argsort(dense_sims)[::-1][:eff_kp].tolist())
    base_pool = top_lex.union(top_den)

    pre_score = 0.65 * np.clip(dense_sims, 0.0, 1.0) + 0.35 * bm25_scores
    top_pre = np.argsort(pre_score)[::-1][:5]

    # Preserve local ±1 intra-passage discourse neighbors around top-5 pre-scored anchors
    for idx in top_pre:
        idx_i = int(idx)
        if idx_i > 0 and candidates[idx_i - 1].doc_idx == candidates[idx_i].doc_idx:
            base_pool.add(idx_i - 1)
        if idx_i + 1 < m and candidates[idx_i + 1].doc_idx == candidates[idx_i].doc_idx:
            base_pool.add(idx_i + 1)

    # Pre-shortlist cross-document bridge entity candidates mentioned at word boundaries in top-4 anchors
    if use_bridge_chaining:
        pre_titles = {candidates[int(i)].title.lower().strip() for i in top_pre[:2]}
        pre_txt = " ".join(candidates[int(i)].raw_text.lower() for i in top_pre[:4])
        q_low = question.lower()
        for i, c in enumerate(candidates):
            tf = c.title.lower().strip()
            if tf in pre_titles:
                continue
            tc = re.sub(r"\s*\([^)]*\)", "", tf).strip()
            if _is_valid_bridge_title(tc) and not _contains_whole_entity(q_low, tc) and _contains_whole_entity(pre_txt, tc):
                base_pool.add(i)

    return sorted(base_pool)


def apply_u_shaped_reordering(
    items: Sequence,
    mode: Literal["u_shaped", "descending", "document_order", "random"] = "u_shaped",
    seed: int = 42,
) -> List:
    """
    Reorder ranked evidence units (passage-grouped blocks or sentences):
      - 'u_shaped': rank-1 at primacy boundary (front), rank-2 at recency boundary (end, adjacent to query),
                    rank-3 second from front, rank-4 second from end, placing lower-ranked units in the interior.
      - 'descending': keep greedy utility rank order (1, 2, ..., B).
      - 'document_order': restore original retrieval order.
      - 'random': deterministic pseudo-random permutation for positional bias ablation.
    """
    seq = list(items)
    n = len(seq)
    if n <= 2 or mode == "descending":
        return seq
    if mode == "document_order":
        return seq
    if mode == "random":
        rng = np.random.default_rng(seed + n * 13)
        perm = rng.permutation(n)
        return [seq[int(i)] for i in perm]

    left_half = [seq[i] for i in range(0, n, 2)]
    right_half = [seq[i] for i in range(1, n, 2)]
    right_half.reverse()
    return left_half + right_half


def format_sentences_as_context(
    candidates: Sequence[CandidateSentence],
    ordered_indices: Sequence[int],
    use_title_anchor: bool = True,
) -> str:
    lines: List[str] = []
    for idx in ordered_indices:
        c = candidates[idx]
        lines.append(c.anchored_text if use_title_anchor else c.raw_text)
    return "\n".join(lines)


def format_passage_grouped_blocks(
    candidates: Sequence[CandidateSentence],
    selected_indices: Sequence[int],
    use_title_anchor: bool = True,
    reordering_mode: Literal["u_shaped", "descending", "document_order", "random"] = "u_shaped",
    seed: int = 42,
) -> tuple[str, List[int]]:
    """
    Group selected sentences by parent passage (preserving intra-passage discourse reading order
    and emitting each [Title] anchor once per passage block), then apply U-shaped primacy-recency
    positioning across the ranked passage blocks.
    """
    if not selected_indices:
        return "", []

    if reordering_mode == "random":
        rng = np.random.default_rng(seed + sum(selected_indices))
        perm = [selected_indices[int(i)] for i in rng.permutation(len(selected_indices))]
        return format_sentences_as_context(candidates, perm, use_title_anchor=use_title_anchor), perm

    doc_groups: Dict[int, List[int]] = {}
    doc_best_rank: Dict[int, int] = {}
    for rank_pos, s_idx in enumerate(selected_indices):
        did = candidates[s_idx].doc_idx
        doc_groups.setdefault(did, []).append(s_idx)
        if did not in doc_best_rank:
            doc_best_rank[did] = rank_pos

    if reordering_mode == "document_order":
        sorted_docs = sorted(doc_groups.keys())
    else:
        sorted_docs = sorted(doc_groups.keys(), key=lambda d: doc_best_rank[d])

    ordered_docs = apply_u_shaped_reordering(sorted_docs, mode=reordering_mode, seed=seed)

    blocks: List[str] = []
    final_ordered_indices: List[int] = []
    for d in ordered_docs:
        s_list = sorted(doc_groups[d])
        final_ordered_indices.extend(s_list)
        body = " ".join(candidates[i].raw_text for i in s_list)
        if use_title_anchor:
            title = candidates[s_list[0]].title
            blocks.append(f"[{title}] {body}".strip())
        else:
            blocks.append(body.strip())

    return "\n".join(blocks), final_ordered_indices


def run_qacf_selection(
    candidates: Sequence[CandidateSentence],
    sent_token_counts: Sequence[int],
    features: Dict,
    cfg: QACFConfig,
    question: str = "",
) -> Dict:
    """Execute training-free QACF-RAG three-module context refinement."""
    t0 = time.perf_counter()
    m = len(candidates)
    if m == 0:
        return {
            "context": "",
            "selected_indices": [],
            "ordered_indices": [],
            "active_pool": [],
            "rel_scores": np.zeros(0, dtype=np.float32),
            "selection_ms": 0.0,
            "tau_dyn": 0.0,
            "effective_complexity": 0.0,
        }

    sent_embs = np.asarray(features["sent_embs"], dtype=np.float32)
    q_emb = np.asarray(features["q_emb"], dtype=np.float32)
    dense_sims = np.clip(sent_embs @ q_emb, -1.0, 1.0)
    bm25_scores = np.asarray(
        features["sent_bm25_anchored"] if cfg.use_title_anchor else features["sent_bm25_raw"],
        dtype=np.float32,
    )
    q_str = question or str(features.get("question_text", ""))

    # Module 1a: Two-stage hybrid lexical-dense candidate shortlisting
    active_pool = build_candidate_shortlist(
        candidates=candidates,
        question=q_str,
        bm25_scores=bm25_scores,
        dense_sims=dense_sims,
        shortlist_kp=cfg.shortlist_kp,
        use_bridge_chaining=(cfg.use_bridge_chaining and cfg.use_title_anchor),
    )

    # Module 1b: Calibrated Cross-Encoder probability evaluated strictly on active_pool
    # Note: sentence-transformers CrossEncoder(bge-reranker-base) outputs sigmoid-calibrated probabilities in (0, 1).
    raw_ce_all = np.clip(
        np.asarray(
            features["sent_ce_logits_anchored"] if cfg.use_title_anchor else features["sent_ce_logits_raw"],
            dtype=np.float32,
        ),
        0.0,
        1.0,
    )
    ce_prob = np.zeros(m, dtype=np.float32)
    if cfg.alpha > 0.0:
        ce_prob[active_pool] = raw_ce_all[active_pool]

    # Passage-level semantic coherence prior derived strictly from shortlisted sentences (zero extra CE calls)
    doc_max_ce: Dict[int, float] = {}
    if cfg.alpha > 0.0:
        for i in active_pool:
            did = candidates[i].doc_idx
            val = float(ce_prob[i])
            if val > doc_max_ce.get(did, 0.0):
                doc_max_ce[did] = val
    doc_prior = np.array([doc_max_ce.get(c.doc_idx, 0.0) for c in candidates], dtype=np.float32)

    sem_prob = 0.80 * ce_prob + 0.20 * doc_prior
    if cfg.alpha > 0.0:
        lex_gate = np.clip(sem_prob * 4.0, 0.15, 1.0)
        base_rel = cfg.alpha * sem_prob + (1.0 - cfg.alpha) * bm25_scores * lex_gate
    else:
        # Pure lexical ablation (alpha = 0.0): uses purely lexical BM25 + entity overlap without Cross-Encoder
        base_rel = bm25_scores.copy()

    # Local intra-passage discourse smoothing (±1 adjacent sentence inside the same document)
    eta = float(np.clip(cfg.discourse_eta, 0.0, 0.50))
    rel_scores = np.zeros(m, dtype=np.float32)
    for i in active_pool:
        prev_v = float(base_rel[i - 1]) if (i > 0 and candidates[i - 1].doc_idx == candidates[i].doc_idx) else 0.0
        next_v = float(base_rel[i + 1]) if (i + 1 < m and candidates[i + 1].doc_idx == candidates[i].doc_idx) else 0.0
        rel_scores[i] = (1.0 - eta) * base_rel[i] + eta * max(prev_v, next_v)

    # Cross-document entity-bridge propagation for multi-hop reasoning (word-boundary guarded)
    if cfg.use_bridge_chaining and cfg.use_title_anchor and cfg.bridge_weight > 0.0 and len(active_pool) >= 3:
        top3_local = np.argsort(rel_scores[active_pool])[::-1][:3]
        top3 = [active_pool[int(k)] for k in top3_local]
        anc_titles = {candidates[i].title.lower().strip() for i in top3[:2]}
        anc_txt = " ".join(candidates[i].raw_text.lower() for i in top3)
        q_low = q_str.lower()
        anc_emb = np.mean(sent_embs[top3[:2]], axis=0)
        anc_emb = anc_emb / (np.linalg.norm(anc_emb) + 1e-8)
        bridge_query = 0.45 * q_emb + 0.55 * anc_emb

        for i in active_pool:
            tf = candidates[i].title.lower().strip()
            if tf in anc_titles:
                continue
            tc = re.sub(r"\s*\([^)]*\)", "", tf).strip()
            if _is_valid_bridge_title(tc) and not _contains_whole_entity(q_low, tc) and _contains_whole_entity(anc_txt, tc):
                hop2_sim = max(0.0, float(sent_embs[i] @ bridge_query))
                rel_scores[i] = min(1.0, float(rel_scores[i]) + cfg.bridge_weight * (0.45 + 0.55 * hop2_sim))

    # Module 3a: Query-Complexity & Dispersion-Modulated Dynamic Stopping Budget
    sim_matrix = np.clip(sent_embs @ sent_embs.T, -1.0, 1.0)
    psi_q = float(features["query_complexity"])
    active_rels = rel_scores[active_pool]
    rel_max = float(np.max(active_rels)) if len(active_rels) > 0 else 0.0
    top_k_vals = np.sort(active_rels)[::-1][: min(8, len(active_pool))]
    dispersion = float(np.mean(top_k_vals) / (rel_max + 1e-6)) if len(top_k_vals) > 0 else 0.0
    effective_complexity = float(np.clip(0.55 * psi_q + 0.45 * max(0.0, (dispersion - 0.25) / 0.45), 0.0, 1.0))

    tau_dyn = cfg.gamma_0 * (1.0 - cfg.lambda_c * effective_complexity) * rel_max
    body_tok_counts = [max(4, int(t) - 4) for t in sent_token_counts]
    total_raw_tok = sum(body_tok_counts)
    dyn_token_cap = int(
        min(
            cfg.max_tokens_budget,
            max(310, (cfg.base_budget_ratio + cfg.comp_budget_slope * effective_complexity) * total_raw_tok),
        )
    )

    # Module 2: Entity-Congruent Hinge-Thresholded Diversity-Regularized Set Selection (EC-Hinge)
    selected: List[int] = []
    remaining = set(active_pool)
    running_hinge_excess = np.zeros(m, dtype=np.float32)
    accumulated_tokens = 0

    norm_titles = [
        re.sub(r"\s*\([^)]*\)", "", c.title.lower()).strip() if cfg.use_title_anchor else ""
        for c in candidates
    ]
    content_sets = [extract_content_tokens(c.raw_text) for c in candidates]

    def update_hinge_with_admitted(adm_idx: int) -> None:
        t_adm = norm_titles[adm_idx]
        w_adm = content_sets[adm_idx]
        for cand_i in remaining:
            cos_val = float(sim_matrix[cand_i, adm_idx])
            if cfg.use_entity_congruence and cfg.use_title_anchor:
                same_ent = (norm_titles[cand_i] == t_adm) and bool(t_adm)
                if not same_ent:
                    union_n = len(content_sets[cand_i] | w_adm)
                    jacc = (len(content_sets[cand_i] & w_adm) / union_n) if union_n > 0 else 0.0
                    same_ent = jacc >= cfg.lex_congruence_tau
                th = cfg.dup_thresh if same_ent else cfg.cross_dup_thresh
            else:
                th = cfg.dup_thresh
            if cos_val > th:
                exc = (cos_val - th) / max(1e-4, 1.0 - th)
                if exc > running_hinge_excess[cand_i]:
                    running_hinge_excess[cand_i] = exc

    target_max = cfg.max_sentences if cfg.use_dynamic_budget else min(cfg.fixed_sentence_count, len(active_pool))

    while remaining and len(selected) < target_max:
        best_idx = -1
        best_gain = -1e9
        for i in remaining:
            penalty = float(cfg.beta * running_hinge_excess[i]) if (selected and cfg.beta > 0.0) else 0.0
            gain = float(rel_scores[i] - penalty)
            if gain > best_gain:
                best_gain = gain
                best_idx = i

        if best_idx < 0:
            break

        if cfg.use_dynamic_budget and len(selected) >= cfg.min_sentences:
            if best_gain < tau_dyn:
                break
            if accumulated_tokens + body_tok_counts[best_idx] > dyn_token_cap:
                break

        selected.append(best_idx)
        remaining.remove(best_idx)
        accumulated_tokens += body_tok_counts[best_idx]
        update_hinge_with_admitted(best_idx)

        # Clause-boundary guard: attach trailing clause if sentence boundary split mid-clause
        if cfg.use_dynamic_budget and not candidates[best_idx].raw_text.rstrip().endswith((".", "!", "?", '"', "'", ")")):
            nxt = best_idx + 1
            if nxt < m and candidates[nxt].doc_idx == candidates[best_idx].doc_idx and nxt not in selected:
                selected.append(nxt)
                remaining.discard(nxt)
                accumulated_tokens += body_tok_counts[nxt]
                update_hinge_with_admitted(nxt)

    # Module 3b: Passage-Grouped U-Shaped Primacy-Recency Block Anchoring
    context_str, ordered = format_passage_grouped_blocks(
        candidates=candidates,
        selected_indices=selected,
        use_title_anchor=cfg.use_title_anchor,
        reordering_mode=cfg.reordering_mode,
        seed=cfg.random_seed,
    )
    sel_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "context": context_str,
        "selected_indices": selected,
        "ordered_indices": ordered,
        "active_pool": active_pool,
        "rel_scores": rel_scores,
        "selection_ms": sel_ms,
        "tau_dyn": tau_dyn,
        "effective_complexity": effective_complexity,
    }


# ==================== Standard Baseline Context Builders ====================


def build_naive_rag_context(passages: Sequence[Dict]) -> str:
    blocks = []
    for p in passages:
        title = p.get("title", "")
        body = " ".join(p["sentences"]) if "sentences" in p and isinstance(p["sentences"], list) else str(p.get("text", ""))
        blocks.append(f"[{title}] {body}".strip())
    return "\n\n".join(blocks)


def build_chunk_top_k_context(
    passages: Sequence[Dict],
    chunk_scores: Sequence[float],
    top_k: int = 4,
) -> str:
    if not passages:
        return ""
    order = np.argsort(np.asarray(chunk_scores))[::-1][: min(top_k, len(passages))]
    blocks = []
    for idx in order:
        p = passages[int(idx)]
        title = p.get("title", "")
        body = " ".join(p["sentences"]) if "sentences" in p and isinstance(p["sentences"], list) else str(p.get("text", ""))
        blocks.append(f"[{title}] {body}".strip())
    return "\n\n".join(blocks)


def build_fixed_ratio_sentence_context(
    candidates: Sequence[CandidateSentence],
    ce_logits: Sequence[float],
    ratio: float = 0.35,
    min_sents: int = 2,
) -> str:
    if not candidates:
        return ""
    k = max(min_sents, int(round(len(candidates) * ratio)))
    top_idx = np.argsort(np.asarray(ce_logits))[::-1][: min(k, len(candidates))]
    return format_sentences_as_context(candidates, [int(i) for i in top_idx], use_title_anchor=True)


def build_dense_mmr_sentence_context(
    candidates: Sequence[CandidateSentence],
    q_emb: np.ndarray,
    sent_embs: np.ndarray,
    ratio: float = 0.35,
    mmr_lambda: float = 0.70,
    min_sents: int = 2,
) -> str:
    """Classical Bi-Encoder Maximal Marginal Relevance (Carbonell & Goldstein, 1998) at matched static ratio."""
    m = len(candidates)
    if m == 0:
        return ""
    k = max(min_sents, int(round(m * ratio)))
    q_sims = sent_embs @ q_emb
    sim_mat = sent_embs @ sent_embs.T

    selected: List[int] = []
    remaining = set(range(m))
    max_sim = np.zeros(m, dtype=np.float32)
    while remaining and len(selected) < k:
        best_i = -1
        best_val = -1e9
        for i in remaining:
            val = float(mmr_lambda * q_sims[i] - (1.0 - mmr_lambda) * (max_sim[i] if selected else 0.0))
            if val > best_val:
                best_val = val
                best_i = i
        selected.append(best_i)
        remaining.remove(best_i)
        max_sim = np.maximum(max_sim, sim_mat[:, best_i])

    return format_sentences_as_context(candidates, selected, use_title_anchor=True)


def build_ce_mmr_sentence_context(
    candidates: Sequence[CandidateSentence],
    ce_logits: Sequence[float],
    sent_embs: np.ndarray,
    ratio: float = 0.35,
    mmr_lambda: float = 0.70,
    min_sents: int = 2,
) -> str:
    """
    Strong Cross-Encoder Maximal Marginal Relevance (CE-MMR) baseline:
    Uses calibrated BAAI/bge-reranker-base sentence probabilities for query relevance and
    BAAI/bge-small-en-v1.5 cosine similarity for unconditional linear diversity regularization
    at matched 35% sentence retention ratio.
    """
    m = len(candidates)
    if m == 0:
        return ""
    k = max(min_sents, int(round(m * ratio)))
    ce_probs = np.clip(np.asarray(ce_logits, dtype=np.float32), 0.0, 1.0)
    sim_mat = np.clip(sent_embs @ sent_embs.T, -1.0, 1.0)

    selected: List[int] = []
    remaining = set(range(m))
    max_sim = np.zeros(m, dtype=np.float32)
    while remaining and len(selected) < k:
        best_i = -1
        best_val = -1e9
        for i in remaining:
            val = float(mmr_lambda * ce_probs[i] - (1.0 - mmr_lambda) * (max_sim[i] if selected else 0.0))
            if val > best_val:
                best_val = val
                best_i = i
        selected.append(best_i)
        remaining.remove(best_i)
        max_sim = np.maximum(max_sim, sim_mat[:, best_i])

    return format_sentences_as_context(candidates, selected, use_title_anchor=True)


def build_hybrid_rrf_sentence_context(
    candidates: Sequence[CandidateSentence],
    ce_logits: Sequence[float],
    bm25_scores: Sequence[float],
    ratio: float = 0.35,
    rrf_k: int = 60,
    min_sents: int = 2,
) -> str:
    """
    Standard Hybrid Lexical-Semantic Reciprocal Rank Fusion (RRF, k0=60) sentence baseline:
    Fuses BAAI/bge-reranker-base ranks and BM25+overlap ranks without semantic gating,
    EC-Hinge redundancy filtering, or complexity-aware dynamic budgeting.
    """
    m = len(candidates)
    if m == 0:
        return ""
    k = max(min_sents, int(round(m * ratio)))
    ce_arr = np.asarray(ce_logits, dtype=np.float32)
    bm_arr = np.asarray(bm25_scores, dtype=np.float32)

    ce_order = np.argsort(ce_arr)[::-1]
    bm_order = np.argsort(bm_arr)[::-1]
    ce_rank = np.empty(m, dtype=np.float32)
    bm_rank = np.empty(m, dtype=np.float32)
    for rk, idx in enumerate(ce_order):
        ce_rank[int(idx)] = float(rk + 1)
    for rk, idx in enumerate(bm_order):
        bm_rank[int(idx)] = float(rk + 1)

    rrf_scores = 1.0 / (rrf_k + ce_rank) + 1.0 / (rrf_k + bm_rank)
    top_idx = np.argsort(rrf_scores)[::-1][: min(k, m)]
    return format_sentences_as_context(candidates, [int(i) for i in top_idx], use_title_anchor=True)
