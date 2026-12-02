"""Discourse-anchored sentence decomposition and query complexity feature extraction."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Dict, List, Sequence


ABBREV_PATTERN = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|Mt|vs|etc|Inc|Ltd|Co|Corp|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec|U\.S|U\.K|No|Vol|pp|Fig|Eq|al)\.$",
    re.IGNORECASE,
)

SENT_SPLIT_REGEX = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'\(\[])")


@dataclass
class CandidateSentence:
    sent_id: int
    doc_idx: int
    sent_idx_in_doc: int
    title: str
    raw_text: str
    anchored_text: str


def split_into_sentences(text: str, max_words_per_unit: int = 80) -> List[str]:
    """Abbreviation-aware sentence splitter with length safeguard for long semicolon/list clauses."""
    cleaned = " ".join(text.replace("\r", " ").replace("\n", " ").split()).strip()
    if not cleaned:
        return []
    raw_parts = SENT_SPLIT_REGEX.split(cleaned)
    merged: List[str] = []
    buf = ""
    for part in raw_parts:
        part = part.strip()
        if not part:
            continue
        if buf:
            candidate = f"{buf} {part}"
            if ABBREV_PATTERN.search(buf) or len(buf.split()) < 4:
                buf = candidate
                continue
            merged.append(buf)
            buf = part
        else:
            buf = part
    if buf:
        merged.append(buf)

    # Safeguard against abnormally long unpunctuated web tables/lists in TriviaQA
    final_units: List[str] = []
    for s in merged:
        words = s.split()
        if len(words) <= max_words_per_unit:
            if sum(ch.isalnum() for ch in s) >= 3:
                final_units.append(s)
        else:
            for start in range(0, len(words), max_words_per_unit):
                chunk = " ".join(words[start : start + max_words_per_unit]).strip()
                if sum(ch.isalnum() for ch in chunk) >= 3:
                    final_units.append(chunk)
    return final_units


def decompose_passages(
    passages: Sequence[Dict],
    max_sentences_total: int = 120,
) -> List[CandidateSentence]:
    """
    Convert retrieved passages into discourse-anchored sentence candidates.
    Each passage dict contains {'title': str, 'sentences': Optional[List[str]], 'text': str}.
    """
    candidates: List[CandidateSentence] = []
    sid = 0
    for d_idx, p in enumerate(passages):
        title = str(p.get("title", f"Document {d_idx + 1}")).strip() or f"Document {d_idx + 1}"
        if "sentences" in p and isinstance(p["sentences"], list) and len(p["sentences"]) > 0:
            raw_sents: List[str] = []
            for s in p["sentences"]:
                s_clean = " ".join(str(s).split()).strip()
                if sum(ch.isalnum() for ch in s_clean) >= 3:
                    raw_sents.extend(split_into_sentences(s_clean, max_words_per_unit=85))
        else:
            raw_sents = split_into_sentences(str(p.get("text", "")), max_words_per_unit=85)

        for s_idx, s_txt in enumerate(raw_sents):
            anchored = f"[{title}] {s_txt}"
            candidates.append(
                CandidateSentence(
                    sent_id=sid,
                    doc_idx=d_idx,
                    sent_idx_in_doc=s_idx,
                    title=title,
                    raw_text=s_txt,
                    anchored_text=anchored,
                )
            )
            sid += 1
            if sid >= max_sentences_total:
                return candidates
    return candidates


MULTI_HOP_CUES = (
    "both",
    "same",
    "older",
    "younger",
    "earlier",
    "later",
    "first",
    "before",
    "after",
    "more",
    "less",
    "between",
    "or",
    "director of",
    "mother of",
    "father of",
    "spouse of",
    "husband of",
    "wife of",
    "born in",
    "died in",
    "founded by",
    "written by",
    "composed by",
    "starring",
    "located in",
    "headquartered in",
    "maternal",
    "paternal",
    "grandfather",
    "grandmother",
)


def estimate_query_complexity(query: str) -> float:
    """
    Zero-overhead lexical-syntactic query complexity estimator psi(q) in [0, 1].
    Captures multi-hop relational chains, comparison markers, capitalized entity spans, and clause length.
    """
    q_clean = " ".join(query.strip().split())
    q_lower = q_clean.lower()
    tokens = q_clean.split()
    n_tokens = len(tokens)

    # 1. Multi-hop / comparative relational cue count
    cue_hits = sum(1 for cue in MULTI_HOP_CUES if re.search(r"\b" + re.escape(cue) + r"\b", q_lower))
    cue_score = min(1.0, cue_hits / 2.5)

    # 2. Capitalized non-initial proper-noun tokens (proxy for multi-entity constraints)
    cap_tokens = sum(
        1 for i, tok in enumerate(tokens) if i > 0 and any(c.isupper() for c in tok) and tok.lower() not in ("i", "a")
    )
    entity_score = min(1.0, cap_tokens / 4.0)

    # 3. Syntactic length / multi-clause complexity (commas, prepositional chains 'of the', 'who', 'which', 'that')
    clause_hits = sum(
        1 for w in ("who", "which", "that", "whose", "where", "when") if re.search(r"\b" + w + r"\b", q_lower)
    ) + q_clean.count(",")
    len_score = min(1.0, max(0.0, (n_tokens - 8.0) / 16.0))
    clause_score = min(1.0, 0.5 * len_score + 0.5 * min(1.0, clause_hits / 2.0))

    psi = 0.45 * cue_score + 0.30 * entity_score + 0.25 * clause_score
    return float(max(0.0, min(1.0, psi)))
