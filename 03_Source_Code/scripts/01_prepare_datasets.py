"""
Step 1: Deterministic Dataset Preparation & Checksummed Split Generation
Builds strictly disjoint Dev (100/dataset) and Test (500/dataset) RAG splits across:
  1. HotpotQA (distractor validation, Top-10 passages)
  2. 2WikiMultiHopQA (validation, Top-10 passages)
  3. TriviaQA (rc.wikipedia validation, ~160-word Wikipedia passage chunks, BM25 Top-10 retrieval)
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Dict, List
import numpy as np
import pyarrow.parquet as pq
from rank_bm25 import BM25Okapi
from huggingface_hub import hf_hub_download

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR / "03_Source_Code"))

from qacf_rag.decomposition import split_into_sentences
from qacf_rag.scoring import tokenize_lexical


SEED = 2026
N_DEV = 100
N_TEST = 500
OUT_DIR = ROOT_DIR / "02_Datasets_and_Cache" / "raw_splits"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def chunk_wikipedia_article(title: str, text: str, target_words: int = 160) -> List[Dict]:
    sents = split_into_sentences(text, max_words_per_unit=75)
    chunks: List[Dict] = []
    cur_sents: List[str] = []
    cur_words = 0
    for s in sents:
        w = len(s.split())
        if cur_sents and cur_words + w > target_words:
            chunks.append({"title": title, "sentences": cur_sents})
            cur_sents = [s]
            cur_words = w
        else:
            cur_sents.append(s)
            cur_words += w
    if cur_sents:
        chunks.append({"title": title, "sentences": cur_sents})
    return chunks


def prepare_hotpotqa() -> tuple[List[Dict], List[Dict]]:
    local_pq = hf_hub_download(
        "hotpotqa/hotpot_qa",
        filename="distractor/validation-00000-of-00001.parquet",
        repo_type="dataset",
    )
    table = pq.read_table(local_pq)
    n_total = table.num_rows
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(n_total)

    records: List[Dict] = []
    for idx in perm:
        if len(records) >= N_DEV + N_TEST:
            break
        i = int(idx)
        ctx = table["context"][i].as_py()
        titles = ctx["title"]
        sent_lists = ctx["sentences"]
        if len(titles) < 4:
            continue
        passages = [
            {"title": str(t), "sentences": [str(s).strip() for s in sents if str(s).strip()]}
            for t, sents in zip(titles, sent_lists)
        ]
        sf = table["supporting_facts"][i].as_py()
        records.append(
            {
                "sample_id": str(table["id"][i].as_py()),
                "dataset": "hotpotqa",
                "question": str(table["question"][i].as_py()).strip(),
                "answers": [str(table["answer"][i].as_py()).strip()],
                "question_type": str(table["type"][i].as_py()),
                "level": str(table["level"][i].as_py()),
                "supporting_titles": list(sf.get("title", [])),
                "passages": passages[:10],
            }
        )
    return records[:N_DEV], records[N_DEV : N_DEV + N_TEST]


def prepare_2wikimultihopqa() -> tuple[List[Dict], List[Dict]]:
    local_pq = hf_hub_download(
        "framolfese/2WikiMultihopQA",
        filename="data/validation-00000-of-00001.parquet",
        repo_type="dataset",
    )
    table = pq.read_table(local_pq)
    n_total = table.num_rows
    rng = np.random.default_rng(SEED + 1)
    perm = rng.permutation(n_total)

    records: List[Dict] = []
    for idx in perm:
        if len(records) >= N_DEV + N_TEST:
            break
        i = int(idx)
        ctx = table["context"][i].as_py()
        titles = ctx["title"]
        sent_lists = ctx["sentences"]
        if len(titles) < 4:
            continue
        passages = [
            {"title": str(t), "sentences": [str(s).strip() for s in sents if str(s).strip()]}
            for t, sents in zip(titles, sent_lists)
        ]
        sf = table["supporting_facts"][i].as_py()
        records.append(
            {
                "sample_id": str(table["id"][i].as_py()),
                "dataset": "2wikimultihopqa",
                "question": str(table["question"][i].as_py()).strip(),
                "answers": [str(table["answer"][i].as_py()).strip()],
                "question_type": str(table["type"][i].as_py()),
                "level": "multi-hop",
                "supporting_titles": list(sf.get("title", [])),
                "passages": passages[:10],
            }
        )
    return records[:N_DEV], records[N_DEV : N_DEV + N_TEST]


def prepare_triviaqa() -> tuple[List[Dict], List[Dict]]:
    local_pq = hf_hub_download(
        "mandarjoshi/trivia_qa",
        filename="rc.wikipedia/validation-00000-of-00001.parquet",
        repo_type="dataset",
    )
    table = pq.read_table(local_pq)
    n_total = table.num_rows
    rng = np.random.default_rng(SEED + 2)
    perm = rng.permutation(n_total)

    # Pre-collect a small distractor pool of 300 Wikipedia chunks from tail rows so short entity pages still yield 10 chunks
    distractor_pool: List[Dict] = []
    for tail_i in perm[-150:]:
        ep = table["entity_pages"][int(tail_i)].as_py()
        for t, wtxt in zip(ep.get("title", []), ep.get("wiki_context", [])):
            distractor_pool.extend(chunk_wikipedia_article(str(t), str(wtxt), target_words=160)[:3])
            if len(distractor_pool) >= 300:
                break
        if len(distractor_pool) >= 300:
            break

    records: List[Dict] = []
    for pos, idx in enumerate(perm[:-150]):
        if len(records) >= N_DEV + N_TEST:
            break
        i = int(idx)
        ep = table["entity_pages"][i].as_py()
        titles = ep.get("title", [])
        contexts = ep.get("wiki_context", [])
        if not contexts:
            continue

        candidate_chunks: List[Dict] = []
        for t, wtxt in zip(titles, contexts):
            candidate_chunks.extend(chunk_wikipedia_article(str(t), str(wtxt), target_words=160))

        if len(candidate_chunks) < 2:
            continue

        # Ensure at least 25 candidate chunks before Top-10 BM25 retrieval
        if len(candidate_chunks) < 25:
            offset = (pos * 13) % max(1, len(distractor_pool) - 25)
            candidate_chunks = candidate_chunks + distractor_pool[offset : offset + (25 - len(candidate_chunks))]

        question = str(table["question"][i].as_py()).strip()
        chunk_docs = [tokenize_lexical(c["title"] + " " + " ".join(c["sentences"])) or ["_e_"] for c in candidate_chunks]
        q_toks = tokenize_lexical(question) or ["_q_"]
        bm25 = BM25Okapi(chunk_docs)
        scores = bm25.get_scores(q_toks)
        top10_idx = np.argsort(scores)[::-1][:10]
        # Deterministic shuffle of retrieved top-10 or standard BM25 rank order: keep standard BM25 retrieval order!
        passages = [candidate_chunks[int(j)] for j in top10_idx]

        ans_obj = table["answer"][i].as_py()
        aliases = list(dict.fromkeys([str(ans_obj.get("value", ""))] + [str(a) for a in ans_obj.get("aliases", [])]))
        aliases = [a.strip() for a in aliases if a.strip()]
        if not aliases:
            continue

        records.append(
            {
                "sample_id": str(table["question_id"][i].as_py()),
                "dataset": "triviaqa",
                "question": question,
                "answers": aliases,
                "question_type": "single_hop_factoid",
                "level": "single-hop",
                "supporting_titles": [str(t) for t in titles],
                "passages": passages,
            }
        )
    return records[:N_DEV], records[N_DEV : N_DEV + N_TEST]


def save_jsonl(items: List[Dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in items:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {"seed": SEED, "n_dev_per_dataset": N_DEV, "n_test_per_dataset": N_TEST, "files": {}}

    for name, fn in [
        ("hotpotqa", prepare_hotpotqa),
        ("2wikimultihopqa", prepare_2wikimultihopqa),
        ("triviaqa", prepare_triviaqa),
    ]:
        print(f"Preparing {name} ...")
        dev_split, test_split = fn()
        dev_path = OUT_DIR / f"{name}_dev_{len(dev_split)}.jsonl"
        test_path = OUT_DIR / f"{name}_test_{len(test_split)}.jsonl"
        save_jsonl(dev_split, dev_path)
        save_jsonl(test_split, test_path)

        avg_words = float(
            np.mean(
                [
                    sum(len(" ".join(p["sentences"]).split()) for p in item["passages"])
                    for item in test_split
                ]
            )
        )
        manifest["files"][name] = {
            "dev_file": dev_path.name,
            "dev_count": len(dev_split),
            "dev_sha256": sha256_file(dev_path),
            "test_file": test_path.name,
            "test_count": len(test_split),
            "test_sha256": sha256_file(test_path),
            "avg_context_words_test": round(avg_words, 1),
        }
        print(f"  {name}: dev={len(dev_split)}, test={len(test_split)}, avg_context_words={avg_words:.1f}")

    manifest_path = OUT_DIR / "dataset_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print("Saved dataset manifest to", manifest_path)


if __name__ == "__main__":
    main()
