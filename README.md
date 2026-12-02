# QACF-RAG: Query-Aware Adaptive Context Compression and Redundancy-Filtered Retrieval-Augmented Generation for Lightweight Language Models

[![Target Journal](https://img.shields.io/badge/Manuscript-MDPI%20Applied%20Sciences-blue)](05_Paper_LaTeX_Applied_Sciences/)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](03_Source_Code/requirements.txt)
[![Apple MLX](https://img.shields.io/badge/Edge%20Inference-Apple%20MLX%204--bit%20%2B%20MPS-black)](03_Source_Code/qacf_rag/slm_runner.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](#license)

> **Official Open-Source Implementation & Full Reproducibility Archive**  
> **Title**: *Query-Aware Adaptive Context Compression and Redundancy-Filtered Retrieval-Augmented Generation for Lightweight Language Models*  
> **Author**: **Yuntian Lan** (蓝昀天)  
> **Affiliation**: School of AI and Advanced Computing, Xi'an Jiaotong-Liverpool University, 111 Ren'ai Road, Suzhou Industrial Park, Suzhou 215123, China  
> **Correspondence**: `Yuntian.Lan26@student.xjtlu.edu.cn`

---

## 1. Overview

Deploying low-bit quantized Small Language Models (SLMs, `1.5B–7B` parameters) locally on unified-memory edge devices enables privacy-preserving, zero-API-cost Retrieval-Augmented Generation (RAG). However, standard Top-$K$ passage concatenation injects **70%–85% topical distractor sentences and cross-passage semantic clones** into compact attention heads, causing severe *Lost-in-the-Middle* accuracy degradation and quadratic prefill latency, while existing token-level prompt compressors (e.g., `LLMLingua-2`) frequently fracture syntactic integrity and named-entity boundaries on SLMs.

**QACF-RAG** is a **100% training-free, plug-and-play post-retrieval context refinement framework** engineered specifically for edge SLMs:

1. **Module 1 — Discourse-Anchored Hybrid Shortlisting, Passage-Contextualized Dual-Signal Fusion, & Entity-Bridge Propagation**: Decomposes retrieved chunks into `[Title]`-anchored sentences to preserve pronoun/entity coreference, filters candidates via a two-stage Okapi BM25 + `bge-small-en-v1.5` + pre-bridge cascade, and fuses calibrated `bge-reranker-base` probabilities with semantically gated lexical-entity salience and zero-extra-pass cross-document entity-bridge propagation (*Proposition 1: Boundedness & Lipschitz Continuity*).
2. **Module 2 — Entity-Congruent Hinge Diversity-Regularized Set Selection (EC-Hinge)**: Formulates context selection as greedy marginal utility maximization with an entity-stratified cosine hinge penalty ($\theta_{\mathrm{dup}} = 0.76$ for congruent entities vs. $\theta_{\mathrm{cross}} = 0.90$ for disjoint entities), provably eliminating verbatim clones while protecting parallel biographical/comparative predicates across distinct multi-hop entities (*Proposition 2: Entity-Stratified Similarity Bound*).
3. **Module 3 — Query-Complexity Dynamic Budgeting & Passage-Grouped U-Shaped Boundary Anchoring**: Jointly modulates marginal-gain early stopping $\tau_{\mathrm{dyn}}(q)$ and token caps $B_{\mathrm{dyn}}(q)$ via zero-latency lexical-syntactic query complexity $\psi(q)$ and top-8 score dispersion $D_8(q)$, then groups selected sentences by parent passage into a U-shaped primacy–recency permutation $(B_1, B_3, \dots, B_4, B_2)$ while strictly eliminating edge compute inversion (*Proposition 3: Critical Sequence Length Guarantee*).

---

## 2. Main Experimental Highlights (Apple M6, 32 GB Unified Memory)

Evaluated across **1,500 strictly disjoint held-out test queries** (*HotpotQA*, *2WikiMultiHopQA*, and *TriviaQA*; $N=500$ each, calibrated strictly on a disjoint $N=300$ Development Set with SHA-256 split verification):

### 2.1 Main Comparison (`Qwen2.5-3B-Instruct-4bit`, 3-Dataset Macro-Average)

| Method | Macro EM (%) | Macro F1 (%) | Macro SubEM (%) | Avg. Prompt Tokens | Token Red. (%) | End-to-End Latency (ms) | Net Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| B2: Naive Top-10 RAG | 48.33 | 56.19 | 52.47 | 1592.2 | 0.0% | 724.6 | 1.00× |
| B3: BM25 Chunk Top-4 | 48.13 | 55.03 | 51.13 | 735.0 | 52.5% | **344.4** | **2.10×** |
| B4: BGE Chunk Top-4 | 52.73 | 60.60 | 56.47 | 721.6 | 53.4% | 422.3 | 1.72× |
| B5: Fixed-Ratio Sent. (35%) | 53.60 | 61.44 | 58.07 | 762.7 | 51.8% | 520.5 | 1.39× |
| B6: Dense MMR Sent. (35%) | 51.73 | 59.00 | 55.47 | 733.9 | 53.5% | 436.1 | 1.66× |
| B7: LLMLingua-2 (33%) | 33.80 | 41.12 | 37.33 | 591.7 | 62.6% | 476.0 | 1.52× |
| **QACF-RAG (Proposed)** | **54.87** | **62.85** | **58.67** | **496.7** | **67.9%** (*68.8% total*) | **399.6** *(fastest neural)* | **1.81×** |

### 2.2 Zero-Retuning Cross-SLM Generalization (`N = 450` per SLM)

QACF-RAG ranks **#1 in 3-dataset Macro F1 across all four 4-bit quantized SLMs** without modifying a single hyperparameter:
- **`Qwen2.5-1.5B-Instruct-4bit`**: **59.52%** Macro F1 (`+7.03` over Naive RAG), `265.8 ms` (`1.25×`), **1.44 GB** peak Metal memory.
- **`Qwen2.5-3B-Instruct-4bit`**: **62.72%** Macro F1 (`+7.52` over Naive RAG), `388.1 ms` (**`1.93×`**), **2.32 GB** peak Metal memory.
- **`Qwen2.5-7B-Instruct-4bit`**: **65.73%** Macro F1 (`+2.90` over BGE Chunk Top-4), `736.8 ms` (**`2.45×`** speedup; `2.94×` on TriviaQA), **4.58 GB** peak Metal memory.
- **`Llama-3.2-3B-Instruct-4bit`**: **64.71%** Macro F1 (`+6.12` over Naive RAG; **`+17.09` F1** on 2WikiMultiHopQA), `403.4 ms` (**`1.75×`**), **2.33 GB** peak Metal memory.

---

## 3. Repository Structure

```text
QACF_RAG_Project/
├── README.md                                  # Project overview, results, and reproduction instructions
├── 00_DIRECTORY_AND_REPRODUCIBILITY_GUIDE.md  # Detailed English file inventory & verification guide
├── 00_项目文件目录说明与完整复现指南.md         # Detailed Chinese file inventory & verification guide
├── 01_Literature_Review_50_Papers/            # Structured deep analysis & suitability matrix of background literature
├── 02_Datasets_and_Cache/
│   └── raw_splits/                            # Deterministic Dev (300) & Test (1,500) JSONL splits + SHA-256 manifest
├── 03_Source_Code/
│   ├── qacf_rag/                              # Modular QACF-RAG Python package (decomposition, scoring, EC-Hinge, MLX runner, bootstrap)
│   ├── scripts/                               # Step-by-step pipeline scripts (01_prepare_datasets.py .. 04b_generate_figures_cn.py)
│   ├── reproduce_all.sh                       # One-click end-to-end reproduction script
│   └── requirements.txt                       # Pinned Python dependencies
├── 04_Experimental_Results_and_Logs/
│   ├── tables/                                # CSV & JSON summary tables (main, 9 ablations, 4 SLMs, Pareto, sensitivity)
│   ├── predictions/                           # Per-sample JSONL prediction logs across all runs
│   └── logs/                                  # Execution logs & Dev hyperparameter calibration results
└── 05_Paper_LaTeX_Applied_Sciences/           # MDPI Applied Sciences v6.5e LaTeX source (EN & CN), TikZ/Python vector figures, & PDFs
```

---

## 4. Quick Start & Full Reproducibility

### 4.1 Environment Setup (macOS Apple Silicon Recommended)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r 03_Source_Code/requirements.txt
```

### 4.2 End-to-End Reproduction

```bash
bash 03_Source_Code/reproduce_all.sh
```

Or run individual stages step-by-step:

```bash
# 1. Verify / prepare deterministic dataset splits (seed=2026, SHA-256 verified)
python 03_Source_Code/scripts/01_prepare_datasets.py

# 2. Extract hybrid lexical/bi-encoder/cross-encoder features & profile steady-state MPS latency
python 03_Source_Code/scripts/02_extract_features.py
python 03_Source_Code/scripts/02b_profile_exact_qacf_latency.py

# 3. Run Dev calibration (300), Main (1,500), 9 Ablations, N=500 Pareto, Sensitivity, & 4-SLM experiments
python 03_Source_Code/scripts/03_run_experiments.py

# 4. Regenerate all data-driven vector PDF figures (English & Chinese)
python 03_Source_Code/scripts/04_generate_figures.py
python 03_Source_Code/scripts/04b_generate_figures_cn.py
```

---

## 5. Citation

If you find QACF-RAG useful in your research or edge RAG applications, please cite:

```bibtex
@article{lan2026qacfrag,
  author  = {Lan, Yuntian},
  title   = {Query-Aware Adaptive Context Compression and Redundancy-Filtered Retrieval-Augmented Generation for Lightweight Language Models},
  journal = {Applied Sciences},
  year    = {2026}
}
```

## License

This project is released for academic and open-source research reproducibility under the MIT License.
