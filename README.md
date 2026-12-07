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

1. **Module 1 — Discourse-Anchored Hybrid Shortlisting, Passage-Contextualized Dual-Signal Fusion, & Word-Boundary Entity-Bridge Propagation**: Decomposes retrieved chunks into `[Title]`-anchored sentences to preserve pronoun/entity coreference, filters candidates via an adaptive two-stage Okapi BM25 + `bge-small-en-v1.5` + pre-bridge cascade, and fuses length-sorted `bge-reranker-base` probabilities with semantically gated lexical-entity salience and zero-extra-pass whole-word cross-document entity-bridge propagation (*Proposition 1: Boundedness & Lipschitz Continuity*).
2. **Module 2 — Entity-Congruent Hinge Diversity-Regularized Set Selection (EC-Hinge)**: Formulates context selection as greedy marginal utility maximization with an entity-stratified cosine hinge penalty ($\theta_{\mathrm{dup}} = 0.76$ for congruent entities vs. $\theta_{\mathrm{cross}} = 0.90$ for disjoint entities), provably eliminating verbatim clones while protecting parallel biographical/comparative predicates across distinct multi-hop entities (*Proposition 2: Entity-Stratified Similarity Bound*).
3. **Module 3 — Query-Complexity Dynamic Budgeting & Passage-Grouped U-Shaped Boundary Anchoring**: Jointly modulates marginal-gain early stopping $\tau_{\mathrm{dyn}}(q)$ and token caps $B_{\mathrm{dyn}}(q)$ via zero-latency lexical-syntactic query complexity $\psi(q)$ and top-8 score dispersion $D_8(q)$, then groups selected sentences by parent passage into a U-shaped primacy–recency permutation $(B_1, B_3, \dots, B_4, B_2)$ while strictly eliminating edge compute inversion (*Proposition 3: Critical Sequence Length Guarantee*).

---

## 2. Main Experimental Highlights (Apple M6, 32 GB Unified Memory)

Evaluated across **1,500 strictly disjoint held-out test queries** (*HotpotQA*, *2WikiMultiHopQA*, and *TriviaQA*; $N=500$ each, calibrated strictly on a disjoint $N=300$ Development Set with SHA-256 split verification: $\alpha = 0.75, \beta = 0.35, \gamma_0 = 0.18$):

### 2.1 Main Comparison (`Qwen2.5-3B-Instruct-4bit`, 3-Dataset Macro-Average Across 9 Baselines)

| Method | Macro EM (%) | Macro F1 (%) | Macro SubEM (%) | Avg. Prompt Tokens | Token Red. (%) | End-to-End Latency (ms) | Net Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| B2: Naive Top-10 RAG | 48.33 | 56.19 | 52.47 | 1592.2 | 0.0% | 724.6 | 1.00× |
| B3: BM25 Chunk Top-4 | 48.13 | 55.03 | 51.13 | 735.0 | 52.5% | **344.5** | **2.10×** |
| B4: BGE Chunk Top-4 | 52.73 | 60.60 | 56.47 | 721.6 | 53.4% | 422.3 | 1.72× |
| B5: Fixed-Ratio Sent. (35%) | 53.60 | 61.44 | 58.07 | 762.7 | 51.8% | 520.5 | 1.39× |
| B6: Dense MMR Sent. (35%) | 51.73 | 59.00 | 55.47 | 733.9 | 53.5% | 436.1 | 1.66× |
| B7: LLMLingua-2 (33%) | 33.80 | 41.12 | 37.33 | 591.7 | 62.6% | 476.0 | 1.52× |
| B8: CE-MMR Sent. (35%, Same CE) | 52.67 | 59.55 | 56.00 | 747.6 | 52.9% | 559.1 | 1.30× |
| B9: Hybrid RRF Sent. (35%, Same CE) | 49.87 | 57.77 | 54.07 | 769.8 | 51.5% | 511.4 | 1.42× |
| **QACF-RAG (Proposed)** | **54.80** | **62.60** | **58.73** | **475.1** | **69.2%** (*70.2% total*) | **396.6** *(fastest neural)* | **1.83×** |

### 2.2 Zero-Retuning Cross-SLM Generalization (`N = 450` per SLM)

Without modifying a single hyperparameter, QACF-RAG achieves **#1 overall Macro EM and Macro F1 across all compact 1.5B–3B edge SLMs** and **#1 among all compression methods on 7B**:
- **`Qwen2.5-1.5B-Instruct-4bit`**: **50.00%** Macro EM / **59.64%** Macro F1 (`+7.15` F1 over Naive RAG, `+2.15` over CE-MMR), `277.0 ms` (`1.20×`), **1.44 GB** reader Metal memory (`2.02 GB` co-resident with FP16 encoders).
- **`Qwen2.5-3B-Instruct-4bit`**: **53.78%** Macro EM / **62.06%** Macro F1 (`+6.86` F1 over Naive RAG, `+2.62` over CE-MMR), `394.9 ms` (**`1.89×`**, fastest RAG), **2.32 GB** reader Metal memory (`2.90 GB` co-resident).
- **`Qwen2.5-7B-Instruct-4bit`**: **57.56%** Macro EM / **65.09%** Macro F1 (**#1 compressed RAG method**, `+1.97` over CE-MMR, `+2.26` over BGE Top-4, retaining `99.1%` of uncompressed 7B F1), `728.1 ms` (**`2.48×`** speedup; **`2.91×`** on TriviaQA), **4.58 GB** reader Metal memory (`5.16 GB` co-resident).
- **`Llama-3.2-3B-Instruct-4bit`**: **56.22%** Macro EM / **64.37%** Macro F1 (`+5.78` F1 over Naive RAG; **`+15.98` F1** on 2WikiMultiHopQA; `+4.08` over CE-MMR), `411.2 ms` (**`1.72×`**, fastest RAG), **2.33 GB** reader Metal memory (`2.91 GB` co-resident).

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
│   ├── scripts/                               # Step-by-step pipeline scripts (01_prepare_datasets.py .. 05_demo_online_qacf_rag.py)
│   ├── reproduce_all.sh                       # One-click end-to-end reproduction script
│   └── requirements.txt                       # Pinned Python dependencies
├── 04_Experimental_Results_and_Logs/
│   ├── tables/                                # CSV & JSON summary tables (main 9 baselines, 9 ablations, ±15% priors, 4 SLMs, Pareto)
│   ├── predictions/                           # Per-sample JSONL prediction logs across all runs
│   └── logs/                                  # Execution logs & Dev hyperparameter calibration results
├── 05_Paper_LaTeX_Applied_Sciences/           # MDPI Applied Sciences v6.5e LaTeX source (EN & CN, 76 verified refs), vector figures, & PDFs
└── 06_Exported_PDF_Deliverables/              # Final compiled English & Chinese PDFs + Cover Letter
```

---

## 4. Quick Start & Full Reproducibility

### 4.1 Environment Setup (Python 3.11+; Apple Silicon MLX Recommended, PyTorch Fallback Supported)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r 03_Source_Code/requirements.txt
```

### 4.2 End-to-End Reproduction

```bash
# Resumable full pipeline (or add --recompute to force full from-scratch SLM inference)
bash 03_Source_Code/reproduce_all.sh
bash 03_Source_Code/reproduce_all.sh --recompute
```

Or run individual stages step-by-step:

```bash
# 1. Verify / prepare deterministic dataset splits (seed=2026, SHA-256 verified)
python 03_Source_Code/scripts/01_prepare_datasets.py

# 2. Extract hybrid lexical/bi-encoder/cross-encoder features & profile steady-state MPS latency
python 03_Source_Code/scripts/02_extract_features.py
python 03_Source_Code/scripts/02b_profile_exact_qacf_latency.py

# 3. Run Dev calibration (300), Main (1,500, 9 baselines), ±15% Prior Perturbations, 9 Ablations, Pareto, & 4-SLM experiments
python 03_Source_Code/scripts/03_run_experiments.py --recompute
python 03_Source_Code/scripts/03b_profile_steady_slm_latency.py

# 4. Regenerate all data-driven vector PDF figures (English & Chinese; works out-of-the-box without .pkl cache)
python 03_Source_Code/scripts/04_generate_figures.py
python 03_Source_Code/scripts/04b_generate_figures_cn.py

# 5. Optional: Single-process co-resident online QACF-RAG demo directly from raw JSONL splits
python 03_Source_Code/scripts/05_demo_online_qacf_rag.py --dataset hotpotqa --num-samples 20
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
