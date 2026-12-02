"""
Compile the Complete 50-Paper Deep Literature Review Report (Markdown + Suitability CSV Matrix)
from Part1..Part5 analyses for Topic 1 (QACF-RAG).
"""

from __future__ import annotations

import csv
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
LIT_DIR = ROOT_DIR / "01_Literature_Review_50_Papers"

SUITABILITY_MATRIX = [
    ("01", "LLM-DCP", "Hu et al.", "IEEE TKDE (arXiv'25)", 2026, "Token-level RL/MDP Dynamic Compression", "Yes (Boundary Contrast)", "3/5", "Intro & Related Work: RL token pruning sacrifices grammar & ignores query"),
    ("02", "FIT-RAG", "Mao et al.", "ACM TOIS", 2025, "Sub-doc 3-sent Window + Bi-label Scorer", "Yes (Core Direct Fit)", "5/5", "Intro, Related Work & Method: Dual-signal & greedy early-stopping inspiration"),
    ("03", "TeaRAG", "Zhang et al.", "ACM TOIS", 2026, "Agentic Graph PPR + IP-DPO Token Reduction", "Yes (Strong Paradigm Contrast)", "4/5", "Intro & Related Work: Contrasts heavy 389-GPU-hr KG + DPO vs zero-training edge RAG"),
    ("04", "SelfCP", "Gao et al.", "Inf. Process. Manag.", 2024, "Frozen LLM Soft Memory Token Compression", "Yes (Key Empirical Evidence)", "3/5", "Intro & Related Work: Proves 7B models collapse below 0-shot on broken discrete tokens"),
    ("05", "FINCH", "Corallo & Papotti", "TACL", 2024, "Training-Free Prompt-Guided KV Cache Compression", "Yes (Orthogonal Contrast)", "3/5", "Related Work: Contrasts white-box prefill KV eviction vs pre-LLM text refinement"),
    ("06", "LLMLingua-2", "Pan et al.", "ACL Findings", 2024, "Distilled Bi-Encoder Token Classification", "Yes (Core Baseline B7)", "5/5", "Related Work & Main Baseline B7: Fast token pruning but query-agnostic & fragments entities"),
    ("07", "LongLLMLingua", "Jiang et al.", "ACL", 2024, "Question-Aware Contrastive PPL Compression", "Yes (Core Direct Fit)", "5/5", "Intro, Related Work & Method: Query-aware dynamic budget pioneer; 46.4 TFLOPs compute inversion"),
    ("08", "LLMLingua", "Jiang et al.", "EMNLP", 2023, "Coarse-to-Fine Iterative Perplexity Compression", "Yes (Foundational Contrast)", "4/5", "Intro & Complexity Analysis: Eq.(9) proves compute inversion when reader is an edge SLM"),
    ("09", "RECOMP", "Xu et al.", "ICLR", 2024, "Extractive/Abstractive RAG Compression", "Yes (Core Direct Fit)", "5/5", "Intro, Related Work & Method: Proves sentence extraction ceiling; exposes fixed-k & no-dedup limits"),
    ("10", "EXIT", "Hwang et al.", "ACL Findings", 2025, "Context-Aware Extractive Sentence Classification", "Yes (Core SOTA Target)", "5/5", "Intro, Related Work & Discussion: SOTA sentence extraction; 35.4 TFLOPs Gemma-2B & no cross-doc dedup"),
    ("11", "Provence", "Chirkova et al.", "ICLR", 2025, "Unified DeBERTa Reranking & Sentence Pruning", "Yes (Core Direct Fit)", "5/5", "Intro, Related Work & Discussion: Sentence rounding superiority; lacks cross-passage deduplication"),
    ("12", "CompAct", "Yoon et al.", "EMNLP", 2024, "Active Iterative 7B Abstractive Compression", "Yes (Strong Contrast & Motivation)", "4/5", "Intro & Related Work: Shows 77.5% HF models <=512 window, but 7B serial summarization takes 41.3s"),
    ("13", "AttnComp", "Luo et al.", "EMNLP Findings", 2025, "Middle-Layer Attention Top-P Adaptive Pruning", "Yes (Core Direct Fit)", "5/5", "Related Work & Method: Relevance dispersion across single- vs multi-hop motivates dynamic stopping"),
    ("14", "Perception Compressor", "Tang et al.", "NAACL Findings", 2025, "Training-Free Sub-Question Dual-Slope Compression", "Yes (Strong Method Contrast)", "4/5", "Related Work & Method: Dual-slope budget inspiration; requires LLM sub-questions & 18GB VRAM"),
    ("15", "CPC", "Liskavets et al.", "AAAI", 2025, "Context-Aware 7B Sentence Span Compression", "Yes (Core Direct Fit)", "5/5", "Intro & Related Work: Proves sentence-level beats LLMLingua-2 by +10.4 pts under tight budgets"),
    ("16", "Hybrid Fusion (TM2C2)", "Bruch et al.", "ACM TOIS", 2023, "Axiomatic Convex Combination vs RRF Analysis", "Yes (Core Mathematical Foundation)", "5/5", "Methodology Eq.(1): Proves bounded Convex Combination preserves Lipschitz score gaps unlike RRF"),
    ("17", "DLR / DHR", "Lin & Lin", "ACM TOIS", 2023, "66M Dense Lexical & Semantic Matching", "Yes (Theoretical Support)", "3/5", "Related Work & Method: Proves 66M lexical+semantic fusion matches heavy multi-vector models OOD"),
    ("18", "PARADE", "Li et al.", "ACM TOIS", 2023, "Passage Representation Aggregation & LNC1", "Yes (Theoretical Foundation)", "4/5", "Methodology: Pinpointed vs dispersed query dichotomy justifies adaptive sentence budgeting"),
    ("19", "KeyB / KeyBLD", "Li et al.", "ACM TOIS", 2023, "Punctuation-Aligned Key Block Local Pre-ranking", "Yes (Module Support)", "4/5", "Methodology: Supports punctuation-aligned fine-grained segmentation & lexical+neural cascade"),
    ("20", "Dense Retrieval Survey", "Zhao et al.", "ACM TOIS", 2024, "PLM Dense Retrieval Taxonomy & OOD Analysis", "Yes (Authoritative Survey)", "3/5", "Intro & Related Work: Explains OOD entity lexical gap & near-duplicate Top-K retrieval clustering"),
    ("21", "LLM-Confidence Reranker", "Song et al.", "Expert Syst. Appl.", 2026, "Training-Free Multi-Sample NLI Confidence Reranking", "Yes (Strong Contrast)", "4/5", "Related Work: Training-free 7B reranking, but K=10 sampling + NLI is too slow for edge SLMs"),
    ("22", "ARE (Atomic Fact Decomp.)", "Yan et al.", "IEEE TKDE", 2025, "Molecular-to-Atomic Fact Decomposition & Entropy", "Yes (Theoretical Support)", "3/5", "Methodology: Information-theoretic proof H(AF) < H(Q) supports fine-grained sentence units"),
    ("23", "C-Pack (BGE)", "Xiao et al.", "SIGIR", 2024, "General BGE Dense Embeddings & Rerankers", "Yes (Core Encoder Component)", "5/5", "Methodology & Experiments: Direct foundation for BAAI/bge-small-en-v1.5 & bge-reranker-base"),
    ("24", "M3-Embedding (BGE-M3)", "Chen et al.", "ACL Findings", 2024, "Multi-Granularity Dense+Lexical Self-Distillation", "Yes (Core Theoretical Support)", "5/5", "Methodology: Ensemble proof that Dense+Sparse fusion outperforms single-signal by >10 pts"),
    ("25", "RankRAG", "Yu et al.", "NeurIPS", 2024, "Unified Context Ranking & RAG Instruction Tuning", "Yes (Core Empirical Support)", "5/5", "Intro & Related Work: Proves refined context lets 8B beat 70B; contrasts 32xA100 training & 6x latency"),
    ("26", "SETR", "Lee et al.", "ACL", 2025, "Shifting from Top-k Ranking to Set Selection", "Yes (Core Direct Fit)", "5/5", "Intro, Related Work & Method: Proves set-level deduplication & variable size beat GPT-4o Top-k rerank"),
    ("27", "Lost in the Middle", "Liu et al.", "TACL", 2024, "U-Shaped Positional Bias in Long Contexts", "Yes (Core Module Foundation)", "5/5", "Intro & Methodology Stage 3: Direct foundation for U-shaped primacy-recency sentence anchoring"),
    ("28", "Toward Robust RALMs", "Park & Lee", "TACL", 2024, "7B RALM Vulnerability to Entity-Swapped Distractors", "Yes (Core Empirical Support)", "5/5", "Intro & Method: Shows 73%-96% 7B hallucination & rank-6 chunk worse than random noise"),
    ("29", "Self-Consistency Falls Short", "Byerly & Khashabi", "TACL", 2026, "Positional Bias Correlated Errors in 3B-8B SLMs", "Yes (Core Empirical Support)", "5/5", "Intro & Method: Directly tests Qwen2.5-3B/7B & Llama-3.2-3B; proves SC fails without window reduction"),
    ("30", "U-NIAH", "Gao et al.", "ACM TOIS", 2026, "Unified Long-Context & RAG Error Thresholds", "Yes (Core Direct Fit)", "5/5", "Intro & Method: Proves Noise>44% spikes omissions +33.5% & Reverse order hurts Prime Memory Zone"),
    ("31", "MechLight Context Eval", "Sun et al.", "Comput. Linguist.", 2026, "Mechanistic Evaluation of SLM Context Utilisation", "Yes (Design Justification)", "4/5", "Intro & Method: Proves Qwen2.5-3B internal token attention/gradients suffer positional & stopword bias"),
    ("32", "Distracted by Irrelevant Context", "Shi et al.", "ICML", 2023, "GSM-IC Topical & Lexical Distractor Benchmark", "Yes (Foundational Motivation)", "5/5", "Intro: Single in-topic entity-overlapping distractor sentence collapses macro accuracy below 18%"),
    ("33", "Reasoning Distracted Analysis", "Yang et al.", "EMNLP", 2025, "Power-Law Scaling of Distractor Error in SLMs", "Yes (Core Theoretical Law)", "5/5", "Intro & Method: Power-law E(m;rs) ~ m^delta(rs) on Llama-3.2-1B motivates complexity-aware budgeting"),
    ("34", "The Power of Noise", "Cuconasu et al.", "SIGIR", 2024, "Semantic Distractors vs Random Noise on 4-bit SLMs", "Yes (Core Direct Fit)", "5/5", "Intro & Method: 4-bit Phi-2 drops 46.8% under distractors; proves BM25 + near-query placement gains"),
    ("35", "RetRobust", "Yoran et al.", "ICLR", 2024, "Noise-Robust QLoRA Tuning & NLI Back-Off", "Yes (Core Paradigm Contrast)", "5/5", "Intro & Related Work: 77% errors copy distractor entities; passage NLI back-off loses 14.1 pts on 2Wiki"),
    ("36", "Chain-of-Note", "Yu et al.", "EMNLP", 2024, "Sequential Reading Notes for Noise Robustness", "Yes (Core Efficiency Contrast)", "5/5", "Related Work & Discussion: Sequential notes inflate decoding latency 19.7x (0.61s -> 12.02s on 8xA100)"),
    ("37", "QPP-GenRE", "Meng et al.", "ACM TOIS", 2025, "Query Performance Prediction & Score Dispersion", "Yes (Methodological Bridge)", "4/5", "Method: Zero-shot 1B/3B SLM relevance judging is near-random (kappa~0.05); backs score dispersion QPP"),
    ("38", "DRO", "Shi et al.", "ACM TOIS", 2026, "Variational EM Listwise Selector-Generator Synergy", "Yes (Core Motivation Support)", "5/5", "Related Work & Method: Table 5 proves duplicate chunks crowd out contrastive docs & intra-chunk noise hurts"),
    ("39", "MiniRAG", "Fan et al.", "ACL", 2026, "Heterogeneous Graph RAG for 1.5B-4B Edge SLMs", "Yes (Primary SLM-RAG Peer)", "5/5", "Intro, Related Work & Exp: Validates Qwen2.5-3B edge setup; exposes 2153s indexing & 67.5s query latency"),
    ("40", "DRAG", "Chen et al.", "ACL", 2025, "Evidence & Graph Distillation from LLMs to SLMs", "Yes (Primary SLM-RAG Peer)", "5/5", "Related Work & Method: Proves ~26-token sentences beat KG triples across 8 SLMs & >400 tokens degrades"),
    ("41", "Adaptive-RAG", "Jeong et al.", "NAACL", 2024, "Query-Complexity Routing for 3B-11B RALMs", "Yes (Core Direct Fit)", "5/5", "Intro, Related Work & Method: Direct inspiration for query-complexity adaptation without training T5 router"),
    ("42", "Self-RAG", "Asai et al.", "ICLR", 2024, "Self-Reflection Critique Tokens for 7B/13B RAG", "Yes (Core Paradigm Contrast)", "5/5", "Intro & Related Work: Proves fine-grained relevance critique empowers 7B models, but needs heavy SFT + tree decode"),
    ("43", "Speculative RAG", "Wang et al.", "ICLR", 2025, "K-Means Diversity Drafting + Verifier Scoring", "Yes (Core Direct Fit)", "5/5", "Intro & Method: Proves diversity clustering & context reduction boost accuracy while cutting latency >50%"),
    ("44", "OpenScholar", "Asai et al.", "Nature", 2026, "8B Retrieval-Augmented Scientific Synthesis", "Yes (Flagship Motivation)", "4/5", "Intro: Proves 8B SLM beats GPT-4o at 1/100th cost, yet 128K Llama-3.1-8B collapses past >10 passages"),
    ("45", "Survey on RAG Text Gen", "Huang & Huang", "ACM CSUR", 2026, "Four-Phase IR Taxonomy of RAG & Filtering", "Yes (Authoritative Survey)", "4/5", "Intro & Related Work: Establishes Post-Retrieval Filtering taxonomy & 7B+RAG > 70B meta-finding"),
    ("46", "Modular RAG", "Gao et al.", "ACM TOIS", 2026, "LEGO-like Reconfigurable RAG Operators", "Yes (Architectural Foundation)", "5/5", "Intro & Method: Formalizes f_rerank, f_sel, f_comp, and conditional orchestration operators"),
    ("47", "Trustworthy RAG Survey", "Ni et al.", "ACM CSUR", 2026, "Six-Pillar NIST Trustworthy & Reliable RAG", "Yes (Reliability & Privacy)", "4/5", "Intro & Discussion: Backs edge privacy, conformal set-size minimization, and transparent provenance"),
    ("48", "Resource-Efficient LLMs", "Bai et al.", "ACM CSUR", 2026, "O(T^2 d) Complexity, Input Pruning & Pareto Metrics", "Yes (Efficiency Foundation)", "4/5", "Intro, Complexity & Exp: Quadratic prefill cost O(T^2 d) & Accuracy-Latency Pareto frontier protocol"),
    ("49", "LLMs for IR Survey", "Zhu et al.", "ACM TOIS", 2025, "Extractive vs Abstractive Context Compressors", "Yes (Authoritative Survey)", "5/5", "Intro & Related Work: Sec 6.3 maps supervised compressors (RECOMP/FILCO), pinpointing training-free gap"),
    ("50", "In-Context RALM", "Ram et al.", "TACL", 2023, "Frozen In-Context Grounding & Lexical Advantage", "Yes (Foundational Pillar)", "5/5", "Intro & Method: Proves frozen SLMs gain 2x-10x effective scale via refined context & BM25 lexical grounding"),
]


def main() -> None:
    LIT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = LIT_DIR / "50_Papers_Suitability_Matrix.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["ID", "Short_Name", "Authors", "Venue", "Year", "Core_Topic", "Fits_QACF_RAG", "Rating", "Role_in_Applied_Sciences_Paper"])
        writer.writerows(SUITABILITY_MATRIX)

    header = """# 题目一（QACF-RAG）50 篇候选文献逐篇深度剖析与契合度评估总报告

**目标课题中文名称**：面向小语言模型（SLM）检索增强生成（RAG）的查询感知自适应上下文压缩与冗余过滤方法  
**目标课题英文名称**：*Query-Aware Adaptive Context Compression and Redundancy-Filtered Retrieval-Augmented Generation for Lightweight Language Models (QACF-RAG)*  
**目标投稿期刊**：MDPI *Applied Sciences* (JCR Q1/Q2, ISSN 2076-3417)  

---

## 一、 全局综述与 50 篇文献契合度总体结论

通过对 `/Users/alexsky/Documents/面向小语言模型（SLM）检索增强生成（RAG）的查询感知自适应上下文压缩与冗余过滤方法/` 目录下全部 **50 篇 PDF 原文（`[01]`–`[50]`）** 的逐篇全文精读（涵盖精确题录元数据、研究痛点、核心架构、数学公式、实验数据集与量化结果、局限性及契合度判定），得出如下核心审阅结论：

1. **整体契合度判定（100% 有效支撑、分层互补）**：全部 50 篇文献均围绕本课题的五大核心科学问题严密组织，无任何偏题或无效文献：
   - **第一梯队：核心直接契合与主实验基线/同赛道对标（29 篇，★★★★★）**：如 `[02] FIT-RAG`、`[06] LLMLingua-2`、`[07] LongLLMLingua`、`[09] RECOMP`、`[10] EXIT`、`[11] Provence`、`[13] AttnComp`、`[15] CPC`、`[16] TM2C2 Hybrid Fusion`、`[23] BGE`、`[24] BGE-M3`、`[25] RankRAG`、`[26] SETR`、`[27] Lost in the Middle`、`[28] Robust RALMs`、`[29] SC Falls Short`、`[30] U-NIAH`、`[32] GSM-IC`、`[33] GSM-DC`、`[34] Power of Noise`、`[35] RetRobust`、`[36] Chain-of-Note`、`[38] DRO`、`[39] MiniRAG`、`[40] DRAG`、`[41] Adaptive-RAG`、`[42] Self-RAG`、`[43] Speculative RAG`、`[46] Modular RAG`、`[49] LLM4IR`、`[50] In-Context RALM`。它们直接构成本文的对比基线、数学公理依据与核心创新靶点。
   - **第二梯队：重要方法论启发、机理反证与权威综述支撑（15 篇，★★★★☆）**：如 `[03] TeaRAG`、`[08] LLMLingua`（Eq. 9 算力倒挂公式）、`[12] CompAct`（77.5% 模型窗口 $\\le 512$ 统计）、`[14] Perception Compressor`、`[18] PARADE`（单点 vs 弥散查询 LNC1 公理）、`[19] KeyBLD`、`[21] LCR`、`[31] MechLight`（证明 `Qwen2.5-3B` 内部注意力存在严重位置偏置与停用词伪影）、`[37] QPP-GenRE`、`[44] OpenScholar`（128K 窗口 >10 段落崩溃实证）、`[45] RAG Survey`、`[47] Trustworthy RAG`、`[48] Resource-Efficient LLMs`。
   - **第三梯队：技术边界界定与正交路线对比（6 篇，★★★☆☆）**：如 `[01] LLM-DCP`（RL 离散词元剪枝破坏语法）、`[04] SelfCP`（软提示白盒注入，但实证了 7B 模型畏惧破碎离散词元）、`[05] FINCH`（白盒 KV Cache 压缩正交对比）、`[17] DLR/DHR`、`[20] Dense Retrieval Survey`、`[22] ARE`（原子事实熵减证明 $H(AF) < H(Q)$）。

2. **50 篇文献共同指向的清晰学术空白（即本文 QACF-RAG 的四大原创贡献）**：
   - **粒度与语法完整性矛盾**：以 `LLMLingua` `[08]`、`LongLLMLingua` `[07]`、`LLMLingua-2` `[06]`、`LLM-DCP` `[01]` 为代表的词元级（Token-level）压缩易删毁否定词、年份与罕见实体，导致 1.5B–7B 小语言模型陷入句法困惑（`[04], [10], [15]`）；而带文档标题锚点的**句子级抽取（Discourse-Anchored Sentence Extraction）**兼具零幻觉与高可读性（`[09], [10], [11], [40]`）。
   - **压缩算力倒挂与训练壁垒**：`LongLLMLingua`（46.39 TFLOPs）与 `EXIT`（35.44 TFLOPs + 90h A100 训练）压缩开销甚至超过轻量阅读器本身（`[08]` Eq. 9，`[10]` Table 2），`CompAct`（41.3s）、`Chain-of-Note`（19.7× 延迟）与 `MiniRAG`（67.5s）则存在严重延迟膨胀。本文提出**完全免训练（Training-Free）、亚百毫秒级**的端侧轻量压缩流水线。
   - **伪相关语义噪声与跨文档同质冗余**：纯稠密编码易被“高语义相似但实体错位”的干扰句欺骗（`[28], [34]`），且独立 Top-$k$ 打分导致多篇检索段落重复陈述同一常识而挤占多跳桥接证据（`[26] SETR`, `[38] DRO` Table 5）。本文依据 `[16] TM2C2` 有界凸组合公理融合深度交叉语义与稀疏词法实体信号，并引入**次模边际增益跨句冗余惩罚**。
   - **查询复杂度失配与首尾位置偏置**：结合 `[33]` 幂律误差 $E(m;rs) \\propto m^{\\delta(rs)}$ 与 `[13], [18], [41]` 查询复杂度分布特性，本文设计**复杂度与离散度调制的动态早停阈值**；同时联合 `[27] Lost in the Middle`（尾部近因效应）与 `[30] U-NIAH`（首部黄金记忆区不可被噪声污染），提出 **U 型双端锚定重排（U-Shaped Bi-Boundary Anchoring）**。

---

"""
    parts = []
    for i in range(1, 6):
        p_files = sorted(LIT_DIR.glob(f"Part{i}_*.md"))
        if p_files:
            parts.append(p_files[0].read_text(encoding="utf-8"))

    master_md = LIT_DIR / "50_Papers_Master_Analysis_Report.md"
    master_md.write_text(header + "\n\n---\n\n".join(parts), encoding="utf-8")
    print(f"Compiled Master Markdown Report: {master_md} ({master_md.stat().st_size / 1024:.1f} KB)")
    print(f"Compiled 50-Paper CSV Matrix:    {csv_path}")


if __name__ == "__main__":
    main()
