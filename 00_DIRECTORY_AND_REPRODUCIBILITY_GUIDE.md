# QACF-RAG Project Directory Guide & Full Reproducibility Manual

- **Research Topic**: *Query-Aware Adaptive Context Compression and Redundancy-Filtered Retrieval-Augmented Generation for Lightweight Language Models (QACF-RAG)*
- **Author & Affiliation**: Yuntian Lan (蓝昀天), School of AI and Advanced Computing, Xi'an Jiaotong-Liverpool University, 111 Ren'ai Road, Suzhou Industrial Park, Suzhou 215123, China (`Yuntian.Lan26@student.xjtlu.edu.cn`)
- **Target Journal**: MDPI *Applied Sciences* (ISSN 2076-3417, Official Template `v6.5e`)
- **Workspace Root**: `/Users/alexsky/Documents/Applied_Sciences_QACF_RAG_Project/`
- **GitHub Repository**: `https://github.com/AlexSky009/QACF_RAG_Project.git`
- **Hardware Executed On**: Apple MacBook Pro (Apple M6 SoC, 32 GB Unified Memory, macOS 27 Build 26A8425, Python 3.11.18, PyTorch 2.15.0 MPS FP16 + Apple MLX 0.32.5 4-bit)

## 1. Directory Layout & File Inventory

1. **`README.md` / `00_DIRECTORY_AND_REPRODUCIBILITY_GUIDE.md` / `00_项目文件目录说明与完整复现指南.md`**  
   Bilingual (English & Chinese) master inventory explaining every directory, file, checksum, experimental protocol, and one-click reproduction workflow.
2. **`01_Literature_Review_50_Papers/`**  
   - `50_Papers_Master_Analysis_Report.md` & `.pdf`: Structured deep analysis of background RAG and context compression literature across theme, architecture, experimental setup, mathematical formulation, limitations, and citation suitability.
   - `50_Papers_Suitability_Matrix.csv`: Structured suitability & citation mapping matrix.
   - `Part1_Papers_01_to_10.md` .. `Part5_Papers_41_to_50.md`: Modular 10-paper analytical volumes.
3. **`02_Datasets_and_Cache/`**  
   - `raw_splits/dataset_manifest.json`: Deterministic split manifest (`seed=2026`) with SHA-256 checksums proving zero overlap between the full Development Set (`300` queries, `100` per benchmark) and Test Set (`1,500` queries, `500` per benchmark) across *HotpotQA*, *2WikiMultiHopQA*, and *TriviaQA*.
   - `feature_cache/*_features.pkl` *(regenerated locally via `02_extract_features.py`; excluded from Git due to 176 MB binary size)*: Cached title-anchored candidate sentences, Qwen2.5 token counts, Okapi BM25 lexical salience, `bge-small-en-v1.5` embeddings, `bge-reranker-base` probabilities, `LLMLingua-2` compressed prompts, and warmed-up steady-state MPS latencies.
4. **`03_Source_Code/`**  
   - `qacf_rag/`: Core modular Python package (`decomposition.py`, `scoring.py`, `selector.py` with **EC-Hinge** entity-congruent redundancy suppression, `slm_runner.py`, `metrics.py`).
   - `scripts/`: Step-by-step reproducible scripts (`01_prepare_datasets.py`, `02_extract_features.py`, `02b_profile_exact_qacf_latency.py`, `03_run_experiments.py`, `03b_profile_steady_slm_latency.py`, `04_generate_figures.py`, `04b_generate_figures_cn.py`).
   - `reproduce_all.sh` & `requirements.txt`: End-to-end one-command reproduction script and pinned package versions.
5. **`04_Experimental_Results_and_Logs/`**  
   - `tables/`: `table1_main_results.{csv,json}`, `table2_ablation_study.{csv,json}` (9 ablations), `table3_cross_slm_generalization.{csv,json}` (4 SLMs), `pareto_curves.json` (full $N=500$ sweep), `sensitivity_alpha_beta.json` ($5 \times 5$ grid).
   - `predictions/`: Per-sample JSONL prediction logs across all benchmarks, baselines, ablations, Pareto sweeps, and 4 quantized SLMs.
   - `logs/`: `full_experiment_execution.log` and `dev_hyperparameter_calibration.json` (`N=300` Dev calibration: $\alpha=0.75, \beta=0.35, \gamma_0=0.10$).
6. **`05_Paper_LaTeX_Applied_Sciences/`**  
   - `main.pdf` & `main_submit.pdf`: English manuscript formatted strictly with official MDPI *Applied Sciences* `Definitions/mdpi.cls` (`v6.5e`, line-numbered `submit` mode, zero `Overfull \hbox`, 100% verified `2024–2026` ACS references).
   - `main_cn.pdf`: Complete Chinese manuscript compiled via `XeLaTeX` with localized vector figures and 1-to-1 mathematical/experimental parity.
   - `Cover_Letter.pdf` & `Applied_Sciences_QACF_RAG_LaTeX_Submission.zip`: Ready-to-upload MDPI SuSy submission package.

## 2. Quick Reproduction Commands

```bash
# Full end-to-end pipeline
cd /Users/alexsky/Documents/Applied_Sciences_QACF_RAG_Project
bash 03_Source_Code/reproduce_all.sh
```
