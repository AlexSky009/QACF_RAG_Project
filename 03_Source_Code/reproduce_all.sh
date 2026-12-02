#!/usr/bin/env bash
# ==============================================================================
# One-Click End-to-End Reproducibility Pipeline for QACF-RAG (Applied Sciences)
# Hardware Target: Apple Silicon Mac (MPS + MLX Unified Memory, >= 16 GB RAM)
# ==============================================================================
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_PY="${PROJECT_ROOT}/.venv/bin/python"
SCRIPTS_DIR="${PROJECT_ROOT}/03_Source_Code/scripts"
PAPER_DIR="${PROJECT_ROOT}/05_Paper_LaTeX_Applied_Sciences"
TEX_BIN="${PROJECT_ROOT}/tools/TinyTeX/bin/universal-darwin"

if [ ! -x "${VENV_PY}" ]; then
    echo "[Setup] Creating Python 3.11 virtual environment..."
    python3.11 -m venv "${PROJECT_ROOT}/.venv"
    "${PROJECT_ROOT}/.venv/bin/pip" install --upgrade pip
    "${PROJECT_ROOT}/.venv/bin/pip" install -r "${PROJECT_ROOT}/03_Source_Code/requirements.txt"
fi

echo "[Step 0] Compiling 50-Paper Literature Review Report & CSV Matrix..."
"${VENV_PY}" "${SCRIPTS_DIR}/00_compile_literature_review.py"

echo "[Step 1] Preparing Deterministic Disjoint Dev (300) & Test (1,500) Benchmark Splits..."
"${VENV_PY}" "${SCRIPTS_DIR}/01_prepare_datasets.py"

echo "[Step 2] Extracting Dual-Signal, Bi-Encoder & LLMLingua-2 Features on Apple MPS..."
"${VENV_PY}" "${SCRIPTS_DIR}/02_extract_features.py"
"${VENV_PY}" "${SCRIPTS_DIR}/02b_profile_exact_qacf_latency.py"

echo "[Step 3] Running Dev Calibration, Main Comparisons, Ablations, Pareto & Cross-SLM Suite..."
if command -v caffeinate >/dev/null 2>&1; then
    caffeinate -di "${VENV_PY}" "${SCRIPTS_DIR}/03_run_experiments.py"
else
    "${VENV_PY}" "${SCRIPTS_DIR}/03_run_experiments.py"
fi

echo "[Step 4] Generating Publication-Grade Vector PDF Figures (English & Chinese Figures 3--7)..."
"${VENV_PY}" "${SCRIPTS_DIR}/04_generate_figures.py"
"${VENV_PY}" "${SCRIPTS_DIR}/04b_generate_figures_cn.py"

if [ -d "${TEX_BIN}" ]; then
    export PATH="${TEX_BIN}:${PATH}"
fi

if command -v pdflatex >/dev/null 2>&1; then
    echo "[Step 5a] Compiling English MDPI Applied Sciences LaTeX Manuscript (submit mode)..."
    cd "${PAPER_DIR}"
    pdflatex -interaction=nonstopmode main.tex
    pdflatex -interaction=nonstopmode main.tex
    echo "[Done] English manuscript compiled successfully: ${PAPER_DIR}/main.pdf"
fi

if command -v xelatex >/dev/null 2>&1; then
    echo "[Step 5b] Compiling Chinese MDPI Applied Sciences LaTeX Manuscript..."
    cd "${PAPER_DIR}"
    xelatex -interaction=nonstopmode main_cn.tex
    xelatex -interaction=nonstopmode main_cn.tex
    echo "[Done] Chinese manuscript compiled successfully: ${PAPER_DIR}/main_cn.pdf"
fi
