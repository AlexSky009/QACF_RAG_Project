#!/usr/bin/env bash
# ==============================================================================
# One-Click End-to-End Reproducibility Pipeline for QACF-RAG (Applied Sciences)
# Usage:
#   bash 03_Source_Code/reproduce_all.sh              # Resumable reproduction
#   bash 03_Source_Code/reproduce_all.sh --recompute  # Force full from-scratch SLM runs
# ==============================================================================
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_PY="${PROJECT_ROOT}/.venv/bin/python"
SCRIPTS_DIR="${PROJECT_ROOT}/03_Source_Code/scripts"
PAPER_DIR="${PROJECT_ROOT}/05_Paper_LaTeX_Applied_Sciences"

RECOMPUTE_ARGS=()
for arg in "$@"; do
    if [ "${arg}" = "--recompute" ] || [ "${arg}" = "--force" ]; then
        RECOMPUTE_ARGS=("--recompute")
    fi
done

if [ ! -x "${VENV_PY}" ]; then
    SYS_PY=""
    for candidate in python3.12 python3.11 python3; do
        if command -v "${candidate}" >/dev/null 2>&1; then
            SYS_PY="${candidate}"
            break
        fi
    done
    if [ -z "${SYS_PY}" ]; then
        echo "[Error] Python 3.11+ interpreter not found on PATH." >&2
        exit 1
    fi
    echo "[Setup] Creating virtual environment using ${SYS_PY}..."
    "${SYS_PY}" -m venv "${PROJECT_ROOT}/.venv"
    "${PROJECT_ROOT}/.venv/bin/pip" install --upgrade pip
    "${PROJECT_ROOT}/.venv/bin/pip" install -r "${PROJECT_ROOT}/03_Source_Code/requirements.txt"
fi

echo "[Step 0] Compiling 50-Paper Literature Review Report & CSV Matrix..."
"${VENV_PY}" "${SCRIPTS_DIR}/00_compile_literature_review.py"

echo "[Step 1] Verifying / Preparing Deterministic Disjoint Dev (300) & Test (1,500) Benchmark Splits..."
"${VENV_PY}" "${SCRIPTS_DIR}/01_prepare_datasets.py"

echo "[Step 2] Extracting Dual-Signal, Bi-Encoder & LLMLingua-2 Features..."
"${VENV_PY}" "${SCRIPTS_DIR}/02_extract_features.py"
"${VENV_PY}" "${SCRIPTS_DIR}/02b_profile_exact_qacf_latency.py"

echo "[Step 3] Running Dev Calibration, Main Comparisons, Ablations, Pareto, Prior Robustness & Cross-SLM Suite..."
if command -v caffeinate >/dev/null 2>&1; then
    caffeinate -di "${VENV_PY}" "${SCRIPTS_DIR}/03_run_experiments.py" "${RECOMPUTE_ARGS[@]}"
    caffeinate -di "${VENV_PY}" "${SCRIPTS_DIR}/03b_profile_steady_slm_latency.py"
else
    "${VENV_PY}" "${SCRIPTS_DIR}/03_run_experiments.py" "${RECOMPUTE_ARGS[@]}"
    "${VENV_PY}" "${SCRIPTS_DIR}/03b_profile_steady_slm_latency.py"
fi

echo "[Step 4] Generating Publication-Grade Vector PDF Figures (English & Chinese Figures 3--7)..."
"${VENV_PY}" "${SCRIPTS_DIR}/04_generate_figures.py"
"${VENV_PY}" "${SCRIPTS_DIR}/04b_generate_figures_cn.py"

for tex_candidate in \
    "${PROJECT_ROOT}/tools/TinyTeX/bin/universal-darwin" \
    "${HOME}/Library/TinyTeX/bin/universal-darwin"; do
    if [ -d "${tex_candidate}" ]; then
        export PATH="${tex_candidate}:${PATH}"
        break
    fi
done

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
