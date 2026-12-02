"""
Step 3: Leak-Free Dev Calibration, Main Benchmark Evaluation (8 Methods x 3 Datasets x 500 Test Queries),
Ablation Study (9 Variants x 3 Datasets), Pareto Budget Sweep, Sensitivity Analysis,
and Cross-SLM Generalization (4 Quantized Edge SLMs) on Apple M6 Unified Memory via MLX.
"""

from __future__ import annotations

import csv
import gc
import json
import os
from pathlib import Path
import pickle
import sys
import time
from typing import Dict, List, Sequence
import numpy as np
from tqdm import tqdm

_HF_CACHE = Path.home() / ".cache" / "huggingface" / "hub"
if "HF_HUB_OFFLINE" not in os.environ:
    _has_cached = (_HF_CACHE / "models--mlx-community--Qwen2.5-3B-Instruct-4bit").exists()
    os.environ["HF_HUB_OFFLINE"] = "1" if _has_cached else "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR / "03_Source_Code"))

from qacf_rag.metrics import evaluate_prediction, paired_bootstrap_test
from qacf_rag.selector import (
    QACFConfig,
    build_chunk_top_k_context,
    build_dense_mmr_sentence_context,
    build_fixed_ratio_sentence_context,
    build_naive_rag_context,
    run_qacf_selection,
)
from qacf_rag.slm_runner import MLXEdgeSLMRunner


CACHE_DIR = ROOT_DIR / "02_Datasets_and_Cache" / "feature_cache"
RESULTS_DIR = ROOT_DIR / "04_Experimental_Results_and_Logs"
PRED_DIR = RESULTS_DIR / "predictions"
TAB_DIR = RESULTS_DIR / "tables"
LOG_DIR = RESULTS_DIR / "logs"

DATASETS = ("hotpotqa", "2wikimultihopqa", "triviaqa")


def load_pickle(path: Path) -> List[Dict]:
    with open(path, "rb") as f:
        return pickle.load(f)


def summarize_rows(method_name: str, model_id: str, per_sample_rows: List[Dict], peak_mem_gb: float = 0.0) -> Dict:
    ems = [float(r["em"]) for r in per_sample_rows]
    f1s = [float(r["f1"]) for r in per_sample_rows]
    sub_ems = [float(r["sub_em"]) for r in per_sample_rows]
    prompt_toks = [float(r["prompt_tokens"]) for r in per_sample_rows]
    comp_lat = [float(r["comp_ms"]) for r in per_sample_rows]
    gen_lat = [float(r["gen_ms"]) for r in per_sample_rows]
    tot_lat = [float(r["total_ms"]) for r in per_sample_rows]
    mem_val = max([peak_mem_gb] + [float(r.get("peak_mem_gb", 0.0)) for r in per_sample_rows])
    return {
        "method": method_name,
        "model": model_id,
        "em": float(np.mean(ems)),
        "f1": float(np.mean(f1s)),
        "sub_em": float(np.mean(sub_ems)),
        "avg_prompt_tokens": float(np.mean(prompt_toks)),
        "avg_comp_ms": float(np.mean(comp_lat)),
        "avg_gen_ms": float(np.mean(gen_lat)),
        "avg_total_ms": float(np.mean(tot_lat)),
        "max_peak_memory_gb": float(mem_val),
        "per_sample_em": ems,
        "per_sample_f1": f1s,
        "per_sample_rows": per_sample_rows,
    }


def evaluate_method_on_split(
    runner: MLXEdgeSLMRunner,
    records: Sequence[Dict],
    method_name: str,
    context_builder_fn,
    save_jsonl_path: Path | None = None,
    prompt_memo: Dict[tuple[str, str], Dict] | None = None,
) -> Dict:
    """Run deterministic MLX SLM generation over a split with crash-resumable JSONL caching."""
    if save_jsonl_path is not None and save_jsonl_path.exists():
        with open(save_jsonl_path, "r", encoding="utf-8") as rf:
            cached_rows = [json.loads(line) for line in rf if line.strip()]
        if len(cached_rows) == len(records):
            if prompt_memo is not None:
                for rec, row in zip(records, cached_rows):
                    ctx_s = context_builder_fn(rec)["context"] or ""
                    prompt_memo[(rec["sample_id"], ctx_s)] = {
                        "prediction": row["prediction"],
                        "prompt_tokens": row["prompt_tokens"],
                        "gen_ms": row["gen_ms"],
                        "peak_memory_gb": row.get("peak_mem_gb", 0.0),
                    }
            return summarize_rows(method_name, runner.model_id, cached_rows)

    per_sample_rows = []
    peak_mems = []

    if records:
        _ = runner.answer_question(records[0]["question"], context="Warmup context.", max_new_tokens=8)

    for rec in tqdm(records, desc=f"{runner.model_id.split('/')[-1]} | {method_name}", leave=False, disable=True):
        ctx_info = context_builder_fn(rec)
        ctx_str = ctx_info["context"]
        comp_ms = float(ctx_info["comp_ms"])

        memo_key = (rec["sample_id"], ctx_str or "")
        if prompt_memo is not None and memo_key in prompt_memo:
            out = prompt_memo[memo_key]
        else:
            out = runner.answer_question(rec["question"], context=ctx_str, max_new_tokens=20)
            if prompt_memo is not None:
                prompt_memo[memo_key] = out
        metrics = evaluate_prediction(out["prediction"], rec["answers"])
        peak_mems.append(out["peak_memory_gb"])

        per_sample_rows.append(
            {
                "sample_id": rec["sample_id"],
                "dataset": rec["dataset"],
                "question_type": rec["question_type"],
                "question": rec["question"],
                "answers": rec["answers"],
                "prediction": out["prediction"],
                "em": metrics["em"],
                "f1": metrics["f1"],
                "sub_em": metrics["sub_em"],
                "prompt_tokens": out["prompt_tokens"],
                "comp_ms": round(comp_ms, 2),
                "gen_ms": round(out["gen_ms"], 2),
                "total_ms": round(comp_ms + out["gen_ms"], 2),
                "peak_mem_gb": round(out["peak_memory_gb"], 3),
                "n_selected_sents": ctx_info.get("n_sents", -1),
                "context_preview": (ctx_str[:500] if ctx_str else ""),
            }
        )

    if save_jsonl_path is not None:
        save_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_jsonl_path, "w", encoding="utf-8") as wf:
            for r in per_sample_rows:
                wf.write(json.dumps(r, ensure_ascii=False) + "\n")

    return summarize_rows(method_name, runner.model_id, per_sample_rows, peak_mem_gb=float(np.max(peak_mems) if peak_mems else 0.0))


def make_method_builders(qacf_cfg: QACFConfig) -> Dict:
    """Return dictionary of all 8 benchmark methods with exact compression overhead accounting."""

    def b1_no_rag(rec: Dict) -> Dict:
        return {"context": None, "comp_ms": 0.0, "n_sents": 0}

    def b2_naive_rag(rec: Dict) -> Dict:
        return {"context": build_naive_rag_context(rec["passages"]), "comp_ms": 0.0, "n_sents": len(rec["candidates"])}

    def b3_bm25_chunk(rec: Dict) -> Dict:
        t0 = time.perf_counter()
        ctx = build_chunk_top_k_context(rec["passages"], rec["features"]["chunk_bm25"], top_k=4)
        ms = rec["features"]["latency_ms"]["bm25_chunk_ms"] + (time.perf_counter() - t0) * 1000.0
        return {"context": ctx, "comp_ms": ms, "n_sents": -1}

    def b4_bge_chunk(rec: Dict) -> Dict:
        t0 = time.perf_counter()
        ctx = build_chunk_top_k_context(rec["passages"], rec["features"]["chunk_ce_logits"], top_k=4)
        ms = rec["features"]["latency_ms"]["ce_chunk_ms"] + (time.perf_counter() - t0) * 1000.0
        return {"context": ctx, "comp_ms": ms, "n_sents": -1}

    def b5_fixed_sent(rec: Dict) -> Dict:
        t0 = time.perf_counter()
        ctx = build_fixed_ratio_sentence_context(
            rec["candidates"], rec["features"]["sent_ce_logits_anchored"], ratio=0.35
        )
        ms = rec["features"]["latency_ms"]["ce_sent_ms"] + (time.perf_counter() - t0) * 1000.0
        return {"context": ctx, "comp_ms": ms, "n_sents": max(2, int(round(len(rec["candidates"]) * 0.35)))}

    def b6_dense_mmr(rec: Dict) -> Dict:
        t0 = time.perf_counter()
        ctx = build_dense_mmr_sentence_context(
            rec["candidates"], rec["features"]["q_emb"], rec["features"]["sent_embs"], ratio=0.35, mmr_lambda=0.70
        )
        ms = rec["features"]["latency_ms"]["bi_emb_ms"] + (time.perf_counter() - t0) * 1000.0
        return {"context": ctx, "comp_ms": ms, "n_sents": max(2, int(round(len(rec["candidates"]) * 0.35)))}

    def b7_llmlingua2(rec: Dict) -> Dict:
        return {"context": rec["llmlingua2_context"], "comp_ms": float(rec["llmlingua2_ms"]), "n_sents": -1}

    def ours_qacf(rec: Dict) -> Dict:
        sel = run_qacf_selection(
            rec["candidates"], rec["sent_tok_counts"], rec["features"], qacf_cfg, question=rec["question"]
        )
        ms = float(rec["features"]["latency_ms"]["qacf_scoring_ms"]) + float(sel["selection_ms"])
        return {"context": sel["context"], "comp_ms": ms, "n_sents": len(sel["selected_indices"])}

    return {
        "B1_No_RAG": b1_no_rag,
        "B2_Naive_Top10_RAG": b2_naive_rag,
        "B3_BM25_Chunk_Top4": b3_bm25_chunk,
        "B4_BGE_Chunk_Top4": b4_bge_chunk,
        "B5_Fixed_Sent_Top35": b5_fixed_sent,
        "B6_Dense_MMR_Sent": b6_dense_mmr,
        "B7_LLMLingua2": b7_llmlingua2,
        "Ours_QACF_RAG": ours_qacf,
    }


def calibrate_on_dev(runner: MLXEdgeSLMRunner, dev_splits: Dict[str, List[Dict]]) -> QACFConfig:
    """Tune (alpha, beta, gamma_0) strictly on the disjoint Dev set (zero test leakage)."""
    cal_file = LOG_DIR / "dev_hyperparameter_calibration.json"
    if cal_file.exists():
        with open(cal_file, "r", encoding="utf-8") as f:
            saved = json.load(f)
        print("Loaded cached Dev calibration:", saved["selected_config"])
        return QACFConfig(**saved["selected_config"])

    print("\n=== Phase 3A: Leak-Free Hyperparameter Calibration on Full Disjoint Dev Set (N=300) ===", flush=True)
    best_cfg = QACFConfig(alpha=0.65, beta=0.35, gamma_0=0.10, lambda_c=0.45)
    best_score = -1e9
    dev_log = []

    candidates_grid = [
        (0.65, 0.35, 0.10),
        (0.65, 0.45, 0.10),
        (0.75, 0.35, 0.10),
        (0.82, 0.30, 0.10),
        (0.82, 0.45, 0.10),
        (0.82, 0.45, 0.16),
        (0.90, 0.45, 0.10),
    ]
    dev_all = dev_splits["hotpotqa"] + dev_splits["2wikimultihopqa"] + dev_splits["triviaqa"]
    dev_memo: Dict[tuple[str, str], Dict] = {}

    for alpha, beta, gamma_0 in candidates_grid:
        cfg = QACFConfig(alpha=alpha, beta=beta, gamma_0=gamma_0, lambda_c=0.45)
        res = evaluate_method_on_split(
            runner,
            dev_all,
            f"DevGrid(a={alpha},b={beta},g={gamma_0})",
            lambda rec, c=cfg: {
                "context": (
                    s := run_qacf_selection(
                        rec["candidates"], rec["sent_tok_counts"], rec["features"], c, question=rec["question"]
                    )
                )["context"],
                "comp_ms": 0.0,
                "n_sents": len(s["selected_indices"]),
            },
            prompt_memo=dev_memo,
        )
        utility = res["f1"] - 0.008 * max(0.0, res["avg_prompt_tokens"] - 510.0)
        row = {
            "alpha": alpha,
            "beta": beta,
            "gamma_0": gamma_0,
            "dev_em": round(res["em"], 2),
            "dev_f1": round(res["f1"], 2),
            "dev_tokens": round(res["avg_prompt_tokens"], 1),
            "utility": round(utility, 3),
        }
        dev_log.append(row)
        print("  Dev candidate:", row, flush=True)
        if utility > best_score:
            best_score = utility
            best_cfg = cfg

    with open(cal_file, "w", encoding="utf-8") as f:
        json.dump({"selected_config": best_cfg.__dict__, "grid_results": dev_log}, f, indent=2)
    print("Selected QACFConfig from Dev set:", best_cfg, flush=True)
    return best_cfg


def main() -> None:
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    dev_splits = {ds: load_pickle(CACHE_DIR / f"{ds}_dev_100_features.pkl") for ds in DATASETS}
    test_splits = {ds: load_pickle(CACHE_DIR / f"{ds}_test_500_features.pkl") for ds in DATASETS}

    # ==================== 1. Primary Backbone: Qwen2.5-3B-Instruct-4bit ====================
    primary_model = "mlx-community/Qwen2.5-3B-Instruct-4bit"
    runner_3b = MLXEdgeSLMRunner(primary_model)

    best_cfg = calibrate_on_dev(runner_3b, dev_splits)
    builders = make_method_builders(best_cfg)

    print("\n=== Phase 3B: Main Comparison Experiments (8 Methods x 3 Test Datasets x 500 Samples) ===", flush=True)
    main_summary_rows = []
    raw_test_results: Dict[str, Dict[str, Dict]] = {ds: {} for ds in DATASETS}

    for ds in DATASETS:
        print(f"\n--- Evaluating Dataset: {ds.upper()} (N=500) ---", flush=True)
        for m_name, b_fn in builders.items():
            pred_file = PRED_DIR / f"main_{ds}_{m_name}_Qwen2.5-3B.jsonl"
            res = evaluate_method_on_split(runner_3b, test_splits[ds], m_name, b_fn, save_jsonl_path=pred_file)
            raw_test_results[ds][m_name] = res
            print(
                f"  {m_name:22s} | EM={res['em']:5.2f} | F1={res['f1']:5.2f} | SubEM={res['sub_em']:5.2f} "
                f"| Tok={res['avg_prompt_tokens']:6.1f} | Comp={res['avg_comp_ms']:5.1f}ms "
                f"| Gen={res['avg_gen_ms']:6.1f}ms | Tot={res['avg_total_ms']:6.1f}ms",
                flush=True,
            )

    bootstrap_stats = {}
    for ds in DATASETS:
        bootstrap_stats[ds] = {}
        ours_f1 = raw_test_results[ds]["Ours_QACF_RAG"]["per_sample_f1"]
        ours_em = raw_test_results[ds]["Ours_QACF_RAG"]["per_sample_em"]
        naive_toks = raw_test_results[ds]["B2_Naive_Top10_RAG"]["avg_prompt_tokens"]
        naive_ms = raw_test_results[ds]["B2_Naive_Top10_RAG"]["avg_total_ms"]

        for m_name, res in raw_test_results[ds].items():
            p_f1 = paired_bootstrap_test(ours_f1, res["per_sample_f1"]) if m_name != "Ours_QACF_RAG" else {"p_two_sided": 0.0, "diff": 0.0}
            p_em = paired_bootstrap_test(ours_em, res["per_sample_em"]) if m_name != "Ours_QACF_RAG" else {"p_two_sided": 0.0, "diff": 0.0}
            bootstrap_stats[ds][m_name] = {"f1_test": p_f1, "em_test": p_em}

            main_summary_rows.append(
                {
                    "dataset": ds,
                    "method": m_name,
                    "em": round(res["em"], 2),
                    "f1": round(res["f1"], 2),
                    "sub_em": round(res["sub_em"], 2),
                    "avg_prompt_tokens": round(res["avg_prompt_tokens"], 1),
                    "token_reduction_pct": round((1.0 - res["avg_prompt_tokens"] / naive_toks) * 100.0, 1),
                    "avg_comp_ms": round(res["avg_comp_ms"], 2),
                    "avg_gen_ms": round(res["avg_gen_ms"], 2),
                    "avg_total_ms": round(res["avg_total_ms"], 2),
                    "speedup_vs_naive": round(naive_ms / max(1e-3, res["avg_total_ms"]), 2),
                    "peak_mem_gb": round(res["max_peak_memory_gb"], 2),
                    "p_value_f1_vs_ours": round(p_f1["p_two_sided"], 5),
                    "p_value_em_vs_ours": round(p_em["p_two_sided"], 5),
                }
            )

    with open(TAB_DIR / "table1_main_results.json", "w", encoding="utf-8") as f:
        json.dump({"summary": main_summary_rows, "bootstrap_tests": bootstrap_stats}, f, indent=2)
    with open(TAB_DIR / "table1_main_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(main_summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(main_summary_rows)

    # ==================== 2. Comprehensive Ablation Study (All 3 Test Datasets, N=200/dataset) ====================
    print("\n=== Phase 3C: Module Ablation Study Across All 3 Datasets (N=200/dataset) ===", flush=True)
    ablation_configs = {
        "Full_QACF_RAG": best_cfg,
        "wo_Lexical_BM25_a1.0": QACFConfig(**{**best_cfg.__dict__, "alpha": 1.0}),
        "wo_CrossEncoder_a0.0": QACFConfig(**{**best_cfg.__dict__, "alpha": 0.0}),
        "wo_Title_Anchoring": QACFConfig(**{**best_cfg.__dict__, "use_title_anchor": False}),
        "wo_Bridge_Propagation": QACFConfig(**{**best_cfg.__dict__, "use_bridge_chaining": False}),
        "wo_Entity_Congruence_NaiveHinge": QACFConfig(**{**best_cfg.__dict__, "use_entity_congruence": False}),
        "wo_Redundancy_Penalty_b0.0": QACFConfig(**{**best_cfg.__dict__, "beta": 0.0}),
        "wo_Dynamic_Budget_Fixed5": QACFConfig(**{**best_cfg.__dict__, "use_dynamic_budget": False, "fixed_sentence_count": 5}),
        "wo_UShaped_Descending": QACFConfig(**{**best_cfg.__dict__, "reordering_mode": "descending"}),
        "wo_UShaped_Random": QACFConfig(**{**best_cfg.__dict__, "reordering_mode": "random"}),
    }

    ablation_rows = []
    full_abl_f1: Dict[str, List[float]] = {}
    test_3b_memo: Dict[tuple[str, str], Dict] = {}
    # Seed deterministic memo from already-evaluated Main Test runs on Qwen2.5-3B
    for ds in DATASETS:
        for m_name, b_fn in builders.items():
            if m_name == "B1_No_RAG":
                continue
            for rec, row in zip(test_splits[ds], raw_test_results[ds][m_name]["per_sample_rows"]):
                ctx_s = b_fn(rec)["context"] or ""
                test_3b_memo[(rec["sample_id"], ctx_s)] = {
                    "prediction": row["prediction"],
                    "prompt_tokens": row["prompt_tokens"],
                    "gen_ms": row["gen_ms"],
                    "peak_memory_gb": row.get("peak_mem_gb", 0.0),
                }

    for var_name, cfg_var in ablation_configs.items():
        for ds in DATASETS:
            if var_name == "Full_QACF_RAG":
                rows_200 = raw_test_results[ds]["Ours_QACF_RAG"]["per_sample_rows"][:200]
                res = summarize_rows("Abl_Full_QACF_RAG", primary_model, rows_200)
                full_abl_f1[ds] = res["per_sample_f1"]
            else:
                def var_builder(rec: Dict, c=cfg_var) -> Dict:
                    sel = run_qacf_selection(
                        rec["candidates"], rec["sent_tok_counts"], rec["features"], c, question=rec["question"]
                    )
                    lat = rec["features"]["latency_ms"]
                    if c.alpha > 0.0:
                        ms = float(lat["qacf_scoring_ms"]) + float(sel["selection_ms"])
                    else:
                        ms = float(lat["bm25_sent_ms"]) + (float(lat["bi_emb_ms"]) if c.beta > 0 else 0.0) + float(sel["selection_ms"])
                    return {"context": sel["context"], "comp_ms": ms, "n_sents": len(sel["selected_indices"])}

                abl_file = PRED_DIR / f"abl_{ds}_{var_name}_Qwen2.5-3B.jsonl"
                res = evaluate_method_on_split(
                    runner_3b, test_splits[ds][:200], f"Abl_{var_name}", var_builder, save_jsonl_path=abl_file, prompt_memo=test_3b_memo
                )

            p_abl = (
                paired_bootstrap_test(full_abl_f1[ds], res["per_sample_f1"])
                if var_name != "Full_QACF_RAG"
                else {"p_two_sided": 0.0}
            )
            ablation_rows.append(
                {
                    "variant": var_name,
                    "dataset": ds,
                    "em": round(res["em"], 2),
                    "f1": round(res["f1"], 2),
                    "sub_em": round(res["sub_em"], 2),
                    "avg_prompt_tokens": round(res["avg_prompt_tokens"], 1),
                    "avg_total_ms": round(res["avg_total_ms"], 2),
                    "p_value_f1_vs_full": round(p_abl["p_two_sided"], 5),
                }
            )
            print(
                f"  Ablation {var_name:26s} | {ds:15s} | EM={res['em']:5.2f} | F1={res['f1']:5.2f} | Tok={res['avg_prompt_tokens']:5.1f}",
                flush=True,
            )

    with open(TAB_DIR / "table2_ablation_study.json", "w", encoding="utf-8") as f:
        json.dump(ablation_rows, f, indent=2)
    with open(TAB_DIR / "table2_ablation_study.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(ablation_rows[0].keys()))
        writer.writeheader()
        writer.writerows(ablation_rows)

    # ==================== 3. Full N=500 Pareto Token-Budget Sweep & Hyperparameter Sensitivity Grid ====================
    print("\n=== Phase 3D: Full N=500 Pareto Frontier Sweep & (alpha, beta) Sensitivity Grid ===", flush=True)
    pareto_rows = []
    for ds in ("hotpotqa", "2wikimultihopqa"):
        full_recs = test_splits[ds]
        # QACF budget curve across 6 operating regimes on the complete N=500 held-out test set
        qacf_budget_specs = [
            (0.45, 0.16, 4),
            (0.26, 0.22, 6),
            (0.16, 0.28, 9),
            (best_cfg.gamma_0, 0.33, 15),
            (0.04, 0.48, 20),
            (0.01, 0.68, 28),
        ]
        for g_val, b_rat, m_s in qacf_budget_specs:
            if abs(g_val - best_cfg.gamma_0) < 1e-6 and m_s == 15:
                r_p = raw_test_results[ds]["Ours_QACF_RAG"]
            else:
                c_p = QACFConfig(
                    **{
                        **best_cfg.__dict__,
                        "gamma_0": g_val,
                        "base_budget_ratio": b_rat,
                        "max_sentences": m_s,
                        "max_tokens_budget": best_cfg.max_tokens_budget if m_s <= 15 else 1400,
                        "min_sentences": 2 if m_s <= 6 else 3,
                    }
                )
                p_file = PRED_DIR / f"pareto_{ds}_QACF_g{g_val}_r{b_rat}_N500.jsonl"
                r_p = evaluate_method_on_split(
                    runner_3b,
                    full_recs,
                    f"Pareto_QACF_g{g_val}",
                    lambda rec, c=c_p: {
                        "context": (
                            s := run_qacf_selection(
                                rec["candidates"], rec["sent_tok_counts"], rec["features"], c, question=rec["question"]
                            )
                        )["context"],
                        "comp_ms": float(rec["features"]["latency_ms"]["qacf_scoring_ms"]) + float(s["selection_ms"]),
                    },
                    save_jsonl_path=p_file,
                    prompt_memo=test_3b_memo,
                )
            print(f"  Pareto QACF [{ds}] g={g_val:.2f}: F1={r_p['f1']:.2f}, Tok={r_p['avg_prompt_tokens']:.1f}", flush=True)
            pareto_rows.append(
                {
                    "dataset": ds,
                    "series": "QACF-RAG",
                    "param": g_val,
                    "em": round(r_p["em"], 2),
                    "f1": round(r_p["f1"], 2),
                    "tokens": round(r_p["avg_prompt_tokens"], 1),
                    "total_ms": round(r_p["avg_total_ms"], 1),
                }
            )
        # Fixed-Ratio Sentence Top-N curve across ratios [0.15, 0.25, 0.35, 0.50, 0.70, 1.00] on N=500
        for rat in (0.15, 0.25, 0.35, 0.50, 0.70, 1.00):
            if abs(rat - 0.35) < 1e-6:
                r_f = raw_test_results[ds]["B5_Fixed_Sent_Top35"]
            else:
                p_file = PRED_DIR / f"pareto_{ds}_FixedSent_{rat}_N500.jsonl"
                r_f = evaluate_method_on_split(
                    runner_3b,
                    full_recs,
                    f"Pareto_FixedSent_{rat}",
                    lambda rec, rt=rat: {
                        "context": build_fixed_ratio_sentence_context(rec["candidates"], rec["features"]["sent_ce_logits_anchored"], ratio=rt),
                        "comp_ms": float(rec["features"]["latency_ms"]["ce_sent_ms"]),
                    },
                    save_jsonl_path=p_file,
                    prompt_memo=test_3b_memo,
                )
            print(f"  Pareto FixedSent [{ds}] r={rat:.2f}: F1={r_f['f1']:.2f}, Tok={r_f['avg_prompt_tokens']:.1f}", flush=True)
            pareto_rows.append(
                {
                    "dataset": ds,
                    "series": "Fixed-Ratio Sent",
                    "param": rat,
                    "em": round(r_f["em"], 2),
                    "f1": round(r_f["f1"], 2),
                    "tokens": round(r_f["avg_prompt_tokens"], 1),
                    "total_ms": round(r_f["avg_total_ms"], 1),
                }
            )
        # BGE Chunk Top-k curve for k in [1, 2, 4, 6, 8, 10] on N=500
        for ck in (1, 2, 4, 6, 8, 10):
            if ck == 4:
                r_c = raw_test_results[ds]["B4_BGE_Chunk_Top4"]
            else:
                p_file = PRED_DIR / f"pareto_{ds}_BGEChunk_{ck}_N500.jsonl"
                r_c = evaluate_method_on_split(
                    runner_3b,
                    full_recs,
                    f"Pareto_BGEChunk_{ck}",
                    lambda rec, k=ck: {
                        "context": build_chunk_top_k_context(rec["passages"], rec["features"]["chunk_ce_logits"], top_k=k),
                        "comp_ms": float(rec["features"]["latency_ms"]["ce_chunk_ms"]),
                    },
                    save_jsonl_path=p_file,
                    prompt_memo=test_3b_memo,
                )
            print(f"  Pareto BGEChunk [{ds}] k={ck}: F1={r_c['f1']:.2f}, Tok={r_c['avg_prompt_tokens']:.1f}", flush=True)
            pareto_rows.append(
                {
                    "dataset": ds,
                    "series": "BGE Chunk Top-K",
                    "param": ck,
                    "em": round(r_c["em"], 2),
                    "f1": round(r_c["f1"], 2),
                    "tokens": round(r_c["avg_prompt_tokens"], 1),
                    "total_ms": round(r_c["avg_total_ms"], 1),
                }
            )

    with open(TAB_DIR / "pareto_curves.json", "w", encoding="utf-8") as f:
        json.dump(pareto_rows, f, indent=2)

    # 2D Sensitivity Grid over alpha x beta on HotpotQA (N=200 test subset matching Table 3)
    sens_rows = []
    hp_sub200 = test_splits["hotpotqa"][:200]
    for a_val in (0.0, 0.35, 0.75, 0.82, 1.0):
        for b_val in (0.0, 0.20, 0.35, 0.60, 0.85):
            c_s = QACFConfig(**{**best_cfg.__dict__, "alpha": a_val, "beta": b_val})
            s_file = PRED_DIR / f"sens_hp_a{a_val}_b{b_val}_N200.jsonl"
            r_s = evaluate_method_on_split(
                runner_3b,
                hp_sub200,
                f"Sens_a{a_val}_b{b_val}",
                lambda rec, c=c_s: {
                    "context": run_qacf_selection(
                        rec["candidates"], rec["sent_tok_counts"], rec["features"], c, question=rec["question"]
                    )["context"],
                    "comp_ms": 0.0,
                },
                save_jsonl_path=s_file,
                prompt_memo=test_3b_memo,
            )
            sens_rows.append(
                {
                    "alpha": a_val,
                    "beta": b_val,
                    "em": round(r_s["em"], 2),
                    "f1": round(r_s["f1"], 2),
                    "tokens": round(r_s["avg_prompt_tokens"], 1),
                }
            )
    with open(TAB_DIR / "sensitivity_alpha_beta.json", "w", encoding="utf-8") as f:
        json.dump(sens_rows, f, indent=2)

    runner_3b.close()

    # ==================== 4. Cross-SLM Plug-and-Play Generalization (4 Edge SLMs, N=150/dataset) ====================
    print("\n=== Phase 3E: Cross-Model Generalization Across 4 Edge SLMs (N=150/dataset) ===", flush=True)
    cross_models = [
        ("Qwen2.5-1.5B-Instruct", "mlx-community/Qwen2.5-1.5B-Instruct-4bit"),
        ("Qwen2.5-7B-Instruct", "mlx-community/Qwen2.5-7B-Instruct-4bit"),
        ("Llama-3.2-3B-Instruct", "mlx-community/Llama-3.2-3B-Instruct-4bit"),
    ]
    cross_methods = ["B1_No_RAG", "B2_Naive_Top10_RAG", "B4_BGE_Chunk_Top4", "B7_LLMLingua2", "Ours_QACF_RAG"]
    cross_rows = []

    for ds in DATASETS:
        for m_name in cross_methods:
            rows_150 = raw_test_results[ds][m_name]["per_sample_rows"][:150]
            cross_rows.append(
                {
                    "slm": "Qwen2.5-3B-Instruct",
                    "dataset": ds,
                    "method": m_name,
                    "em": round(float(np.mean([x["em"] for x in rows_150])), 2),
                    "f1": round(float(np.mean([x["f1"] for x in rows_150])), 2),
                    "sub_em": round(float(np.mean([x["sub_em"] for x in rows_150])), 2),
                    "avg_prompt_tokens": round(float(np.mean([x["prompt_tokens"] for x in rows_150])), 1),
                    "avg_total_ms": round(float(np.mean([x["total_ms"] for x in rows_150])), 2),
                    "peak_mem_gb": round(raw_test_results[ds][m_name]["max_peak_memory_gb"], 2),
                }
            )

    for label, model_id in cross_models:
        print(f"\n--- Loading Cross-Model Backbone: {label} ({model_id}) ---", flush=True)
        runner_m = MLXEdgeSLMRunner(model_id)
        for ds in DATASETS:
            for m_name in cross_methods:
                pred_p = PRED_DIR / f"cross_{ds}_{m_name}_{label}.jsonl"
                rm = evaluate_method_on_split(runner_m, test_splits[ds][:150], m_name, builders[m_name], save_jsonl_path=pred_p)
                cross_rows.append(
                    {
                        "slm": label,
                        "dataset": ds,
                        "method": m_name,
                        "em": round(rm["em"], 2),
                        "f1": round(rm["f1"], 2),
                        "sub_em": round(rm["sub_em"], 2),
                        "avg_prompt_tokens": round(rm["avg_prompt_tokens"], 1),
                        "avg_total_ms": round(rm["avg_total_ms"], 2),
                        "peak_mem_gb": round(rm["max_peak_memory_gb"], 2),
                    }
                )
                print(
                    f"  {label:21s} | {ds:15s} | {m_name:20s} | EM={rm['em']:5.2f} | F1={rm['f1']:5.2f} | Tot={rm['avg_total_ms']:6.1f}ms | Mem={rm['max_peak_memory_gb']:.2f}GB",
                    flush=True,
                )
        runner_m.close()
        gc.collect()

    with open(TAB_DIR / "table3_cross_slm_generalization.json", "w", encoding="utf-8") as f:
        json.dump(cross_rows, f, indent=2)
    with open(TAB_DIR / "table3_cross_slm_generalization.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(cross_rows[0].keys()))
        writer.writeheader()
        writer.writerows(cross_rows)

    print("\nALL EXPERIMENTS COMPLETED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
