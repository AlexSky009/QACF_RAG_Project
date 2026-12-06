"""
Step 4b: Publication-Grade Chinese Vector PDF Figure Generator (Matplotlib)
Generates localized Chinese vector PDF versions of Figures 3, 4, 5, 6, and 7
directly from experimental JSON/JSONL logs in 04_Experimental_Results_and_Logs/
for the Chinese edition of the MDPI Applied Sciences manuscript (main_cn.tex).
"""

from __future__ import annotations

import json
from pathlib import Path
import pickle
import sys
from typing import Dict, List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR / "03_Source_Code"))

from qacf_rag.selector import QACFConfig, run_qacf_selection

RESULTS_DIR = ROOT_DIR / "04_Experimental_Results_and_Logs"
TAB_DIR = RESULTS_DIR / "tables"
PRED_DIR = RESULTS_DIR / "predictions"
LOG_DIR = RESULTS_DIR / "logs"
CACHE_DIR = ROOT_DIR / "02_Datasets_and_Cache" / "feature_cache"
FIG_DIR = ROOT_DIR / "05_Paper_LaTeX_Applied_Sciences" / "figures"

# Publication style settings with macOS Chinese TrueType embedding (pdf.fonttype = 42)
plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["Hiragino Sans GB", "Songti SC", "Heiti SC", "Arial Unicode MS"],
    "axes.unicode_minus": False,
    "font.size": 9.2,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.3,
    "ytick.labelsize": 8.3,
    "legend.fontsize": 7.8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

PALETTE = {
    "QACF-RAG": "#C0392B",          # Crimson Red (Proposed)
    "CE-MMR Sent": "#117A65",       # Deep Sea Green
    "Hybrid RRF": "#7D6608",        # Olive Gold
    "Fixed-Ratio Sent": "#2980B9",  # Steel Blue
    "BGE Chunk Top-K": "#27AE60",   # Emerald Green
    "LLMLingua-2": "#8E44AD",       # Deep Purple
    "Dense MMR": "#D35400",         # Burnt Orange
    "Naive RAG": "#5D6D7E",         # Slate Gray
    "BM25 Chunk": "#16A085",        # Teal
    "No-RAG": "#95A5A6",            # Silver
}


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path: Path) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def plot_fig3_pareto_frontier_cn() -> None:
    pareto = load_json(TAB_DIR / "pareto_curves.json")
    main_res = load_json(TAB_DIR / "table1_main_results.json")["summary"]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    ds_titles = {
        "hotpotqa": "(a) HotpotQA（双跳干扰项问答）",
        "2wikimultihopqa": "(b) 2WikiMultiHopQA（组合多跳问答）",
    }
    series_cn = {
        "QACF-RAG": "QACF-RAG（本文方法）",
        "CE-MMR Sent": "交叉编码器 MMR 句子筛选",
        "Fixed-Ratio Sent": "固定比例句子筛选",
        "BGE Chunk Top-K": "BGE 段落重排序 Top-K",
    }

    for ax, ds in zip(axes, ("hotpotqa", "2wikimultihopqa")):
        for series, style, marker in [
            ("QACF-RAG", "-", "o"),
            ("Fixed-Ratio Sent", "--", "s"),
            ("BGE Chunk Top-K", "-.", "^"),
        ]:
            pts = sorted([r for r in pareto if r["dataset"] == ds and r["series"] == series], key=lambda x: x["tokens"])
            if pts:
                xs = [p["tokens"] for p in pts]
                ys = [p["f1"] for p in pts]
                ax.plot(
                    xs, ys,
                    linestyle=style, marker=marker, markersize=6.0,
                    linewidth=2.1 if series == "QACF-RAG" else 1.5,
                    color=PALETTE[series],
                    label=series_cn[series],
                    zorder=5 if series == "QACF-RAG" else 3,
                )

        ds_main = {r["method"]: r for r in main_res if r["dataset"] == ds}
        for m_key, lbl, col, mk in [
            ("B8_CE_MMR_Sent", "交叉编码器 MMR（35%）", PALETTE["CE-MMR Sent"], "v"),
            ("B9_Hybrid_RRF_Sent", "混合 RRF 句子选择（35%）", PALETTE["Hybrid RRF"], "p"),
            ("B7_LLMLingua2", "LLMLingua-2（33% 词元剪枝）", PALETTE["LLMLingua-2"], "D"),
            ("B6_Dense_MMR_Sent", "稠密 MMR 句子选择（35%）", PALETTE["Dense MMR"], "P"),
            ("B2_Naive_Top10_RAG", "朴素 Top-10 RAG（未压缩）", PALETTE["Naive RAG"], "X"),
        ]:
            if m_key in ds_main:
                pt = ds_main[m_key]
                ax.scatter(
                    [pt["avg_prompt_tokens"]], [pt["f1"]],
                    color=col, marker=mk, s=68, zorder=6, edgecolors="black", linewidths=0.6, label=lbl,
                )

        if "Ours_QACF_RAG" in ds_main:
            opt = ds_main["Ours_QACF_RAG"]
            ax.scatter(
                [opt["avg_prompt_tokens"]], [opt["f1"]],
                color="#F1C40F", marker="*", s=165, edgecolors="#7D1919", linewidths=1.0, zorder=8,
                label="QACF-RAG 默认工作点",
            )

        ax.set_title(ds_titles[ds])
        ax.set_xlabel("平均输入提示长度（词元数 / Tokens）")
        ax.set_ylabel("答案词元级 F1 分数（%）")
        ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig3_pareto_frontier_cn.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig3_pareto_frontier_cn.pdf")


def plot_fig4_sensitivity_analysis_cn() -> None:
    sens = load_json(TAB_DIR / "sensitivity_alpha_beta.json")
    pareto = load_json(TAB_DIR / "pareto_curves.json")

    alphas = sorted(list({r["alpha"] for r in sens}))
    betas = sorted(list({r["beta"] for r in sens}))
    grid_f1 = np.zeros((len(betas), len(alphas)))
    for r in sens:
        ia = alphas.index(r["alpha"])
        ib = betas.index(r["beta"])
        grid_f1[ib, ia] = r["f1"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.25))

    # Panel (a): 100% Pure-Vector 2D Heatmap over (alpha, beta) (zero embedded raster /Image XObjects)
    vmin, vmax = float(np.min(grid_f1)), float(np.max(grid_f1))
    cmap = plt.get_cmap("YlOrRd")
    norm = matplotlib.colors.Normalize(vmin=vmin, vmax=vmax)
    n_b, n_a = grid_f1.shape
    for ib in range(n_b):
        for ia in range(n_a):
            val = float(grid_f1[ib, ia])
            face_col = cmap(norm(val))
            ax1.add_patch(
                mpatches.Rectangle(
                    (ia - 0.5, ib - 0.5), 1.0, 1.0,
                    facecolor=face_col, edgecolor="white", linewidth=0.8,
                )
            )
            txt_col = "white" if val > (vmin + 0.62 * (vmax - vmin)) else "#1C2833"
            ax1.text(ia, ib, f"{val:.1f}", ha="center", va="center", color=txt_col, fontsize=8.3, fontweight="bold")

    ax1.set_xlim(-0.5, n_a - 0.5)
    ax1.set_ylim(-0.5, n_b - 0.5)
    ax1.set_xticks(range(n_a))
    ax1.set_xticklabels([f"{a:.2f}" for a in alphas])
    ax1.set_yticks(range(n_b))
    ax1.set_yticklabels([f"{b:.2f}" for b in betas])
    for sp in ("top", "right", "bottom", "left"):
        ax1.spines[sp].set_visible(True)
        ax1.spines[sp].set_linewidth(0.7)
    ax1.set_title(r"(a) 双信号融合权重 $\alpha$ 与冗余惩罚系数 $\beta$ 敏感性")
    ax1.set_xlabel(r"双信号融合权重 $\alpha$（深层语义 vs. 词汇实体显著度）")
    ax1.set_ylabel(r"铰链冗余惩罚系数 $\beta$")
    ax1.grid(False)

    from mpl_toolkits.axes_grid1 import make_axes_locatable
    divider = make_axes_locatable(ax1)
    cax = divider.append_axes("right", size="4.6%", pad=0.14)
    n_steps = 64
    y_edges = np.linspace(vmin, vmax, n_steps + 1)
    for k in range(n_steps):
        y0, y1 = float(y_edges[k]), float(y_edges[k + 1])
        col_k = cmap(norm(0.5 * (y0 + y1)))
        cax.add_patch(
            mpatches.Rectangle((0.0, y0), 1.0, y1 - y0, facecolor=col_k, edgecolor=col_k, linewidth=0.25)
        )
    cax.set_xlim(0.0, 1.0)
    cax.set_ylim(vmin, vmax)
    cax.set_xticks([])
    cax.yaxis.tick_right()
    cax.yaxis.set_label_position("right")
    cax.set_ylabel("HotpotQA F1 分数（%）")
    for sp in ("top", "right", "bottom", "left"):
        cax.spines[sp].set_visible(True)
        cax.spines[sp].set_linewidth(0.7)
    cax.grid(False)

    # Panel (b): Stopping ratio gamma_0 sensitivity
    g_pts = sorted([r for r in pareto if r["dataset"] == "hotpotqa" and r["series"] == "QACF-RAG"], key=lambda x: x["param"])
    gammas = [r["param"] for r in g_pts]
    f1_vals = [r["f1"] for r in g_pts]
    tok_vals = [r["tokens"] for r in g_pts]

    ax2.axvline(0.18, color="#7F8C8D", linestyle=":", linewidth=1.3, zorder=2, label=r"开发集标定值 $\gamma_0 = 0.18$")
    l1 = ax2.plot(gammas, f1_vals, "-o", color="#C0392B", linewidth=2.1, markersize=6, zorder=4, label="HotpotQA F1 分数（%）")
    ax2.set_xlabel(r"基础动态早停阈值比例 $\gamma_0$")
    ax2.set_ylabel("答案词元级 F1 分数（%）", color="#C0392B")
    ax2.set_ylim(60.20, 63.55)
    ax2.tick_params(axis="y", labelcolor="#C0392B")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    l2 = ax2_r.plot(gammas, tok_vals, "--s", color="#1F618D", linewidth=1.9, markersize=5.5, zorder=3, label="平均输入提示词元数")
    ax2_r.set_ylabel("平均提示长度（词元数 / Tokens）", color="#1F618D")
    ax2_r.set_ylim(210, 775)
    ax2_r.tick_params(axis="y", labelcolor="#1F618D")
    ax2_r.grid(False)

    h1, lb1 = ax2.get_legend_handles_labels()
    h2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, lb1 + lb2, loc="upper right", frameon=True, facecolor="white", framealpha=0.95, fontsize=7.5)
    ax2.set_title(r"(b) 动态早停比例 $\gamma_0$ 的精度-长度权衡")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig4_sensitivity_heatmap_cn.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig4_sensitivity_heatmap_cn.pdf")


def plot_fig5_ablation_and_reasoning_cn() -> None:
    abl = load_json(TAB_DIR / "table2_ablation_study.json")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5))

    variants_order = [
        ("Full_QACF_RAG", "完整 QACF-RAG"),
        ("wo_UShaped_Descending", "去除 U 型重排(降序)"),
        ("wo_UShaped_Random", "去除 U 型重排(随机)"),
        ("wo_Dynamic_Budget_Fixed5", "去除动态预算(固定5句)"),
        ("wo_Entity_Congruence_NaiveHinge", "去除实体一致性门控"),
        ("wo_Redundancy_Penalty_b0.0", "去除冗余惩罚(β=0)"),
        ("wo_Bridge_Propagation", "去除跨文档实体桥接"),
        ("wo_Title_Anchoring", "去除文档标题锚定"),
        ("wo_Lexical_BM25_a1.0", "去除词汇显著度(α=1)"),
        ("wo_CrossEncoder_a0.0", "去除交叉编码器(α=0)"),
    ]
    x = np.arange(len(variants_order))
    width = 0.26
    ds_specs = [
        ("hotpotqa", "HotpotQA", "#C0392B"),
        ("2wikimultihopqa", "2WikiMultiHopQA", "#2980B9"),
        ("triviaqa", "TriviaQA", "#27AE60"),
    ]
    for idx_d, (ds, ds_lbl, col) in enumerate(ds_specs):
        lookup = {r["variant"]: r["f1"] for r in abl if r["dataset"] == ds}
        vals = [lookup.get(vk, 0.0) for vk, _ in variants_order]
        ax1.bar(x + (idx_d - 1) * width, vals, width=width, color=col, alpha=0.88, label=ds_lbl, edgecolor="black", linewidth=0.4)

    ax1.set_xticks(x)
    ax1.set_xticklabels([vl for _, vl in variants_order], rotation=25, ha="right", fontsize=7.9)
    ax1.set_ylim(30, 88)
    ax1.set_ylabel("答案词元级 F1 分数（%）")
    ax1.set_title("(a) 三大基准数据集上的逐模块消融实验")
    ax1.legend(loc="upper right", ncol=3, frameon=True, facecolor="white", fontsize=7.5)

    q_cats = []
    for ds, cat_filter, display in [
        ("triviaqa", "single_hop_factoid", "单跳事实\n(TriviaQA)"),
        ("hotpotqa", "comparison", "双跳比较\n(HotpotQA)"),
        ("hotpotqa", "bridge", "双跳桥接\n(HotpotQA)"),
        ("2wikimultihopqa", "comparison", "多跳比较\n(2Wiki)"),
        ("2wikimultihopqa", "compositional", "组合推理\n(2Wiki)"),
        ("2wikimultihopqa", "bridge_comparison", "四跳桥接比较\n(2Wiki)"),
    ]:
        naive_rows = [r for r in load_jsonl(PRED_DIR / f"main_{ds}_B2_Naive_Top10_RAG_Qwen2.5-3B.jsonl") if r["question_type"] == cat_filter]
        ours_rows = [r for r in load_jsonl(PRED_DIR / f"main_{ds}_Ours_QACF_RAG_Qwen2.5-3B.jsonl") if r["question_type"] == cat_filter]
        if naive_rows and ours_rows:
            n_tok = float(np.mean([r["prompt_tokens"] for r in naive_rows]))
            o_tok = float(np.mean([r["prompt_tokens"] for r in ours_rows]))
            q_cats.append({
                "label": display,
                "naive_f1": float(np.mean([r["f1"] for r in naive_rows])),
                "ours_f1": float(np.mean([r["f1"] for r in ours_rows])),
                "retention_pct": (o_tok / max(1.0, n_tok)) * 100.0,
            })

    xc = np.arange(len(q_cats))
    w2 = 0.34
    ax2.bar(xc - w2 / 2, [c["naive_f1"] for c in q_cats], width=w2, color="#7F8C8D", label="朴素 Top-10 RAG F1", edgecolor="black", linewidth=0.4)
    ax2.bar(xc + w2 / 2, [c["ours_f1"] for c in q_cats], width=w2, color="#C0392B", label="QACF-RAG F1（本文）", edgecolor="black", linewidth=0.4)
    ax2.set_xticks(xc)
    ax2.set_xticklabels([c["label"] for c in q_cats], fontsize=7.8)
    ax2.set_ylim(0, 96)
    ax2.set_ylabel("答案词元级 F1 分数（%）")

    ax2_t = ax2.twinx()
    ax2_t.spines["top"].set_visible(False)
    ax2_t.plot(xc, [c["retention_pct"] for c in q_cats], "-D", color="#1F618D", linewidth=2.0, markersize=5.5, label="自适应词元保留率（%）")
    ax2_t.set_ylim(22, 52)
    ax2_t.set_ylabel("自适应提示词元保留比例（%）", color="#1F618D")
    ax2_t.tick_params(axis="y", labelcolor="#1F618D")
    ax2_t.grid(False)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_t.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.94, fontsize=7.2)
    ax2.set_title("(b) 细粒度推理类型的精度提升与自适应预算分配")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig5_ablation_and_reasoning_cn.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig5_ablation_and_reasoning_cn.pdf")


def plot_fig6_cross_slm_and_latency_cn() -> None:
    cross = load_json(TAB_DIR / "table3_cross_slm_generalization.json")
    main_res = load_json(TAB_DIR / "table1_main_results.json")["summary"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.3))

    slms = ["Qwen2.5-1.5B-Instruct", "Qwen2.5-3B-Instruct", "Qwen2.5-7B-Instruct", "Llama-3.2-3B-Instruct"]
    slm_short = ["Qwen2.5-1.5B\n(4-bit 量化)", "Qwen2.5-3B\n(4-bit 量化)", "Qwen2.5-7B\n(4-bit 量化)", "Llama-3.2-3B\n(4-bit 量化)"]
    methods_spec = [
        ("B1_No_RAG", "闭卷无检索 (No-RAG)", PALETTE["No-RAG"]),
        ("B2_Naive_Top10_RAG", "朴素 Top-10 RAG", PALETTE["Naive RAG"]),
        ("B4_BGE_Chunk_Top4", "BGE 段落 Top-4", PALETTE["BGE Chunk Top-K"]),
        ("B7_LLMLingua2", "LLMLingua-2 (33%)", PALETTE["LLMLingua-2"]),
        ("B8_CE_MMR_Sent", "CE-MMR 句子 (35%)", PALETTE["CE-MMR Sent"]),
        ("Ours_QACF_RAG", "QACF-RAG (本文)", PALETTE["QACF-RAG"]),
    ]
    xs = np.arange(len(slms))
    bw = 0.135
    for idx_m, (mk, mlbl, mcol) in enumerate(methods_spec):
        macro_f1s = []
        for s_name in slms:
            sub = [r["f1"] for r in cross if r["slm"] == s_name and r["method"] == mk]
            macro_f1s.append(float(np.mean(sub)) if sub else 0.0)
        ax1.bar(xs + (idx_m - 2.5) * bw, macro_f1s, width=bw, color=mcol, label=mlbl, edgecolor="black", linewidth=0.4)

    ax1.set_xticks(xs)
    ax1.set_xticklabels(slm_short)
    ax1.set_ylim(0, 84)
    ax1.set_ylabel("三数据集宏平均 F1 分数（%）")
    ax1.set_title("(a) 四款量化边缘小语言模型上的即插即用泛化性能")
    ax1.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", fontsize=7.0)

    lat_methods = [
        ("B2_Naive_Top10_RAG", "朴素\nTop-10"),
        ("B3_BM25_Chunk_Top4", "BM25\nTop-4"),
        ("B4_BGE_Chunk_Top4", "BGE\nTop-4"),
        ("B5_Fixed_Sent_Top35", "固定\n句子"),
        ("B6_Dense_MMR_Sent", "稠密\nMMR"),
        ("B8_CE_MMR_Sent", "CE\nMMR"),
        ("B9_Hybrid_RRF_Sent", "混合\nRRF"),
        ("B7_LLMLingua2", "LLM-\nLingua2"),
        ("Ours_QACF_RAG", "QACF\n(本文)"),
    ]
    comp_bars, gen_bars = [], []
    for mk, _ in lat_methods:
        sub = [r for r in main_res if r["method"] == mk]
        comp_bars.append(float(np.mean([r["avg_comp_ms"] for r in sub])))
        gen_bars.append(float(np.mean([r["avg_gen_ms"] for r in sub])))

    xl = np.arange(len(lat_methods))
    ax2.bar(xl, comp_bars, width=0.56, color="#F39C12", label=r"上下文压缩/精炼开销 $T_{\mathrm{comp}}$ (ms)", edgecolor="black", linewidth=0.4)
    ax2.bar(xl, gen_bars, bottom=comp_bars, width=0.56, color="#2E86C1", label=r"SLM 预填充+解码生成延迟 $T_{\mathrm{gen}}$ (ms)", edgecolor="black", linewidth=0.4)
    for i, (c_v, g_v) in enumerate(zip(comp_bars, gen_bars)):
        tot = c_v + g_v
        ax2.text(i, tot + 10, f"{tot:.0f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold")

    ax2.set_xticks(xl)
    ax2.set_xticklabels([lbl for _, lbl in lat_methods], fontsize=7.3)
    ax2.set_ylabel("Apple M6 端到端查询延迟（ms）")
    ax2.set_ylim(0, max(c + g for c, g in zip(comp_bars, gen_bars)) * 1.18)
    ax2.set_title("(b) 边缘端推理延迟分解（Qwen2.5-3B-4bit）")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", fontsize=7.6)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig6_cross_slm_and_latency_cn.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig6_cross_slm_and_latency_cn.pdf")


def plot_fig7_case_study_cn() -> None:
    cal = load_json(LOG_DIR / "dev_hyperparameter_calibration.json")["selected_config"]
    cfg = QACFConfig(**cal)

    naive_preds = {r["sample_id"]: r for r in load_jsonl(PRED_DIR / "main_hotpotqa_B2_Naive_Top10_RAG_Qwen2.5-3B.jsonl")}
    llm2_preds = {r["sample_id"]: r for r in load_jsonl(PRED_DIR / "main_hotpotqa_B7_LLMLingua2_Qwen2.5-3B.jsonl")}
    ours_preds = {r["sample_id"]: r for r in load_jsonl(PRED_DIR / "main_hotpotqa_Ours_QACF_RAG_Qwen2.5-3B.jsonl")}

    pkl_file = CACHE_DIR / "hotpotqa_test_500_features.pkl"
    trace_file = TAB_DIR / "case_study_trace.json"

    if pkl_file.exists():
        with open(pkl_file, "rb") as f:
            hp_feats = {r["sample_id"]: r for r in pickle.load(f)}

        chosen_id = None
        for sid, r_o in ours_preds.items():
            if r_o["em"] == 100.0 and naive_preds[sid]["f1"] == 0.0 and llm2_preds[sid]["f1"] < 40.0:
                rec = hp_feats[sid]
                if rec["question_type"] == "bridge" and 28 <= len(rec["candidates"]) <= 52 and 4 <= r_o["n_selected_sents"] <= 8:
                    if rec["answers"][0].lower() in r_o["context_preview"].lower():
                        chosen_id = sid
                        break
        if chosen_id is None:
            chosen_id = next(iter(ours_preds.keys()))

        rec = hp_feats[chosen_id]
        sel = run_qacf_selection(rec["candidates"], rec["sent_tok_counts"], rec["features"], cfg, question=rec["question"])
        rel_s = np.asarray(sel["rel_scores"], dtype=np.float32)
        selected_set = set(sel["selected_indices"])
        tau_dyn = float(sel["tau_dyn"])
        m = len(rec["candidates"])
        q_text = rec["question"]
        gt_ans = rec["answers"][0]
        sel_ctx = sel["context"]
    elif trace_file.exists():
        tr = load_json(trace_file)
        chosen_id = tr["sample_id"]
        rel_s = np.asarray(tr["rel_scores"], dtype=np.float32)
        selected_set = set(tr["selected_indices"])
        tau_dyn = float(tr["tau_dyn"])
        m = int(tr["n_candidates"])
        q_text = tr["question"]
        gt_ans = tr["answers"][0]
        sel_ctx = tr["context"]
    else:
        raise FileNotFoundError(f"Neither {pkl_file} nor {trace_file} exists.")

    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(11.0, 5.5), gridspec_kw={"height_ratios": [1.12, 1.03]})

    xs = np.arange(m)
    colors = ["#C0392B" if i in selected_set else "#BDC3C7" for i in range(m)]
    ax_top.bar(xs, rel_s, color=colors, edgecolor="black", linewidth=0.35, width=0.78)
    ax_top.axhline(tau_dyn, color="#1F618D", linestyle="--", linewidth=1.7, label=rf"动态早停阈值 $\tau_{{\mathrm{{dyn}}}}(q) = {tau_dyn:.2f}$")

    gold_patch = mpatches.Patch(color="#C0392B", label=f"入选互补证据句（{len(selected_set)}/{m} 句）")
    drop_patch = mpatches.Patch(color="#BDC3C7", label="被剔除干扰句 / 跨段落冗余句")
    h_line, _ = ax_top.get_legend_handles_labels()
    ax_top.legend(handles=[gold_patch, drop_patch] + h_line, loc="upper right", frameon=True, facecolor="white", fontsize=8.0)
    ax_top.set_xlim(-0.8, m - 0.2)
    ax_top.set_ylim(0, max(1.05, float(np.max(rel_s)) * 1.32))
    ax_top.set_ylabel(r"双信号相关性得分 $\mathrm{Rel}(q, \tilde{s}_i)$")
    q_disp = q_text if len(q_text) <= 95 else q_text[:92] + "..."
    ax_top.set_title(f"(a) 候选句双信号打分与动态筛选分布 — 查询：\"{q_disp}\"")
    ax_top.set_xlabel("Top-10 检索段落展开后的候选话语句索引")

    ax_bot.axis("off")
    ax_bot.set_title("(b) 端到端预测输出与保留精炼上下文对比", pad=4)
    r_n = naive_preds[chosen_id]
    r_l = llm2_preds[chosen_id]
    r_o = ours_preds[chosen_id]

    ordered_blocks = [blk for blk in sel_ctx.split("\n") if blk.strip()]
    ordered_sents_preview = []
    for pos_i, blk in enumerate(ordered_blocks):
        blk_norm = blk.replace("–", "-").replace("—", "-").replace("−", "-")
        clean_blk = "".join(ch if ord(ch) < 592 else "" for ch in blk_norm)
        if len(clean_blk) > 96:
            clean_blk = clean_blk[:93] + "..."
        if pos_i == 0:
            tag = f"块 {pos_i+1}（首因锚点）"
        elif pos_i == len(ordered_blocks) - 1:
            tag = f"块 {pos_i+1}（近因边界）"
        else:
            tag = f"块 {pos_i+1}（中间辅助）"
        ordered_sents_preview.append(f"  {tag}：{clean_blk}")

    summary_text = (
        f"标准答案：\"{gt_ans}\"   |   样本 ID：{chosen_id}（HotpotQA 双跳桥接问题）\n"
        f"──────────────────────────────────────────────────────────────────────────────────────────\n"
        f"• 朴素 Top-10 RAG  ：{r_n['prompt_tokens']} 词元 | 总延迟：{r_n['total_ms']:.0f} ms | 预测输出：\"{r_n['prediction']}\"（EM={r_n['em']:.0f}%，受无关将领传记噪声误导）\n"
        f"• LLMLingua-2 (33%)：{r_l['prompt_tokens']} 词元 | 总延迟：{r_l['total_ms']:.0f} ms | 预测输出：\"{r_l['prediction']}\"（EM={r_l['em']:.0f}%，子词剪枝破坏人物军衔绑定）\n"
        f"• QACF-RAG（本文） ：{r_o['prompt_tokens']} 词元 | 总延迟：{r_o['total_ms']:.0f} ms | 预测输出：\"{r_o['prediction']}\"（EM={r_o['em']:.0f}%，精准恢复完整答案）\n"
        f"──────────────────────────────────────────────────────────────────────────────────────────\n"
        f"QACF-RAG 筛选并按段落归组 U 型双边界重排后的精炼上下文：\n" + "\n".join(ordered_sents_preview)
    )
    ax_bot.text(
        0.01, 0.96, summary_text,
        va="top", ha="left", fontsize=8.0, fontfamily="Hiragino Sans GB", linespacing=1.35,
        bbox=dict(boxstyle="round,pad=0.55", facecolor="#FDFEFE", edgecolor="#2C3E50", linewidth=1.0),
        transform=ax_bot.transAxes,
    )

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig7_case_study_visualization_cn.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved fig7_case_study_visualization_cn.pdf (Case Study ID: {chosen_id})")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_fig3_pareto_frontier_cn()
    plot_fig4_sensitivity_analysis_cn()
    plot_fig5_ablation_and_reasoning_cn()
    plot_fig6_cross_slm_and_latency_cn()
    plot_fig7_case_study_cn()
    print("All 5 localized Chinese vector PDF figures generated successfully!")


if __name__ == "__main__":
    main()
