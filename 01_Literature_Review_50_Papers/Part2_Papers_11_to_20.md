# 文献深度精读与结构化技术分析报告（Papers [11]–[20]）

目标课题：**面向小语言模型（SLM）检索增强生成（RAG）的查询感知自适应上下文压缩与冗余过滤方法（QACF-RAG）**（免训练、句子/细粒度语块级、词汇-语义双信号融合、跨文档冗余惩罚、查询自适应动态预算分配、面向边缘端/黑盒及轻量级 SLM 高效推理，目标期刊 *Applied Sciences*）。

以下对文件夹中第 **[11]–[20]** 篇文献逐一按 7 个核心维度进行深度解析，并在文末给出跨文献横向对比矩阵与章节引用映射表。

---

## [11] Provence: Efficient and Robust Context Pruning for Retrieval-Augmented Generation

### 1. 精确文献元数据 (Bibliographic Metadata)
- **作者 (Authors)**: Nadezhda Chirkova, Thibault Formal, Vassilina Nikoulina, Stéphane Clinchant（Naver Labs Europe, Grenoble, France）
- **英文标题 (Title)**: *Provence: Efficient and Robust Context Pruning for Retrieval-Augmented Generation*
- **发表载体与年份 (Venue & Year)**: *Published as a conference paper at The Thirteenth International Conference on Learning Representations (ICLR 2025)*, 2025, pp. 1–25（PDF 共 25 页；开源模型：`naver/provence-reranker-debertav3-v1`）
- **DOI / URL**: OpenReview / ICLR 2025 Conference Track（Code: `https://github.com/naver/bergen/tree/main/scripts/provence`）

### 2. 文章主题与研究痛点 (Theme & Research Problem)
- **研究领域**: RAG 检索后处理中的**查询依赖句子级抽取式上下文剪枝（Query-dependent Sentence-level Extractive Context Pruning）与重排序统一建模**。
- **核心痛点**:
  1. **静态压缩率与单句假设失真**：FilCo 等假设每篇文档仅 1 句相关，RECOMP（抽取式）与 LLMLingua 系列依赖预设固定压缩比或固定保留句数 $k$，无法根据上下文实际含噪比例（从“0 句相关”到“全篇相关”）动态调整剪枝强度；
  2. **计算开销过高**：基于 7B 级 LLM 困惑度的方法（LongLLMLingua）或自回归生成式压缩器（RECOMP-abs、CompAct）推理延迟极高，且生成式方法存在幻觉风险；
  3. **重排序与剪枝割裂及独立编码缺陷**：传统流水线 `retrieve >> rerank >> prune >> generate` 存在重复计算；而 RECOMP-ext 与 DSLR 将句子独立编码，丢失了句间指代消解（Coreference）与上下文语义连贯性，且缺乏跨领域开箱即用（Out-of-the-box）鲁棒性。

### 3. 核心内容与方法架构 (Core Content & Methodology)
1. **基于引用提示的银标数据构建（Silver Labels Generation）**：以多样化的 MS MARCO 文档集（370k 查询，3.2M 网页文档）为基础，将文档随机切分为 $N \in [1..10]$ 个连续句子的可变长段落并前置网页标题；用 `SPLADE-v3 >> DeBERTa-v3` 检索 Top-5 段落后，采用 **Answer Oracle** 策略提示 `LLaMA-3-8B-Instruct` 仅依据给定上下文回答问题并用 `[i]` 标注所有支撑句（无相关信息则输出 `"No answer"`），过滤漏标样本后得到句级银标掩码。
2. **序列标注化上下文剪枝**：将 `[BOS] + Question + Passage` 拼接输入轻量级双向交叉编码器 `DeBERTa-v3-large`（约 435M 参数），在所有 Passage Token 上输出二分类保留概率。
3. **重排序与剪枝单前向步统一（Unified Reranking & Pruning）**：共享同一个 `DeBERTa-v3` 交叉编码器主干，挂载两个轻量预测头——`[BOS]` 位置输出标量段落重排序分 $z_{n,0}$，Passage Token 位置输出逐 Token 剪枝对数几率 $z_{n,k}$，将流水线简化为 `retrieve >> Provence (w/ re-ranking) >> generate`，实现**近乎零额外延迟开销（Almost-free Pruning）**。
4. **推理端阈值二值化与句子取整（Sentence Rounding）**：用跨域通用阈值 $T \in \{0.1, 0.5\}$ 对 Token 概率二值化；为防止出现残缺半句，统计每个句子内预测标签为 1 的 Token 占比，仅当占比 $> 0.5$ 时保留整句（并默认保留首句标题以防指代歧义）。

### 4. 理论基础与数学模型 (Theory & Mathematical Formulation)
- **多任务联合训练与重排序分数蒸馏正则化目标**：为防止剪枝微调破坏预训练交叉编码器的排序能力，引入初始重排序教师分数 $s_n$ 的逐点均方误差（Pointwise MSE Distillation）作为正则项：
  $$\mathcal{L} = \sum_{n=1}^{N} \left\{ \sum_{k=1}^{L_n} \log P(y_{n,k} \mid z_{n,k}) + \lambda \left( s_n - z_{n,0} \right)^2 \right\}, \quad z_n = \text{Provence}(x_n)$$
  其中 $x_n$ 为长度 $L_n+1$ 的拼接输入序列（第 0 位为 `BOS`），$y_{n,k} \in \{0,1\}$ 为句级银标映射至 Token 的目标掩码，$z_{n,0}$ 为 `BOS` 重排序预测分，平衡系数取 $\lambda = 0.05$。
- **句子级边界聚类与取整判据**：对句子 $S_m$（含 $|S_m|$ 个子词 Token），最终句子保留指示函数为：
  $$\text{Keep}(S_m) = \mathbb{I}\left( \frac{1}{|S_m|} \sum_{k \in S_m} \mathbb{I}\left( P(y_k = 1 \mid z_k) > T \right) > 0.5 \right)$$

### 5. 实验过程与关键数据 (Experimental Process & Quantitative Findings)
- **实验设置**：基于 BERGEN 基准库，检索链为 `SPLADE-v3 >> DeBERTa-v3`（另有 `RetroMAE >> BGE-M3` 及 `BM25` 验证），主生成器为 `LLaMA-2-7B-chat`（并在附录验证 `LLaMA-3-8B`、`Mistral-8B`、`SOLAR-10.7B`）。评测涵盖 **7 个跨领域 QA 数据集**：Wikipedia 域（`NQ`、`HotpotQA`、`TyDi QA`、`PopQA`）、生物医学 PubMed 域（`BioASQ`）、教育课程大纲域（`SyllabusQA`）及新闻域（`RGB`），主指标为压缩率（被剪除比例）与 `LLM-Eval`（`SOLAR-10.7B` 判分）及 `Recall`。
- **核心性能数据（Table 8 & Table 9）**：
  - 在固定阈值 $T=0.1 / 0.5$ 下，`Provence (w/ reranker)` 的压缩率随数据分布自适应变化于 **49.0%–82.4%** 之间，全面位于所有基线（`LLMLingua-2`、`LongLLMLingua`、`RECOMP-ext/abs`、`DSLR`、`Dense-X`）的 **Pareto 最优前沿**：
  - **NQ**：压缩 **76.0%** 时 `LLM-Eval` 达 **72.6**（超越未压缩全上下文 **71.8**，远超同压缩率下的 `LLMLingua-2` 59.5@74.0%、`LongLLMLingua` 61.3@69.1%、`RECOMP-ext` 66.2@77.1%、`DSLR` 67.6@77.7%）；
  - **PopQA & RGB**：剪枝滤除噪声带来显著正收益，PopQA 达 **59.5@75.8%**（全上下文 57.8），RGB 达 **96.3@69.3%**（全上下文 93.5）；
  - **HotpotQA & BioASQ**：HotpotQA 达 **56.7@66.4%** / **56.0@82.4%**（全上下文 57.0）；BioASQ 达 **80.3@67.4%**（全上下文 80.7）；
  - **重排序无损验证（Table 4 & Table 7）**：在 BEIR 13 个公开数据集上平均 `nDCG@10` 达 **55.9**（优于原 `DeBERTa-v3` 基线 55.4），MS MARCO `MRR@10` 保持 **40.6**（基线 40.5）。
- **效率数据（Table 2 & Table 3）**：50 个样本（Top-5 文档，bs=1，V100-32GB）剪枝耗时：独立版 `Provence` 仅需 **25s / $7.901\times 10^{14}$ FLOPs**（对比 `LongLLMLingua` **194s / $5.400\times 10^{16}$ FLOPs**，`RECOMP-abs` **499s**）；统一版 `Provence` 剪枝额外耗时趋近于 **0**，在 ~49% 压缩率下使 `LLaMA-2-7B/13B` 生成速度提升 **1.2×–1.4×（bs=1）至 2.0×（bs=256）**。
- **消融结论**：全量 MS MARCO（370k）显著优于下采样版；Answer Oracle 显著优于 Relevance Oracle；Token 级标注配合句子取整略优于句首特殊符号标注。

### 6. 主要结论与局限性 (Conclusions & Limitations)
- **主要结论**：用轻量双向交叉编码器以序列标注方式统一重排序与句子级剪枝，可在几乎零额外推理成本下实现跨领域自适应比例剪枝，并完胜 Token 级与生成式压缩基线。
- **局限性**：
  1. **重度依赖大规模 LLM 银标蒸馏与有监督训练**：需用 `LLaMA-3-8B-Instruct` 对 370k 查询 × Top-5 段落生成带引用的银标数据并微调 `DeBERTa-v3-large`；
  2. **单文档独立处理，缺乏跨文档桥接与冗余去重**：每次仅对单个（Query, Passage）对独立打分，既无法捕获多跳 QA 中跨文档隐式桥接实体（此缺陷在文献 `[13]` Table 1/5 的 2WikiMQA 评测中被重点证实），也**完全没有跨段落语义冗余过滤机制**（若 Top-5 段落重复陈述同一事实，均会被高概率保留，浪费 SLM 宝贵上下文预算）；
  3. **首尾位置盲区**：大海捞针实验显示其在段落最左端和最右端位置召回率明显下降，且仅支持英文 QA。

### 7. 与目标课题（QACF-RAG）的契合度判定与应用定位 (Suitability Assessment)
- **契合度判定**：**核心直接契合 & 最强句子级抽取式对比基线**（评分：**★★★★★**）
- **契合与差异分析**：
  - **高度契合点**：`Provence` 强有力地佐证了我们 QACF-RAG 的三大核心设计前提——① **句子级完整语义单元剪枝**在语法可读性与高压缩保真度上全面优于 Token 级剪枝（LLMLingua 系列）；② **全段落上下文感知编码**优于单句独立编码（RECOMP-ext/DSLR）；③ **自适应数量选择（0 到全部句子）**优于固定保留比例。
  - **核心差异（我方创新切入点）**：`Provence` 属于**有监督重训练单文档剪枝器**（需 370k LLM 银标训练 435M DeBERTa-large，且单文档独立打分、无跨文档去重）；而我们的 **QACF-RAG 是免训练（Training-Free）框架**，融合词汇+语义双信号打分，显式引入**跨句/跨文档冗余惩罚（Redundancy Penalty）**与基于分布特征的**查询感知动态预算控制**，直接解决 `Provence` 多文档同质冗余堆积的短板。
- **论文引用与应用定位（*Applied Sciences*）**：
  - **Introduction & Related Work**：作为最新 SOTA 句子级抽取式剪枝代表引用，肯定其自适应句级选择与重排序融合思想，同时指出其“依赖大规模银标微调”及“单文档独立剪枝导致多文档冗余未过滤”的局限，直接引出 QACF-RAG；
  - **Experiments**：作为**头号强基线（SOTA Extractive Sentence Pruner Baseline）**在准确率/F1、压缩率、端到端延迟与免训练迁移性上进行正面对比。

---

## [12] COMPACT: Compressing Retrieved Documents Actively for Question Answering

### 1. 精确文献元数据 (Bibliographic Metadata)
- **作者 (Authors)**: Chanwoong Yoon, Taewhoo Lee, Hyeon Hwang, Minbyul Jeong, Jaewoo Kang（Korea University; Upstage AI; AIGEN Sciences）
- **英文标题 (Title)**: *COMPACT: Compressing Retrieved Documents Actively for Question Answering*
- **发表载体与年份 (Venue & Year)**: *Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing (EMNLP 2024)*, November 12–16, 2024, pp. 21424–21439
- **DOI / arXiv ID**: `arXiv:2407.09014` / ACL Anthology `2024.emnlp-main.1193`（Code: `https://github.com/dmis-lab/CompAct`）

### 2. 文章主题与研究痛点 (Theme & Research Problem)
- **研究领域**: 面向多跳与大规模检索文档问答的**主动式多步迭代生成压缩与早停机制（Active Iterative Abstractive Compression with Early Termination）**。
- **核心痛点**:
  1. **低排名文档信息遗漏与长上下文噪声矛盾**：增大检索 Top-$k$（如从 5 增至 30–40）虽能显著提升召回率，但大量伴随噪声会严重干扰 Reader 模型；单步压缩方法难以处理超长多文档序列；
  2. **跨文档信息割裂**：现有单文档/单句独立压缩器无法在压缩阶段主动串联和综合分散在多篇文档中的多跳推理线索；
  3. **小窗口模型普遍受限（关键实证数据）**：作者在附录 Table 6 统计了 HuggingFace 下载量超 100 万次的语言模型，发现 **77.5% 的高频模型最大输入长度 $\le 512$ tokens**（其中 14.7% 为 128，62.8% 为 512），连 Top-5 检索文档都无法直接容纳，急需高倍率上下文浓缩模块。

### 3. 核心内容与方法架构 (Core Content & Methodology)
1. **检索文档分段（Document Segmentation）**：将检索器（Contriever / BM25）返回的 Top-$k$（默认 $k=30$）篇文档按固定步长 $j=5$ 划分为连续文档段 $S_t = \{d_{(t-1)j+1}, \dots, d_{(t-1)j+j}\}$（最多 6 轮迭代）。
2. **主动式迭代压缩（Active Compression）**：在第 $t$ 步，压缩器 $\pi$（微调后的 `Mistral-7B-Instruct-v0.2`）联合读取问题 $q$、上一轮累积压缩文本 $C_{t-1}$（及上轮缺失信息评估说明）与当前新文档段 $S_t$，生成去代词化、不超过 200 词的高密度查询聚焦摘要 $C_t$（严禁模型凭参数知识臆测作答）。
3. **完整性自评估与早停（Early Termination）**：每步同步输出评估文本 $E_t$（包含评估理由 Rationale 与状态标记 `[COMPLETE]` 或 `[INCOMPLETE]`）。一旦输出 `[COMPLETE]` 即刻终止后续文档段扫描，仅将最终纯净压缩文本 `CT`（不含 Rationale，以防推理捷径干扰）送入下游 Reader LLM。
4. **GPT-4o 三步合成数据蒸馏训练**：在 HotpotQA 子集上分“真实检索”与“含金标干扰”两类场景，调用 `GPT-4o` 按“句级线索去重挑选 $\to$ 无代词摘要生成 $\to$ 完整性判定”构建 **28.8K** 平衡训练样本（首轮/后续轮 × `[COMPLETE]`/`[INCOMPLETE]` 各 7.2K），在 4× A100-80GB 上对 `Mistral-7B-Instruct-v0.2` 进行 7 轮 SFT。

### 4. 理论基础与数学模型 (Theory & Mathematical Formulation)
- **查询条件压缩优化目标**：给定输入指令与查询 $x$（含查询 $q$）及检索文档集 $D_k = \{d_1, \dots, d_k\}$，寻找压缩映射 $\pi$ 最大化冻结 Reader $M$ 生成正确答案 $y$ 的似然：
  $$\arg\max_{\pi} P_M(y \mid C_\pi, x), \quad C_\pi = \pi(q, D_k) \quad \text{s.t.} \quad l(C_\pi) \ll l(D_k)$$
- **马尔可夫式状态递推与动态早停方程**：
  $$S_t = \{d_{(t-1)\times j + 1}, \dots, d_{(t-1)\times j + j}\}, \quad (C_t, E_t) = \pi(q, S_t, C_{t-1}), \quad t = 1, \dots, \lceil k/j \rceil$$
  停止时刻 $t^* = \min \{ t \mid \text{Token}(E_t) = \texttt{[COMPLETE]} \} \cup \{\lceil k/j \rceil\}$，最终输出 $C_\pi = C_{t^*}$。

### 5. 实验过程与关键数据 (Experimental Process & Quantitative Findings)
- **实验设置**：检索 Top-30 文档（`Contriever-MSMARCO`），主 Reader 为 `LLaMA-3-8B`（另测 `LLaMA-2-13B`、`GPT-3.5-Turbo`、`GPT-4o`、`Claude-3.5-Sonnet`、`Gemini-1.5-Pro`）；仅在 HotpotQA 子集训练，在 `MuSiQue`、`2WikiMultiHopQA`、`NQ`、`TriviaQA` 上进行**零样本泛化评测**。
- **核心性能数据（Table 2）**：
  - **HotpotQA（同域多跳）**：实现 **47.6× 极高压缩率**（约 3k+ tokens 压至 <150 tokens），`EM = 35.5 / F1 = 46.9`，比未压缩原始文档（40.3 F1）高出 **+6.6 F1**，比 `RECOMP-ext`（39.9 F1 @ 34.3×）高出 **+7.0 F1**，比 `LongLLMLingua`（35.3 F1 @ 3.4×）高出 **+11.6 F1**，甚至超越 `GPT-3.5-Turbo` 长窗口直读（43.8 F1）；
  - **零样本跨数据集泛化**：`MuSiQue` 达 **37.2× 压缩 / 18.1 F1**（超 Raw 15.6、RECOMP 15.7）；`2WikiMQA` 达 **51.2× 压缩 / 37.1 F1**（超 Raw 31.2、RECOMP 34.9）；单跳 `NQ` 达 **48.5× / 50.0 F1**，`TriviaQA` 达 **49.4× / 74.9 F1**；
  - **商业 API 降本（Table 4，HotpotQA 500 样本）**：配合 `GPT-4o` 时，API 成本从 **$10.75 骤降至 $0.28（节省 97.4%）**，同时 F1 从 55.8 提升至 **56.0**；
  - **组件消融（Table 3）**：仅输入压缩文本 `CT`（48.3 F1 @ 47.5×）显著优于 `CT + Rationale`（47.3 F1 @ 33.6×）与仅 `Rationale`（41.6 F1）；计算量分析（Table 5）显示单跳任务因第 1–2 轮早停使 TFLOPs 下降（NQ 32.9 $\to$ 26.7 TFLOPs），而低召回多跳任务（MuSiQue）因多轮迭代使总计算量增至 49.3 TFLOPs（Raw 为 33.6）。

### 6. 主要结论与局限性 (Conclusions & Limitations)
- **主要结论**：通过分段递推合成与 `[COMPLETE]` 充分性早停机制，能够从 Top-30–40 海量噪声文档中以近 40×–50× 压缩率提炼跨文档关键证据，并根据问题复杂度动态分配迭代步数。
- **局限性**：
  1. **致命的串行自回归推理延迟与算力门槛**：压缩器本身是一个 **7B 生成式大模型（Mistral-7B）**，且需串行执行多轮逐 Token 解码（生成总长可达 440–960 output tokens，见 Table 9）；后续文献 `[13]` 实测其在 RTX 4090 上端到端延迟高达 **41.30 秒/查询**（是未压缩 RAG 2.18s 的 **18.9 倍**！），在边缘端或实时 SLM-RAG 场景中完全不可行；
  2. **高昂的闭源大模型蒸馏与训练开销**：依赖 `GPT-4o` API 构造合成轨迹与 4× A100-80GB 微调；
  3. **早停误判风险**：若前序轮次错误触发 `[COMPLETE]`，会提前丢弃后续段落中的关键多跳证据（文献 `[13]` 案例分析验证了该现象）。

### 7. 与目标课题（QACF-RAG）的契合度判定与应用定位 (Suitability Assessment)
- **契合度判定**：**关键对比参考 & 核心动机佐证文献**（评分：**★★★★☆**）
- **契合与差异分析**：
  - **高价值借鉴点**：① 附录 Table 6 关于 **“77.5% 高下载量模型上下文窗口 $\le 512$ tokens”** 的权威统计，是我们论证 **SLM-RAG 必须进行高倍率上下文压缩** 的绝佳文献论据；② 其“信息充分性动态早停”与数据构造指令中“避免选择内容重叠句子（avoid overlapping content）”印证了动态预算与去重的必要性。
  - **核心反差（突出我方优势）**：`CompAct` 代表了“用 7B 生成式大模型给下游模型做多轮串行摘要压缩”的重型范式——端到端耗时反而暴涨近 19 倍，违背了边缘 SLM 轻量化初衷。我们的 QACF-RAG 采用**免训练、单次前向抽取式句子选择**，无自回归解码延迟、无生成幻觉、无需 7B 压缩器。
- **论文引用与应用定位（*Applied Sciences*）**：
  - **Introduction**：引用其 HuggingFace 模型输入窗口统计支撑 SLM 上下文受限痛点，并以 `CompAct` 为例指出生成式迭代压缩虽压缩率高但存在严重端到端延迟倒挂（Latency Inversion）问题；
  - **Related Work**：作为“主动式/生成式多文档上下文压缩”代表方法深入评述。

---

## [13] AttnComp: Attention-Guided Adaptive Context Compression for Retrieval-Augmented Generation

### 1. 精确文献元数据 (Bibliographic Metadata)
- **作者 (Authors)**: Lvzhou Luo, Yixuan Cao, Ping Luo（Key Lab of Intelligent Information Processing, Institute of Computing Technology, Chinese Academy of Sciences; State Key Lab of AI Safety; University of Chinese Academy of Sciences, Beijing, China）
- **英文标题 (Title)**: *AttnComp: Attention-Guided Adaptive Context Compression for Retrieval-Augmented Generation*
- **发表载体与年份 (Venue & Year)**: *Findings of the Association for Computational Linguistics: EMNLP 2025*, November 4–9, 2025, pp. 8456–8472
- **DOI / Anthology ID**: ©2025 Association for Computational Linguistics, `2025.findings-emnlp` pp. 8456–8472

### 2. 文章主题与研究痛点 (Theme & Research Problem)
- **研究领域**: 基于 LLM 中间层检索注意力头与 Top-P 累积分布截断的**自适应、全局上下文感知抽取式压缩与 RAG 置信度估计**。
- **核心痛点**:
  1. 现有抽取式方法（如 `RECOMP-ext`、`Provence`）将每个句子或每篇文档与查询**孤立匹配**，无法在压缩阶段捕获多篇文档间的语义依赖桥接；
  2. 多数压缩器采用固定压缩比，无法随相关证据密度自适应伸缩（甚至在所有检索文档均无关时仍强行保留噪声）；
  3. 缺乏同时满足**自适应（Adaptive）、低延迟高效（Efficient）、跨文档全局感知（Context-Aware）**的方案，且缺少评估外部检索内容可靠性的置信度指标。

### 3. 核心内容与方法架构 (Core Content & Methodology)
1. **三大注意力实证规律发现（Sec. 3，基于 LooGLE / HotpotQA / PopQA）**：
   - **规律 1**：LLM 中间层（如 `LLaMA-3.1-8B` 第 13–15 层）特定注意力头对支撑证据句具有天然高聚焦能力；
   - **规律 2**：注意力分布随证据密度自适应变化——短依赖任务注意力高度集中（前 39 句占 80% 累积权重），长依赖多跳任务注意力呈弥散分布（需前 63 句才达 80%）；
   - **规律 3（注意力汇聚/Attention Sink 信号）**：当检索上下文整体相关性越低（直至完全随机无关）时，查询分配给上下文初始指令 Token 的注意力权重 $s_{\text{ins}}$ 显著飙升（如 HotpotQA 上从 0.24 跃升至 0.57）。
2. **截断中间层 + 轻量交叉注意力压缩器架构**：截取 `LLaMA-3.1-8B-Instruct` 的**前 $L=13$ 层冻结 Transformer 层**，后接一个由第 14 层优选出的 $H=16$ 个检索头初始化的**可微调交叉注意力层（仅占总参数量约 0.5%）**。将 `[Instruction; d_1; ...; d_k; Query]` 一次性拼入前 13 层获得上下文隐状态 $X_c$ 与查询隐状态 $X_q$，计算查询对指令及各文档（或各句）的平均注意力得分 $s_{\text{ins}}, \{s_{d_i}\}$。
3. **Top-P 动态累积截断压缩算法（Algorithm 1）**：将文档按 $s_{d_i}$ 降序排列，以指令得分初始化累积和 $\text{sum} \leftarrow s_{\text{ins}}$，依次纳入高分文档直至 $\text{sum} \ge p$（默认 $p=0.95$）或当前文档分 $s_{d_{(i)}} < \epsilon$（文档级 $10^{-2}$ / 句子级 $10^{-3}$）。若所有文档均无关，仅 $s_{\text{ins}}$ 即可逼近或达到 $p$，从而自动实现 **0 文档保留（全过滤）**！
4. **双层二元交叉熵微调与置换验证自动标注**：利用未微调压缩器对 Top-100 文档做 $N=3$ 次随机打乱迭代 Top-P 交集筛选，经生成器验证答案正确性构造 8,000 条正负训练样本（含 2,000 条全无关负样本），在 4× RTX 4090 上仅微调 0.5% 交叉注意力层参数（耗时 4 小时）；同时利用 $p_{\text{conf}} = 1 - s_{\text{ins}}$ 直接输出 RAG 响应置信度。

### 4. 理论基础与数学模型 (Theory & Mathematical Formulation)
- **中间层查询-上下文交叉注意力矩阵与段落聚合得分**：
  $$Q_i = X_q \cdot W_i^Q, \quad K_i = X_c \cdot W_i^K, \quad A = \frac{1}{H} \sum_{i=1}^{H} \text{softmax}\left( \frac{Q_i K_i^T}{\sqrt{d_a}} \right) \in \mathbb{R}^{m \times n}$$
  $$s_d = \frac{1}{|\mathcal{I}_q|} \sum_{i \in \mathcal{I}_q} \sum_{j \in \mathcal{I}_d} A_{ij}, \quad s_{\text{ins}} = \frac{1}{|\mathcal{I}_q|} \sum_{i \in \mathcal{I}_q} \sum_{j \in \mathcal{I}_{\text{ins}}} A_{ij}$$
  （注：由于 Softmax 归一化，$\sum_{j \in \mathcal{I}_{\text{ins}} \cup \bigcup_k \mathcal{I}_{d_k}} \frac{1}{|\mathcal{I}_q|}\sum_{i \in \mathcal{I}_q} A_{ij} = 1$，因此 $\{s_{\text{ins}}, s_{d_1}, \dots, s_{d_k}\}$ 天然构成归一化概率质量分布！）
- **文档级与指令级联合二元交叉熵损失（Eq. 3–5）**：
  $$\mathcal{L}_{\text{doc}} = -\sum_{i=1}^{k} \left[ r_i \log s_{d_i} + (1 - r_i)\log(1 - s_{d_i}) \right]$$
  $$\mathcal{L}_{\text{ins}} = -\left[ r_{\text{ins}} \log s_{\text{ins}} + (1 - r_{\text{ins}})\log(1 - s_{\text{ins}}) \right], \quad r_{\text{ins}} \triangleq \mathbb{I}\left( \sum_{i=1}^{k} r_i = 0 \right)$$
  $$\mathcal{L} = \mathcal{L}_{\text{doc}} + \lambda \mathcal{L}_{\text{ins}} \quad (\lambda = 0.8)$$
- **检索质量感知的 RAG 置信度估计（Eq. 6）**：
  $$p_{\text{conf}} = 1 - s_{\text{ins}}$$

### 5. 实验过程与关键数据 (Experimental Process & Quantitative Findings)
- **实验设置**：每条查询用 `E5-base-v2` 从 2018 Wikipedia（100 词无重叠块）检索 **Top-100 篇文档**（约 10,000+ tokens！）；主 Reader 为 `LLaMA-3.1-8B-Instruct`（附录另测 `Qwen2.5-7B-Instruct-1M`）；仅在 HotpotQA 子集（8k 样本）训练，零样本评测 `2WikiMQA`、`MuSiQue`、`NQ`、`PopQA`。
- **核心性能数据（Table 1 & Table 3）**：
  - **五数据集平均表现**：`AttnComp` 取得 **17.0× 压缩率、38.4 F1、44.2% Acc**，是唯一超越未压缩 Top-100 全文档基线（**42.3% Acc / 38.3 F1，提升 +1.9% Acc**）的压缩方法；而所有对比基线均下降至少 ~3 个点（`CompAct` 39.4%@83.3×、`Provence` 39.2%@8.7×、`LongLLMLingua` 39.0%@9.7×、`RECOMP-ext` 36.5%@8.3×）；
  - **免训练零样本变体 `AttnComp (w/o SFT)`**：无需任何微调即达到 **17.0× 压缩率、36.8 F1、42.3% Acc**，打平全文档基线并全面击败所有已有微调/免训练基线！
  - **多跳跨文档优势**：在 `2WikiMQA` 上达 **38.1% Acc @ 18.4×**，比单文档独立处理的 `Provence`（29.3% Acc @ 10.7×）高出惊人的 **+8.8% Acc**；在多跳 `HotpotQA` 上平均保留 **7.5 篇文档**，而在简单单跳 `PopQA` 上自动收缩至平均 **3.7 篇文档**（23.9× 压缩率，65.1% Acc）；
  - **句子级粒度迁移（Table 3）**：直接应用于句子级切分时（未重新训练，仅设 $\epsilon=10^{-3}$），五数据集平均压缩率进一步提升至 **21.1×**，准确率保持 **43.1% Acc**（PopQA 达 **34.3× / 65.9% Acc**）；
  - **端到端延迟（Figure 4，RTX 4090）**：总耗时 **1.07s**（压缩 **0.91s** + 生成 **0.16s**），仅为未压缩 RAG（2.18s）的 **49%**，比 `LongLLMLingua`（4.64s）快 **4.3 倍**，比 `CompAct`（41.30s）快 **38.6 倍**；
  - **置信度可靠性（Figure 5）**：$p_{\text{conf}} < 0.1$ 分桶平均 F1 仅为 **0.13**，而 $p_{\text{conf}} > 0.9$ 分桶平均 F1 高达 **0.91**（Pearson $r = 0.35$）。

### 6. 主要结论与局限性 (Conclusions & Limitations)
- **主要结论**：LLM 中间层注意力天然编码了上下文相关性密度与“无相关文档时的首词汇聚效应”，结合 Top-P 累积质量截断可同时实现自适应动态预算、全局跨文档感知与高可靠置信度评估。
- **局限性**：
  1. **边缘端显存与平方复杂度瓶颈**：尽管砍掉了后半部分层，压缩器仍需驻留 `LLaMA-3.1-8B` 的前 13 层（约 **3.5B–4B 参数**），且需对 **100 篇文档拼接长序列（~10k tokens）执行全局 $O(n^2)$ 自注意力前向计算**（在旗舰卡 RTX 4090 上压缩单条查询仍需 **0.91s**），在低算力边缘设备或仅配黑盒 API / 极小 SLM 的场景下负担过重；
  2. **缺乏显式语义冗余抑制**：Top-P 算法仅按相关性分数排序累加，**未对高分候选之间的内容重复做惩罚**——若 Top-100 检索结果中存在 5 篇高度同质化的改写段落，它们会同时分走高注意力权重并挤占阈值 $p$ 的预算配额，甚至排挤掉权重稍低但互补的第二跳关键证据！

### 7. 与目标课题（QACF-RAG）的契合度判定与应用定位 (Suitability Assessment)
- **契合度判定**：**核心直接契合 & 动态预算机制核心启发文献**（评分：**★★★★★**）
- **契合与差异分析**：
  - **重大方法论启发**：`AttnComp` 的 **Top-P 概率质量累积截断（Nucleus/Top-P Context Selection）+ 最低阈值 $\epsilon$ 保底/全拒识机制**，为我们 QACF-RAG 的“查询感知自适应动态预算模块”提供了极其优雅的数学范式——单跳问题相关性分布尖锐（低熵），累积质量迅速达标故保留极少句子；多跳/宽泛问题相关性分布平缓（高熵），自动保留更多互补句子！
  - **我方差异化优势（直击其两大痛点）**：① **去重增强（Redundancy-Penalized Top-P）**：我们指出单纯基于相关性分数的 Top-P 会因重复片段稀释或透支概率预算，QACF-RAG 在选择循环中引入**句间相似度冗余惩罚（MMR 式边际增益更新）**，确保每一份预算都分配给新信息；② **极致轻量化与架构解耦**：我们无需加载 4B 级 LLM 前 13 层跑万级 Token 自注意力，而是利用百兆级轻量双编码器 + 词汇信号在毫秒级完成打分与动态截断，完美适配边缘端 SLM。
- **论文引用与应用定位（*Applied Sciences*）**：
  - **Related Work & Methodology**：重点引用其“相关性分布随单跳/多跳密度自适应”的实证发现及 Top-P 累积截断思想，并在方法章明确对比阐明我们如何将其升级为**免 8B 主干、融合词汇-语义双信号且带冗余惩罚的自适应预算机制**；
  - **Experiments**：作为自适应抽取式压缩前沿参照系对比讨论压缩耗时（毫秒级 vs 0.91s）与冗余鲁棒性。

---

## [14] Perception Compressor: A Training-Free Prompt Compression Framework in Long Context Scenarios

### 1. 精确文献元数据 (Bibliographic Metadata)
- **作者 (Authors)**: Jiwei Tang, Jin Xu, Tingwei Lu, Zhicheng Zhang, Yiming Zhao, Lin Hai, Hai-Tao Zheng（Shenzhen International Graduate School, Tsinghua University; Pengcheng Laboratory; Ant Group; Sun Yat-sen University）
- **英文标题 (Title)**: *Perception Compressor: A Training-Free Prompt Compression Framework in Long Context Scenarios*
- **发表载体与年份 (Venue & Year)**: *Findings of the Association for Computational Linguistics: NAACL 2025*, April 29 – May 4, 2025, pp. 4093–4108（文件名标注为 `[ACL-2025]`，PDF 页脚实印为 *Findings of NAACL 2025*）
- **DOI / Anthology ID**: ©2025 Association for Computational Linguistics, pp. 4093–4108

### 2. 文章主题与研究痛点 (Theme & Research Problem)
- **研究领域**: 长上下文 RAG 与 ICL 场景下的**免训练（Training-Free）多粒度（文档重排 + 动态预算分配 + 半引导 Token 迭代压缩）提示压缩框架**。
- **核心痛点**: 剖析了 SOTA 免训练压缩器 `LongLLMLingua` 的两大结构性缺陷：
  1. **粗粒度重排视野狭窄**：仅用原始问题 $q_0$ 计算条件困惑度重排文档，既忽略了任务指令 $x^{\text{ins}}$，也难以应对需要拆解子问题的复杂/多跳查询；
  2. **Token 级压缩的“非关键 Token 随机残留噪声”现象（核心洞察）**：对比困惑度（Contrast Perplexity）虽能识别极少数高增益关键信息词（KITs），但占绝大多数的非关键信息词（NITs）对比困惑度几乎平坦相等——导致 `LongLLMLingua` 在填满剩余预算时近乎随机保留 NITs，混入大量高自身困惑度（高不确定性、易分散 LLM 注意力）的干扰词！

### 3. 核心内容与方法架构 (Core Content & Methodology)
1. **感知检索重排器（Perception Retriever）**：调用 LLM（如 `GPT-3.5-Turbo`）从原问题 $q_0$ 生成 $n=3$ 个苏格拉底式引导子问题 $\{q_1, \dots, q_n\}$；用 `SentenceBERT (all-mpnet-base-v2)` 计算子问题与原问题的余弦相似度权重 $w_j$；拼接指令、各问题及限定词构成完整条件串 $x^{\text{con}_j} = [x^{\text{ins}}; x^{q_j}; x^r]$，利用压缩模型计算加权感知困惑度 $r_k$ 对候选文档降序重排（缓解 *Lost in the Middle*），并按粗预算 $\mu \tau L$（$\mu=1.1$）初筛文档。
2. **双斜率动态比率分配器（Dual-Slope Ratio Allocator）**：
   - 第一斜率 $k_1 = 0.4$：根据文档感知排名 $\text{rank}(r_k)$ 线性分配差异化文档压缩比 $\tau_{\text{dems}_k}$，使高相关前排文档保留更多内容、后排边缘文档承受更高压缩；
   - 第二斜率 $k_2 = 0.1$：反向调节各文档的开卷关键信息预算比（Open-book Ratio $\tau_{o_k}$，基准 $\tau_o = 0.2$），在重度压缩下优先保障 KITs 配额。
3. **半引导迭代 Token 压缩（Semi-Guided Iterative Compression）**：将上下文按 200 tokens 分块迭代；同时计算每个 Token 的**条件对比困惑度 $Q(s_{j,i})$** 与**普通条件困惑度 $P(s_{j,i})$**——不仅按 $\tau_{s_j}\tau_{o_k}$ 预算保留最高对比困惑度的 **KITs**，还在剩余 $\tau_{s_j}(1-\tau_{o_k})$ 预算中**专门保留自身条件困惑度最低（最确定、最流畅无害）的 NITs**，彻底剔除高困惑度干扰噪声词。

### 4. 理论基础与数学模型 (Theory & Mathematical Formulation)
- **贝叶斯等价感知困惑度（Perception Perplexity，Eq. 2–3 & Appendix A）**：
  $$w_j = \frac{e_0 \cdot e_j}{\|e_0\|\|e_j\|}, \quad r_{k,j} = \sum_{i=1}^{L_{\text{con}_j}} g(x_i^{\text{con}_j}) \log p(x_i^{\text{con}_j} \mid x^{\text{dems}_k}), \quad r_k = \sum_{j=0}^{n} w_j r_{k,j}$$
  作者利用贝叶斯定理证明在均匀先验下 $r_k \propto \log \prod_{j=0}^{n} p(x^{\text{dems}_k} \mid x^{\text{con}_j})^{w_j}$，即等价于多视角条件后验概率的加权几何平均。
- **双斜率预算分配公式（Eq. 5–6）**：
  $$\tau_{\text{dems}_k} = \max\left(\min\left(\tau_{\text{dems}} + \left(1 - \frac{2\cdot\text{rank}(r_k)}{N_d}\right) k_1, \, 1\right), \, 0\right)$$
  $$\tau_{o_k} = \max\left(\min\left(\tau_o - \left(1 - \frac{2\cdot\text{rank}(r_k)}{N_d}\right) k_2, \, 1\right), \, 0\right)$$
- **半引导双阈值 Token 筛选准则（Eq. 7–11）**：设 $Q(s_{j,i}) = g(s_{j,i})\log \frac{p(s_{j,i} \mid q_0, \tilde{s}_{<j}, s_{j,<i})}{p(s_{j,i} \mid \tilde{s}_{<j}, s_{j,<i})}$，保留集合为 $\tilde{s}_j = \tilde{s}_j^K \cup \tilde{s}_j^N$：
  $$\tilde{s}_j^K = \{ s_{j,i} \mid Q(s_{j,i}) \ge \gamma_j^Q \}, \quad \tilde{s}_j^N = \{ s_{j,i} \mid Q(s_{j,i}) < \gamma_j^Q \;\land\; P(s_{j,i}) \le \gamma_j^P \}$$

### 5. 实验过程与关键数据 (Experimental Process & Quantitative Findings)
- **实验设置**：默认以 `LLaMA-2-7B` 作压缩器（附录 Table 9 测试超小模型 `GPT-2 137M`），Reader 涵盖 `LLaMA-3-8B-Instruct`、`LongChat-7B-v1.5-32k`、`GPT-4o-mini`；评测 `NaturalQuestions`（20 篇文档多位置 Lost-in-the-Middle 测试）、`LongBench`（6 大类 16 子任务）和 `MuSiQue`（多跳 QA）。
- **核心性能数据**：
  - **检索重排精度（NQ 20 docs）**：`Perception Retriever` 的 `Recall@1` 达 **72.3%**，大幅超越 `LongLLMLingua`（67.1%）和 `BgeReranker`（62.9%）；
  - **NQ 4× 压缩（LLaMA-3-8B Reader）**：当金标位于最难的第 10 位时，仅用 **697 tokens** 取得 **80.7%** 准确率，比 `LongLLMLingua`（74.8%）提升 **+5.9%**，比未压缩全长输入（65.8%）提升 **+14.9%**；
  - **LongBench（2,000 tokens 约束，约 5.4× 压缩）**：平均分达 **41.9**，超越 `LongLLMLingua`（**37.2**，+4.7 分）、`LLMLingua-2`（34.4）及原始未压缩（36.9）；
  - **MuSiQue 多跳 QA（2× 压缩）**：达 **29.2 F1**，比 `LongLLMLingua`（23.5 F1）提升 **+5.7 F1**；
  - **小模型压缩器消融（Table 9，极具参考价值）**：将压缩器从 `LLaMA-2-7B` 替换为极小模型 **`GPT-2 (137M)`** 后，在 NQ 2× 压缩下仍取得 **75.4%–76.2%** 准确率（在第 5–20 位置上甚至击败用 7B 做压缩器的 `LongLLMLingua`），但相比 `LLaMA-2-7B` 版自身仍有约 **3.3%** 的性能落差；
  - **延迟与显存开销（Table 11）**：在单卡 A100 上压缩耗时为 **2.2s–3.0s/样本**（因调用 LLM 生成引导问题比 `LongLLMLingua` 慢约 1.2s），峰值显存占用约 **17–18 GB**。

### 6. 主要结论与局限性 (Conclusions & Limitations)
- **主要结论**：免训练条件下，利用子问题感知重排、基于排名的双斜率差异化压缩率分配以及剔除高不确定干扰词的半引导策略，可显著缓解长上下文位置偏差与噪声干扰。
- **局限性**：
  1. **Token 级剪枝破坏自然语言句法完整性**：高倍压缩下输出呈支离破碎的词串（如文献 `[11]`/`[15]` 所示），大型闭源模型或 8B 模型尚可勉强拼凑语义，但**参数量有限、对输入格式脆弱的边缘端 SLM 极易因此产生理解偏差与幻觉**；
  2. **高延迟与重显存依赖**：前置调用 `GPT-3.5-Turbo` 生成苏格拉底引导问题 + `LLaMA-2-7B` 分块计算条件困惑度，需 2.2–3.0s 压缩延迟与 ~18GB 显存，无法用于轻量化端侧 RAG；
  3. **仍依赖预设全局目标压缩比 $\tau$**，且无跨文档重复内容去重机制。

### 7. 与目标课题（QACF-RAG）的契合度判定与应用定位 (Suitability Assessment)
- **契合度判定**：**核心对比参考 & 预算分配启发文献**（评分：**★★★★☆**）
- **契合与差异分析**：
  - **方法借鉴**：其 **Dual-Slope 排名感知差异化压缩配额思想**（高排名证据块少压、边缘块多压）以及“不仅找高信息增益部分，更要主动滤除高干扰噪声”的理念，可迁移至我方句子级预算分配。
  - **关键对比立论**：`Perception Compressor` 代表了免训练 **Token 级困惑度压缩** 的天花板，但其 2.2–3.0s 延迟、18GB 显存开销及语法破碎问题，恰恰证明了面向 SLM-RAG 必须转向**免 LLM 困惑度前向、保留完整句法结构的句子级轻量压缩范式（即 QACF-RAG）**。
- **论文引用与应用定位（*Applied Sciences*）**：
  - **Introduction & Related Work**：作为最新免训练 Token 级压缩 SOTA 代表引用，对比论证“Token 级语法破碎对 SLM 不友好 + 7B 困惑度计算过重”；
  - **Methodology**：在动态预算分配章节参考对比其排名感知预算倾斜思想。

---

## [15] Prompt Compression with Context-Aware Sentence Encoding for Fast and Improved LLM Inference (CPC)

### 1. 精确文献元数据 (Bibliographic Metadata)
- **作者 (Authors)**: Barys Liskavets, Maxim Ushakov, Shuvendu Roy, Mark Klibanov, Ali Etemad, Shane Luke（Alterra AI, Palo Alto, USA; Queen's University, Canada; Workday Inc.）
- **英文标题 (Title)**: *Prompt Compression with Context-Aware Sentence Encoding for Fast and Improved LLM Inference*
- **发表载体与年份 (Venue & Year)**: *Proceedings of the AAAI Conference on Artificial Intelligence (AAAI 2025)*, Copyright © 2025 AAAI, pp. 1–10
- **DOI / arXiv ID**: `arXiv:2409.01227v3 [cs.CL]` (18 Dec 2024; Code: `https://github.com/Workday/cpc`)

### 2. 文章主题与研究痛点 (Theme & Research Problem)
- **研究领域**: 面向高速高质量 LLM 推理的**上下文感知句子编码与句子级抽取式提示压缩（Context-Aware Sentence-Level Prompt Compression, CPC）**。
- **核心痛点**:
  1. **Token 级删除导致语义断裂与高延迟**：LLMLingua 系列删除中间词会导致句子失去语法连贯性（尤其在高压缩比下丢失否定词、修饰关系），且分块迭代计算条件困惑度耗时严重；
  2. **传统句子编码器的“去语境孤立编码”盲区**：若直接用现成句子嵌入模型（如 `SentenceBERT`、`all-mpnet-base-v2`、`LLM2Vec`）对切分后的单句独立编码，当某句包含代词指代（如 *"He later won the prize"*）或跨句隐式线索时，脱离全文语境的单句向量根本无法与查询匹配！

### 3. 核心内容与方法架构 (Core Content & Methodology)
1. **上下文依赖问答检索数据集构建（CQR Dataset）**：
   - 从 WikiText 长文档 $C$ 中采样锚点句 $P$，提示 `gpt-3.5-turbo-instruct` 生成**仅靠单句 $P$ 无法回答、必须结合上下文 $C$ 才能回答**的 $(Q, A)$ 对，并用二次验证提示剔除单句可答样本；
   - **KL 散度严格负采样过滤**：先用 `all-mpnet-base-v2` 初筛与 $Q, A$ 余弦相似度低于阈值 $\eta$ 的候选负例句，再用 `Phi-3-small-128k-instruct` 检验从全文 $C$ 中删去候选句 $S_{\text{Neg}}$ 前后答案 $A$ 生成概率分布的 KL 散度，仅保留 $\text{KL} \le \lambda = 4\times 10^{-3}$（确认删除后对回答毫无影响）的真负例句！
2. **双向注意力上下文感知句子编码器训练（Context-Aware Sentence Encoder $f_\theta$）**：以 `Mistral-7B-Instruct-v0.2` 为底座，**移除因果注意力掩码改为双向自注意力（Bidirectional Attention）**，结合 LoRA（$r=16$）在联合损失（掩码下一词预测 $\mathcal{L}_{\text{MNTP}}$ + 对比学习 $\mathcal{L}_{\text{SC}}$）下微调。
3. **单次前向跨度池化与保序句子抽取（Inference Pipeline）**：推理时将整篇长上下文 $C$ 一次性输入编码器 $f_\theta$，对第 $k$ 个句子的起止 Token 跨度 $[i_k, j_k]$ 执行均值池化得到**融合了全文语境的句子嵌入 $\xi_{S_k, C}$**；同时独立编码问题得到 $\xi_Q$，计算余弦相似度排序，贪心选取高分句直至达到预算上限 $\tau \cdot L$，最后**恢复各句在原文中的先后顺序**输出。

### 4. 理论基础与数学模型 (Theory & Mathematical Formulation)
- **KL 散度无损负样本验证准则**：
  $$D_{\text{KL}}\Big( \phi(A \mid C) \;\Big\|\; \phi(A \mid C \setminus \{S_{\text{Neg}}\}) \Big) \le \lambda \quad (\lambda = 4 \times 10^{-3})$$
- **全语境跨度均值池化表征（Contextualized Span Mean-Pooling）**：设双向 Transformer 输出整篇文档 $C$ 的逐 Token 隐状态序列 $H = f_\theta(C) \in \mathbb{R}^{L \times d}$，对句子 $S_k$ 对应的 Token 索引区间 $[i_k, j_k]$：
  $$\xi_{S_k, C} = \frac{1}{j_k - i_k + 1} \sum_{t = i_k}^{j_k} H_t, \quad \text{Score}(S_k \mid Q, C) = \frac{\xi_{S_k, C} \cdot \xi_Q}{\|\xi_{S_k, C}\| \, \|\xi_Q\|}$$
- **多目标训练损失**：$\mathcal{L} = \mathcal{L}_{\text{SC}} + \mathcal{L}_{\text{MNTP}}$，其中 $\mathcal{L}_{\text{SC}}$ 为带 $M=2$ 个硬负例及批内负例的 InfoNCE 对比损失：
  $$\mathcal{L}_{\text{SC}} = -\log \frac{\exp(\text{sim}(\xi_Q, \xi_{P, C}) / \tau_t)}{\exp(\text{sim}(\xi_Q, \xi_{P, C}) / \tau_t) + \sum_{m} \exp(\text{sim}(\xi_Q, \xi_{S_{\text{Neg}, m}, C}) / \tau_t)}$$

### 5. 实验过程与关键数据 (Experimental Process & Quantitative Findings)
- **实验设置**：评测 `LongBench`（2,000 及 3,000 tokens 预算约束）与 `ZeroSCROLLS`（2,000 及 3,000 tokens 约束），对比 `LLMLingua`、`LLMLingua-2`、`LongLLMLingua`、`Selective Context` 以及现成句向量基线（`all-mpnet-base-v2`、`LLM2Vec`）。
- **核心性能与速度数据**：
  - **LongBench 精度全面夺冠**：在 3,000 / 2,000 tokens 约束下，`CPC` 取得 **50.0 / 49.5** 平均分，全面超越 `LongLLMLingua`（**48.8 / 48.0**）、`LLMLingua-2`（42.2 / 39.1）、`LLMLingua`（37.2 / 35.4）以及未压缩原文（**44.0**，提升 **+6.0 分**）；且在更严苛的 2k 短预算下领先优势更大！
  - **ZeroSCROLLS**：在 3,000 / 2,000 tokens 下达 **34.9 / 33.8**（对比 `LongLLMLingua` 32.5 / 32.1）；
  - **上下文感知编码有效性验证**：显著优于独立单句编码的 `MPNet-v2`（LongBench 2k 为 **47.2** vs CPC **49.5**）和未做语境跨度微调的 `LLM2Vec`（**42.9**）；值得注意的是，**即便仅用现成轻量 `MPNet-v2` 做句子级选择（47.2），在 2k 短预算下也已明显击败所有 Token 级 LLMLingua-2（39.1）与未压缩原文（44.0）！**
  - **推理延迟质变飞跃（A100 实测）**：平均压缩延迟仅 **0.28s**、中位延迟仅 **0.15s**，相比 `LongLLMLingua`（平均 **7.70s** / 中位 **1.64s**）实现 **平均 27.5×、中位 10.93× 加速**，且随序列长度呈近线性增长。

### 6. 主要结论与局限性 (Conclusions & Limitations)
- **主要结论**：句子级抽取完美保持了语法语义完整性，结合整篇文档上下文感知编码可在亚秒级延迟下大幅超越 Token 级压缩器，尤其在严苛短窗口预算下优势显著。
- **局限性**：
  1. **编码器体积过大（7B 参数）**：`CPC` 依赖双向微调的 `Mistral-7B` 作为句子编码器（FP16 需 ~14GB 显存），在面向小语言模型（如 1.5B–3B SLM）的端侧部署中，“7B 压缩器配 3B 阅读器”本末倒置；
  2. **静态固定长度预算 $\tau \cdot L$**：无法根据查询难易度或检索噪声比例动态伸缩保留长度；
  3. **贪心 Top-K 选取缺乏句间冗余过滤**：仅按余弦相似度独立排序截断，多文档/多段落中高度重复的高分句会被同时选入；且仅靠纯稠密向量匹配，对罕见专有名词/精确数字等词汇级硬匹配存在盲区（见文献 `[16]`/`[20]`）。

### 7. 与目标课题（QACF-RAG）的契合度判定与应用定位 (Suitability Assessment)
- **契合度判定**：**核心直接契合 & 句子级架构强力支撑文献**（评分：**★★★★★**）
- **契合与差异分析**：
  - **关键实证支撑**：`CPC` 用详实数据（甚至包括其消融表中的轻量 `MPNet-v2` 47.2 分 vs `LLMLingua-2` 39.1 分）铁证了**在短上下文窗口约束下，句子级抽取无论在推理延迟还是下游回答质量上均显著优于 Token 级删除**，且“按原文顺序重排还原选中句”能极大改善可读性。
  - **我方创新突破点**：我们针对 `CPC` 的三大短板实现精准超越——① 用**免训练轻量级嵌入 + 局部上下文窗口/标题增强 + 词汇精确匹配双信号**替代其昂贵的 7B 微调编码器；② 引入**跨句冗余惩罚**替代其简单 Top-K 贪心截断；③ 引入**查询感知自适应动态预算**替代其静态 $\tau$。
- **论文引用与应用定位（*Applied Sciences*）**：
  - **Introduction & Related Work**：作为 AAAI 2025 最新句子级提示压缩代表重点评述；
  - **Methodology & Experiments**：引用其“保序句子重构”操作，并将其纯语义 Top-K 句子选择机制（尤其轻量编码器变体）作为消融双信号融合、冗余过滤与动态预算的核心对比参照。

---

## [16] An Analysis of Fusion Functions for Hybrid Retrieval

### 1. 精确文献元数据 (Bibliographic Metadata)
- **作者 (Authors)**: Sebastian Bruch, Siyu Gai, Amir Ingber（Pinecone, USA; University of California, Berkeley, USA; Pinecone, Israel）
- **英文标题 (Title)**: *An Analysis of Fusion Functions for Hybrid Retrieval*
- **发表载体与年份 (Venue & Year)**: *ACM Transactions on Information Systems (ACM TOIS)*, Vol. 42, No. 1, Article 20, 2023, pp. 1–35（PDF 为作者定稿版 `arXiv:2210.11934v2 [cs.IR]`, 4 May 2023，共 36 页）
- **DOI / arXiv ID**: `arXiv:2210.11934v2`（ACM TOIS DOI: `10.1145/3596512`）

### 2. 文章主题与研究痛点 (Theme & Research Problem)
- **研究领域**: 词汇检索（Lexical Search，如 BM25）与稠密语义检索（Semantic Search，如内积/余弦）的**混合分数融合函数理论分析与公理化设计（Convex Combination vs. Reciprocal Rank Fusion）**。
- **核心痛点**:
  1. 工业界与学界普遍盲目推崇倒数排名融合（RRF，默认常数 $k=60$），误以为其“真正无参且优于线性加权”；
  2. 线性凸组合（Convex Combination, CC）依赖对异构无界/不同量纲分数的归一化（Min-Max、Z-Score 等），缺乏关于不同归一化算子如何影响排序等价性与跨域参数稳定性的严格数学证明。

### 3. 核心内容与方法架构 (Core Content & Methodology)
1. **公理化提出混合融合函数的五大理想性质（Five Desiderata）**：单调性（Monotonicity）、齐次性（Homogeneity）、有界性（Boundedness $[0,1]$）、**小利普希茨连续性（Small Lipschitz Continuity，保证微小原始分数波动不会引发融合分剧烈跳变）**、以及参数物理可解释性与极高样本效率。
2. **揭示 RRF 的三大缺陷**：
   - RRF 实质隐含多个敏感超参（常数 $k$ 及两路候选截断深度 $\eta_{\text{Lex}}, \eta_{\text{Sem}}$），跨域泛化极不稳定；
   - RRF 彻底丢弃了**原始相关性分数的幅值与分差信息（Score Magnitudes & Gaps）**——阶梯式离散排名违背小利普希茨连续性（作者构造平滑 Sigmoid 近似排名函数 `SRRF` 证明平滑保留分差即可显著击败原始 `RRF`！）。
3. **提出理论极值缩放凸组合方法 `TM2C2`（Theoretical Min-Max Convex Combination）**：利用评分函数的**理论下确界 $\inf f_o$**（BM25 理论下界为 $0$，余弦相似度理论下界为 $-1$）配合查询级实测上界 $M_q$ 构造有界单调线性归一化 $\phi_{\text{TMM}}$，避免了经验最小值受检索截断长度影响而漂移的问题，使最优凸组合权重 $\alpha$ 在不同领域间高度稳定在 $[0.6, 0.8]$ 区间。

### 4. 理论基础与数学模型 (Theory & Mathematical Formulation)
- **凸组合（CC）与倒数排名融合（RRF）统一形式**：
  $$f_{\text{CC}}(q, d) = \alpha \, \phi_{\text{Sem}}(f_{\text{Sem}}(q, d)) + (1 - \alpha) \, \phi_{\text{Lex}}(f_{\text{Lex}}(q, d)), \quad \alpha \in [0, 1]$$
  $$f_{\text{RRF}}(q, d) = \frac{1}{\kappa + \pi_{\text{Sem}}(q, d)} + \frac{1}{\kappa + \pi_{\text{Lex}}(q, d)}$$
- **线性归一化排序等价性定理（Lemma 4.2 & Theorem 4.5）**：对任意有界仿射单调归一化 $\phi(s) = a_q s + b_q$，若两路分数跨度的相对膨胀比 $\lambda_q = \frac{\Delta_{\text{Sem}}(q)}{\Delta_{\text{Lex}}(q)}$ 在查询分布上集中于均值附近，则不同线性归一化方法诱导的文档全序关系在凸权重平移变换 $\alpha \mapsto \alpha'$ 下**近似严格保序等价**！
- **`TM2C2` 理论下界极值归一化公式**：
  $$\phi_{\text{TMM}}\big(f_o(q, d)\big) = \frac{f_o(q, d) - \inf f_o}{\max_{d' \in R_o(q)} f_o(q, d') - \inf f_o} \in [0, 1]$$
  其中对 BM25 取 $\inf f_{\text{Lex}} = 0$；对余弦相似度取 $\inf f_{\text{Sem}} = -1$（若内积有界则取对应理论下界）。

### 5. 实验过程与关键数据 (Experimental Process & Quantitative Findings)
- **实验设置**：评测 **MS MARCO Passage**（同域）及 **BEIR 基准 8 个异构领域数据集**（`TREC-COVID`、`NFCorpus`、`BioASQ`、`NQ`、`HotpotQA`、`FiQA`、`ArguAna`、`Quora`），组合 `BM25` 与多种稠密/稀疏神经模型（`TAS-B`、`ANCE`、`Contriever`、`SPLADE` 等）。
- **关键量化结论**：
  - **全面击败 RRF**：无论在同域（MS MARCO）还是零样本跨领域（BEIR）迁移设置下，`CC`（尤其是 `TM2C2`）在 `NDCG@10`、`NDCG@1000` 和 `Recall@1000` 上几乎全线显著优于 `RRF`（例如在 HotpotQA、NQ、FiQA、TREC-COVID 上均带来数个百分点的显著增益）；
  - **极高样本效率与零样本跨域鲁棒性**：仅需不到 **1%–5% 的少量验证查询**（几十条样本）即可收敛至全局最优 $\alpha^*$；即便完全免调参固定迁移（如 $\alpha \approx 0.7$），`TM2C2` 因消除了经验最小值偏移，跨域表现大幅优于普通 Min-Max CC 与 RRF。

### 6. 主要结论与局限性 (Conclusions & Limitations)
- **主要结论**：在混合词汇与语义信号时，基于理论下界归一化的有界凸组合（`TM2C2`）在数学性质（利普希茨连续、有界保距）、跨域参数稳定性与检索精度上全面优于 RRF。
- **局限性**：仅研究检索阶段的文档级双路分数融合排序，未涉及检索后句子级压缩、冗余去重或基于融合分数分布特征的动态截断预算决策。

### 7. 与目标课题（QACF-RAG）的契合度判定与应用定位 (Suitability Assessment)
- **契合度判定**：**重要理论与核心数学模块支撑文献**（评分：**★★★★★**）
- **契合与差异分析**：这篇 TOIS 经典论文为我们 QACF-RAG 的 **“双信号查询感知打分 + 动态预算截断”** 提供了无懈可击的数学理论背书！
  1. **为什么 QACF-RAG 必须用 `TM2C2` 凸组合而非 RRF 融合句级 BM25 与稠密语义分？** 除了精度更高、参数免训练固定（如 $\alpha \in [0.6, 0.75]$）跨域泛化稳健外，更致命的原因在于：**RRF 抹平了原始分数的置信度分差（Gaps）与分布形态，而 `TM2C2` 保持了 $[0,1]$ 有界性与利普希茨连续性，完好保留了查询对候选句集的“相关性分布陡峭度/熵/断崖分差”**——这正是我们下游**查询感知自适应预算控制器**得以精准判断“该留几句”的数学前提！
- **论文引用与应用定位（*Applied Sciences*）**：
  - **Methodology（核心公式理论依据）**：在构建句级词汇-语义双信号融合评分函数时直接引用 Bruch et al. (ACM TOIS 2023) 的五大公理与 `TM2C2` 理论下界归一化公式，严密论证不采用 RRF 的数学原因。

---

## [17] A Dense Representation Framework for Lexical and Semantic Matching

### 1. 精确文献元数据 (Bibliographic Metadata)
- **作者 (Authors)**: Sheng-Chieh Lin, Jimmy Lin（University of Waterloo, Waterloo, Ontario, Canada）
- **英文标题 (Title)**: *A Dense Representation Framework for Lexical and Semantic Matching*
- **发表载体与年份 (Venue & Year)**: *ACM Transactions on Information Systems (ACM TOIS)*, Vol. 41, No. 4, Article 110, 2023, pp. 1–29（PDF 为 `arXiv:2206.09912v2 [cs.IR]`, 25 Feb 2023，共 29 页）
- **DOI / arXiv ID**: `arXiv:2206.09912v2`（ACM TOIS DOI: `10.1145/3579997`；Code: `https://github.com/castorini/dhr`）

### 2. 文章主题与研究痛点 (Theme & Research Problem)
- **研究领域**: 统一稀疏词汇匹配与稠密语义匹配的**低维稠密词汇表征（DLR）与单栈稠密混合表征框架（DHR）**。
- **核心痛点**: 传统混合检索需要同时维护两套完全异构的软件栈（如基于倒排索引的 Lucene 跑 BM25/SPLADE + 基于向量索引的 Faiss 跑稠密嵌入），系统耦合复杂、内存翻倍且延迟受限于慢速分支；而 30,522 维 WordPiece 稀疏词表向量难以直接做低维稠密矩阵加速。

### 3. 核心内容与方法架构 (Core Content & Methodology)
1. **免训练稀疏向量稠密化（Dense Lexical Representations, DLRs）**：将高维词表稀疏向量 $v \in \mathbb{R}^V$（如 BM25 260 万维或 BERT 词表 30,522 维）按步长切片划分为 $M$ 个桶（如 $M=768$ 或 $128$），对每个桶执行**最大池化（Max-Pooling）**，记录桶内最大权重值 `val`（`float16`）及其桶内局部词项偏移索引 `idx`（`uint8`/`uint16`）。
2. **门控内积匹配算子（Gated Inner Product, GIP）**：查询与文档的 DLR 仅在同桶局部词项索引完全一致时才累加权重乘积，精确近似原高维稀疏内积。
3. **单编码器联合训练稠密混合表征（Dense Hybrid Representations, DHRs）**：基于轻量级 **66M 参数 `DistilBERT`**，提出专门适配池化的 `DeLADE` 词汇头（用 Softmax + 线性词权重替代 SPLADE 的 ReLU + FLOPs 正则），并与 `[CLS]` 稠密语义向量按权重 $\sqrt{\lambda}$ 拼接为单一混合表征 `(DeLADE + [CLS])_DHR`，辅以“阈值截断近似 GIP / PQ 粗排 $\to$ 精确 GIP 重排”两阶段加速。

### 4. 理论基础与数学模型 (Theory & Mathematical Formulation)
- **步长分组最大池化稠密化（Strided Max-Pooling Densification）**：设桶宽 $B = \lceil V / M \rceil$，第 $m \in [0, M-1]$ 维的数值与索引对为：
  $$x^{\text{val}}[m] = \max_{i \in \{0, \dots, B-1\}} v[m + i \cdot M], \quad x^{\text{idx}}[m] = \arg\max_{i \in \{0, \dots, B-1\}} v[m + i \cdot M]$$
- **门控内积（Gated Inner Product, GIP）与混合打分**：
  $$\text{GIP}(q^{\text{DLR}}, d^{\text{DLR}}) = \sum_{m=0}^{M-1} q^{\text{val}}[m] \, d^{\text{val}}[m] \, \mathbb{I}\!\left( q^{\text{idx}}[m] = d^{\text{idx}}[m] \right)$$
  $$\text{Score}_{\text{DHR}}(q, d) = \text{GIP}(q^{\text{DLR}}, d^{\text{DLR}}) + \lambda \left\langle q^{\text{DSR}}, d^{\text{DSR}} \right\rangle$$

### 5. 实验过程与关键数据 (Experimental Process & Quantitative Findings)
- **实验设置**：同域评测 `MS MARCO Passage` 与 `TREC DL 2019/2020`，零样本跨领域评测 **BEIR 13 个数据集**。
- **关键量化结论**：
  - **免训练稠密化几乎无损**：将 30,522 维 `uniCOIL`/`SPLADE` 压至 **768 维 DLR** 精度损失 **$<1\%$**，压至 **128 维** 损失 **$<5\%$**，GPU 检索延迟从数十毫秒降至个位数毫秒；
  - **66M 小模型媲美重型多向量模型**：单模型 `(DeLADE+[CLS])+_DHR`（66M DistilBERT）在 MS MARCO Dev 上 `MRR@10` 达 **0.386**，在 BEIR 13 数据集零样本平均 `nDCG@10` 高达 **0.498**，追平重型多向量 `ColBERTv2`（**0.499**）与 `SPLADEv2`（**0.499**），同时索引体积仅 **5.4–22 GB**（远小于 ColBERTv2），单查询 GPU 延迟仅 **28–33 ms**，且具备词项级精确匹配可解释性！

### 6. 主要结论与局限性 (Conclusions & Limitations)
- **主要结论**：词汇精确匹配与稠密语义匹配高度互补，通过紧凑双信号联合建模，仅 66M 参数的轻量模型即可在零样本跨领域场景达到 SOTA 检索鲁棒性。
- **局限性**：聚焦于第一阶段大规模语料库检索与索引压缩，未讨论检索后上下文剪枝、句间冗余消除与面向生成模型的上下文预算控制。

### 7. 与目标课题（QACF-RAG）的契合度判定与应用定位 (Suitability Assessment)
- **契合度判定**：**重要理论与双信号互补性支撑文献**（评分：**★★★☆☆**）
- **契合与差异分析**：虽然我们不需要构建大规模 PQ/GIP 向量库，但该文有力证明了**在轻量级参数规模（66M 级小模型）与跨领域零样本场景下，纯稠密嵌入在罕见实体与精确词面匹配上必然劣于“词汇 + 语义”混合表征**。这直接支撑了我们 QACF-RAG 在句子级重打分阶段坚持采用 **轻量稠密嵌入 + 细粒度词汇重叠/BM25 双信号融合** 的设计合理性。
- **论文引用与应用定位（*Applied Sciences*）**：
  - **Related Work & Methodology**：作为混合词汇-语义匹配提升跨领域零样本鲁棒性与边缘轻量效率的权威 TOIS 文献引用。

---

## [18] PARADE: Passage Representation Aggregation for Document Reranking

### 1. 精确文献元数据 (Bibliographic Metadata)
- **作者 (Authors)**: Canjia Li, Andrew Yates, Sean MacAvaney, Ben He, Yingfei Sun（University of Chinese Academy of Sciences, Beijing, China; Max Planck Institute for Informatics, Germany; Institute of Software, CAS; Georgetown University, USA）
- **英文标题 (Title)**: *PARADE: Passage Representation Aggregation for Document Reranking*
- **发表载体与年份 (Venue & Year)**: *ACM Transactions on Information Systems (ACM TOIS)*, Vol. 42, No. 2, Article 38, 2023, pp. 1–26（PDF 为作者预印本 `arXiv:2008.09093v2 [cs.IR]`, 10 Jun 2021，共 12 页）
- **DOI / arXiv ID**: `arXiv:2008.09093v2`（ACM TOIS DOI: `10.1145/3600088`）

### 2. 文章主题与研究痛点 (Theme & Research Problem)
- **研究领域**: 长文档重排序中的**分块段落表征聚合机制（Passage Representation Aggregation）与不同查询信息分布形态的匹配规律研究**。
- **核心痛点**: 受限于 PLM 512 tokens 窗口与 $O(n^2)$ 复杂度，传统长文档排序采用 `MaxP / FirstP / SumP` 等简单**段落分数聚合（Score Aggregation）**，忽略了跨段落语义综合；同时学界缺乏对“何时该综合多段落信息、何时多段落聚合反而引入噪声伤害性能”的系统揭示。

### 3. 核心内容与方法架构 (Core Content & Methodology)
1. **滑窗分块与交叉编码**：将长文档按 225 tokens 长度、200 tokens 步长切分为最多 $n=16$ 个重叠段落 $P_1, \dots, P_n$，分别与查询 $q$ 拼接输入共享权重的 PLM（如 `BERT` / `ELECTRA`）提取各段 `[CLS]` 表征 $p_i^{\text{cls}}$。
2. **多范式段落表征聚合（`PARADE` 家族）**：系统对比了 `PARADE-Avg`、`PARADE-Max`（特征维最大池化）、`PARADE-Attn`（前馈注意力加权）、`PARADE-CNN` 以及 `PARADE-Transformer`（2 层跨段落自注意力编码器聚合全局 `[CLS]` 后线性打分）。
3. **跨规模知识蒸馏加速**：针对 16 个段落并发编码显存与算力开销大的问题，用 MSE 逻辑值蒸馏将 `BERT-Base PARADE` 压缩至轻量级 `BERT-Small`（35M 参数）/ `BERT-Tiny`（4.4M）。

### 4. 理论基础与数学模型 (Theory & Mathematical Formulation)
- **分层段落表征聚合模型**：
  $$p_i^{\text{cls}} = \text{PLM}(\texttt{[CLS]} \circ q \circ \texttt{[SEP]} \circ P_i \circ \texttt{[SEP]}), \quad i = 1, \dots, n$$
  $$d^{\text{cls}} = \text{Aggregator}\big(\texttt{[CLS]}_{\text{agg}}, \, p_1^{\text{cls}} + E_1, \dots, p_n^{\text{cls}} + E_n\big), \quad s(q, D) = w^T d^{\text{cls}}$$
- **核心信息检索公理洞察——“最大段落偏置（Maximum Passage Bias）”与长度归一化公理 LNC1**：
  作者结合 IR 公理 **LNC1（向文档追加不相关内容不应提高相关性分数，但拼接噪声极易干扰深层聚合器）** 统计了各数据集每篇相关文档内相关段落的数量分布，揭示出一条决定性的二分规律：
  - **广义/弥散型查询（Broad/Dispersed Information Needs，如 Robust04、GOV2，其中 GOV2 40% 相关文档含 $\ge 3$ 个相关段落）**：必须跨段综合，`PARADE-Transformer` 显著占优；
  - **精准定位/单点事实型查询（Pinpointed/Single-Passage Queries，如 MS MARCO 98%–99% 仅单段相关，TREC DL 66%–67%，Genomics 62%）**：聚合非相关段落会注入严重干扰噪声，此时极简 `PARADE-Max` 反而击败复杂的 `PARADE-Transformer`！

### 5. 实验过程与关键数据 (Experimental Process & Quantitative Findings)
- **实验设置**：横跨 **4 个权威长文档基准**——`TREC Robust04`、`GOV2`、`TREC DL 2019 Document`、`TREC Genomics 2006/2007`。
- **关键量化数据**：
  - **弥散型数据集大幅领先**：在 `Robust04` 上，`ELECTRA-Base PARADE-Transformer` 取得 **`nDCG@20 = 0.6130 / P@20 = 0.5492`**（`BERT-Base` 版 `0.5659` 大幅超越 `Dai-MaxP` 的 `0.5067` 以及稀疏长窗口模型 `Longformer-QA` / `QDS-Transformer` 的 `0.457`）；`GOV2` 达 **`nDCG@20 = 0.6024`**；
  - **单点事实型数据集反转验证**：在 `TREC DL 2019` 上，`PARADE-Max`（`nDCG@10 = 0.684`）优于 `PARADE-Transformer`（`0.666`）；在 `Genomics` 上 `PARADE-Max` 同样占优；
  - **轻量化蒸馏**：蒸馏后的 6 层 `BERT-Small PARADE`（35M 参数，单文档延迟仅 **1.14 ms**）在 Robust04 上达到 `nDCG@20 = 0.5387`，以数倍速度反超 110M 的 `BERT-Base MaxP`（`0.5284`）。

### 6. 主要结论与局限性 (Conclusions & Limitations)
- **主要结论**：不存在对所有查询类型通吃的固定上下文聚合范围——信息弥散的复杂查询需要多段证据融合，而信息集中的单点查询若强行纳入过多边缘段落反而因噪声恶化性能。
- **局限性**：服务于文档级重排序标量打分而非面向生成器的文本压缩；固定切分 16 个 225-token 大块编码成本高，未进行细粒度过滤与去重。

### 7. 与目标课题（QACF-RAG）的契合度判定与应用定位 (Suitability Assessment)
- **契合度判定**：**重要理论支撑文献（查询感知自适应预算的 IR 理论根基）**（评分：**★★★★☆**）
- **契合与差异分析**：`PARADE` 发现的 **“单点定位型查询 vs. 多段弥散型查询对无关上下文噪声敏感度截然相反（LNC1 噪声稀释效应）”**，为我们 QACF-RAG **为什么绝不能采用静态固定压缩率/固定 Top-$K$ 句，而必须设计“查询感知自适应预算控制”** 提供了极具说服力的信息检索理论与实证支撑：当查询属于事实单点型（相关性分数高度集中于极少数句子）时，必须激进截断以防无关段落污染 SLM；当查询属于广义/多跳弥散型（多句呈现显著相关性）时，则需自适应放宽预算保留多源互补证据！
- **论文引用与应用定位（*Applied Sciences*）**：
  - **Introduction & Methodology（动态预算动机论证）**：引用 Li et al. (ACM TOIS 2023) 关于单点查询与弥散查询的实证二分规律及 LNC1 噪声敏感性分析，作为设计查询感知动态上下文预算机制的核心理论依据。

---

## [19] The Power of Selecting Key Blocks with Local Pre-ranking for Long Document Information Retrieval (KeyB / KeyBLD)

### 1. 精确文献元数据 (Bibliographic Metadata)
- **作者 (Authors)**: Minghan Li, Diana Nicoleta Popa, Johan Chagnon, Yagmur Gizem Cinar, Eric Gaussier（Université Grenoble Alpes, France; Telepathy Labs, Switzerland; University of Wollongong, Australia; Amazon, UK）
- **英文标题 (Title)**: *The Power of Selecting Key Blocks with Local Pre-ranking for Long Document Information Retrieval*
- **发表载体与年份 (Venue & Year)**: *ACM Transactions on Information Systems (ACM TOIS)*, Vol. 41, No. 3, Article 73, 2023, pp. 1–34（PDF 为作者定稿版 `arXiv:2111.09852v3 [cs.IR]`, 15 Oct 2022，印有官方 DOI `https://doi.org/10.1145/3568394`，共 34 页）
- **DOI / arXiv ID**: `10.1145/3568394` / `arXiv:2111.09852v3`

### 2. 文章主题与研究痛点 (Theme & Research Problem)
- **研究领域**: 长文档神经信息检索中的**标点对齐细粒度语块切分、文档内局部预排序选择（Local Key Block Pre-ranking）与保序短文档重构**。
- **核心痛点**:
  1. 截断法（FirstP，仅取前 512 tokens）丢失后文关键信息；滑窗全段落聚合法（如 16 段 PARADE）计算与显存开销高昂且混入大量文档内无关段落噪声；稀疏注意力模型（Longformer / QDS-Transformer）训练昂贵且仍受噪声干扰；
  2. 缺乏对“相关语块在长文档内真实空间位置分布”以及“词汇精确匹配 vs. 神经语义匹配在细粒度语块筛选上的速度-精度权衡”的深入研究。

### 3. 核心内容与方法架构 (Core Content & Methodology)
1. **标点感知动态规划细粒度切块（CogLTX Punctuation-Aware Block Segmentation）**：利用标点符号赋予不同切分代价，通过动态规划将长文档切分为**最大不超过 63 tokens（实测平均约 54 tokens，相当于 2–3 个完整自然句）**的语法完整小语块（Blocks），严禁在句中强行截断。
2. **两大关键实证统计发现**：
   - **全文档位置均匀性**：在 Robust04、GOV2、MQ2007/2008 上统计发现，相关语块遍布文档从头到尾所有十分位区间（**超过 41% 的关键语块位于文档后半部分**），彻底证伪了头部截断假设；
   - **词汇鸿沟量化**：引入 WordNet 同义/上下位模糊匹配可比纯词面精确匹配多找回高达 **+22.85%** 的相关语块，证明细粒度语块选择必须兼顾词汇与语义匹配！
3. **局部关键块预排序与原序拼接重构（`KeyB` 框架）**：对每篇候选文档内部的所有 63-token 语块进行查询相关性打分，仅挑出 Top-$k$ 个关键块，**严格按其在原文档中的先后出现顺序重新拼接**成不超过 512 tokens 的紧凑精简文档输入下游模型（如 `KeyB(vBERT)` 单次 512-token 编码，或 `KeyB(PARADE5)` 将 16 段削减为 5 段）。
4. **词汇打分 vs. 轻量神经块打分及两阶段级联构想**：系统对比了极速词汇打分（采用文档内局部块频逆文档块频的 `BM25` / `TF-IDF`）与学习的神经块打分（共享参数的自演进 `BinB` 与解耦轻量 `MiniLM` 交叉编码器 `BinB2`），并提出**“BM25 极速粗筛块 $\to$ 轻量神经模型精排块”的两阶段级联策略**。

### 4. 理论基础与数学模型 (Theory & Mathematical Formulation)
- **局部语块 BM25 打分（Local Block BM25）**：将文档 $D$ 视作语块集合 $\{b_1, \dots, b_m\}$，利用语块级词频 $tf(q_i, b_j)$ 与语块长度 $|b_j|$ 计算查询-语块词汇相关性：
  $$s_{\text{BM25}}(q, b_j) = \sum_{q_i \in q} \text{IDF}(q_i) \cdot \frac{tf(q_i, b_j) \cdot (k_1 + 1)}{tf(q_i, b_j) + k_1 \left(1 - b + b \cdot \frac{|b_j|}{\text{avgbl}}\right)}$$
- **保序子序列重构映射**：记选中 Top-$k$ 语块的原始位置索引升序排列为 $i_1 < i_2 < \dots < i_k$，重构短上下文为：
  $$\tilde{D}_q = b_{i_1} \oplus b_{i_2} \oplus \dots \oplus b_{i_k}, \quad \text{s.t.} \quad \sum_{r=1}^{k} |b_{i_r}| \le B_{\max}$$

### 5. 实验过程与关键数据 (Experimental Process & Quantitative Findings)
- **实验设置**：评测 `TREC DL 2019 Document`、`Robust04`、`GOV2`、`Million Query 2007/2008`，对比 `FirstP`、`MaxP`、`ICLI`、`QDS-Transformer`、`IDCM`、`PARADE-16`。
- **关键量化数据**：
  - **精度超越全段落与稀疏 Transformer**：在 `TREC DL 2019` 上，`KeyB(vBERT)_BinB` 仅用单个 512-token 窗口即取得 **`NDCG@10 = 0.707`**，全面击败 `IDCM`（`0.679`）、稀疏长窗口 `QDS-Transformer`（`0.667`）和 16 段 `PARADE`（`0.655`）——证明**剔除文档内部无关块再编码比暴力硬塞全文更准**！
  - **零训练 `BM25` 局部选块的惊人性价比**：`KeyB(PARADE5)_BM25` 仅用免训练 `BM25` 选出 5 个块段，在 Robust04 / GOV2 / TREC DL 上追平甚至超越 16 段完整 `PARADE`，**将输入段落数压缩 >3 倍，显存大幅降低，单查询总延迟从 1.512s 降至 0.956s**（其中 BM25 选块本身几乎零耗时，而纯神经块遍历耗时较长，故两阶段混合最具实用价值）。

### 6. 主要结论与局限性 (Conclusions & Limitations)
- **主要结论**：按标点边界切分细粒度语块（~54–63 tokens）并通过结合词汇与语义信号的局部预排序剔除文档内噪音、按原序拼接重构，能以更短输入和更低算力实现超越全长编码的精度。
- **局限性**：仅针对单篇文档内部的静态容量（如凑满 512 tokens）选块以服务排序任务，未考虑 RAG 多检索文档间的**跨文档语义冗余过滤**，也缺乏面向生成器的查询自适应可变长度预算。

### 7. 与目标课题（QACF-RAG）的契合度判定与应用定位 (Suitability Assessment)
- **契合度判定**：**重要方法模块支撑文献（细粒度分块、双信号混合与保序重构直接依据）**（评分：**★★★★☆**）
- **契合与差异分析**：该文从三个具体工程与方法细节上直接支撑 QACF-RAG：
  1. **标点对齐细粒度切分（句子 / ~50–60 token 语块）**：证实按标点完整语义边界做细粒度切分远优于固定长度暴力截断；
  2. **词汇（BM25）+ 轻量语义信号协同**：用 WordNet 统计（+22.85% 语义召回）与 BM25 零耗时实验共同论证了结合快速词汇信号与轻量语义信号的必要性；
  3. **文档内原序拼接（Order-Preserving Reconstruction）**：证明选中细粒度片段按原文相对顺序重组能保持局部篇章连贯性。我们在此基础上将其从“单文档定长排序预处理”拓展为“多文档查询自适应动态预算 + 跨文档冗余过滤的 SLM-RAG 压缩器”。
- **论文引用与应用定位（*Applied Sciences*）**：
  - **Methodology（文本切分、双信号评分与保序重组小节）**：直接引用 Li et al. (ACM TOIS 2023, DOI: `10.1145/3568394`) 支撑标点对齐细粒度单元划分、词汇-语义互补性及原序上下文重构策略。

---

## [20] Dense Text Retrieval Based on Pretrained Language Models: A Survey

### 1. 精确文献元数据 (Bibliographic Metadata)
- **作者 (Authors)**: Wayne Xin Zhao, Jing Liu, Ruiyang Ren, Ji-Rong Wen（Renmin University of China, Beijing, China; Baidu Inc., Beijing, China）
- **英文标题 (Title)**: *Dense Text Retrieval Based on Pretrained Language Models: A Survey*
- **发表载体与年份 (Venue & Year)**: *ACM Transactions on Information Systems (ACM TOIS)*, Vol. 42, No. 4, Article 89, 2024, pp. 1–60（PDF 为 `arXiv:2211.14876v1 [cs.IR]`, 27 Nov 2022，共 41 页，系统综述 351 篇核心文献）
- **DOI / arXiv ID**: `arXiv:2211.14876v1`（ACM TOIS DOI: `10.1145/3637870`）

### 2. 文章主题与研究痛点 (Theme & Research Problem)
- **研究领域**: 基于预训练语言模型（PLM）的**稠密文本检索全景技术综述**（涵盖模型架构、对比学习与蒸馏训练、近似最近邻索引以及多阶段流水线与 RAG 集成四大支柱）。
- **核心痛点**: 梳理稠密表征检索相比传统稀疏检索的优势边界，系统剖析双编码器表征瓶颈、硬负例假阴性噪声、**跨领域零样本精确词面匹配退化（OOD Vulnerability）**、以及**神经模型对无关噪声注入违反经典 IR 公理**等根本挑战。

### 3. 核心内容与方法架构 (Core Content & Methodology)
围绕四大核心维度构建分类体系：
1. **架构设计（Architecture）**：对比单向量双编码器（Bi-Encoder，高效离线索引但交互受限）、多向量延迟交互（ColBERT / MVR，细粒度但存储巨大）、全交互交叉编码器（Cross-Encoder，精度高但无法离线索引）及**稀疏-稠密混合架构**；特别总结了 **查询自适应检索路由（Query-Adaptive Strategy Selection，如 Arabzadeh et al., 2021）** 根据查询特征动态权衡稀疏/稠密/混合策略。
2. **训练范式（Training）**：总结批内/跨批负采样、动态硬负例挖掘、交叉编码器去噪（`RocketQA`、`SimANS`）、**引入文本-文本相似度约束区分正例与高相似干扰负例（`PAIR`, Ren et al., 2021）**、多粒度知识蒸馏（KL / Margin-MSE / Listwise）及面向检索的瓶颈自编码器预训练（`Condenser`、`SimLM`、`RetroMAE`）。
3. **高效索引（Indexing）**：总结图索引（`HNSW`）、倒排簇索引（`IVF`）与乘积量化（`PQ` / `JPQ`）的内存-延迟权衡。
4. **系统集成与下游应用（Integration & RAG）**：剖析 `Retrieve-then-Rerank` 级联流水线、多跳浓缩检索（如 `Baleen` 跨跳提取关键句浓缩上下文）以及稠密检索器在跨域零样本场景（BEIR）与公理鲁棒性上的系统短板。

### 4. 理论基础与数学模型 (Theory & Mathematical Formulation)
- **双编码器内积/余弦匹配与对比学习通用损失**：
  $$s(q, d) = \text{sim}\big(E_Q(q), \, E_D(d)\big), \quad \mathcal{L}_{\text{CE}} = -\log \frac{e^{s(q, d^+)/\tau}}{e^{s(q, d^+)/\tau} + \sum_{d^- \in \mathcal{D}_q^-} e^{s(q, d^-)/\tau}}$$
- **三大关键理论洞察总结**：
  1. **零样本词面匹配缺陷**：纯稠密单向量存在信息压缩瓶颈，面对未见领域的罕见实体、数字与专有名词（如 BioASQ、SciFact、EntityQuestions）常落后于 BM25，**稀疏词汇信号与稠密语义信号融合是提升零样本泛化最稳健的途径**；
  2. **文本间语义相似性与冗余结构（Text-centric Similarity）**：真实检索结果中普遍存在大量语义高度相近的近似重复段落，仅靠 $(q, d)$ 独立相关性无法刻画文档间关系；
  3. **神经模型对非相关噪声的脆弱性**：公理分析表明神经模型在面对无关文本拼接时往往违背长度归一化与相关性公理，极易发生分数漂移与注意力分散。

### 5. 实验过程与关键数据 (Experimental Process & Quantitative Findings)
- 作为综述论文，系统汇总对比了 `DPR`、`ANCE`、`RocketQAv2`、`ColBERTv2`、`SPLADEv2`、`Contriever`、`RetroMAE` 等主流模型在 `MS MARCO Passage/Document`、`Natural Questions`、`TriviaQA` 及 `BEIR` 异构零样本基准上的代表性指标（如指出 `BM25` 在 BEIR 多个实体密集子集上击败早期单向量稠密模型，而混合检索与蒸馏轻量双编码器实现了精度与毫秒级延迟的最佳平衡）。

### 6. 主要结论与局限性 (Conclusions & Limitations)
- **主要结论**：轻量级预训练双编码器配合稀疏词汇融合可在极低延迟下提供强健的相关性初筛与重排信号，但单靠检索器无法解决候选集内部的信息冗余与无关片段夹杂问题，必须与下游细粒度上下文精炼机制协同。
- **局限性**：成文聚焦于检索与重排阶段（截止至早期 RAG 集成），未涵盖 2024–2025 年针对生成模型提示压缩与边缘端 SLM 上下文管理的最新算法。

### 7. 与目标课题（QACF-RAG）的契合度判定与应用定位 (Suitability Assessment)
- **契合度判定**：**权威综述与理论背景支撑文献**（评分：**★★★☆☆**）
- **契合与差异分析**：作为赵鑫与文继荣团队发表于 ACM TOIS 2024 的高被引权威综述，非常适合用于夯实论文的学术背景与理论严谨性：① 支撑 RAG 第一阶段稠密检索为何天然会产生“高语义相似但重复冗余的 Top-$k$ 片段”以及“罕见实体词面漂移”；② 从权威综述视角背书我们采用**轻量级稠密嵌入 + 词汇匹配双信号**作为免训练句子打分底座的合理性。
- **论文引用与应用定位（*Applied Sciences*）**：
  - **Introduction & Related Work**：用于引出稠密检索在 RAG 中的基础地位及其两大固有副产物（Top-$k$ 近似重复冗余 + 零样本词面匹配盲区），自然过渡到检索后上下文压缩与冗余过滤的必要性。

---

## 跨文献横向对比矩阵与 QACF-RAG 论文写作映射总表

| 编号 | 方法 / 文献简称 | 发表顶会/顶刊 | 是否免训练 | 压缩/处理粒度 | 自适应动态预算 | 词汇+语义双信号 | 显式跨文档去重 | SLM / 边缘端友好度与瓶颈 | 契合度评级与应用定位 |
| :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: | :--- | :---: |
| **[11]** | **Provence** (Chirkova et al.) | ICLR 2025 | ❌ 需 370k LLM 银标微调 | **句子级**（Token 标注+取整） | ✅ 阈值控制（0~全选） | ❌ 纯交叉编码 | ❌ 单文档独立处理 | 较高（435M DeBERTa，与重排合并近零额外耗时），但缺跨文档去重与桥接 | **★★★★★** 头号句级抽取基线 |
| **[12]** | **CompAct** (Yoon et al.) | EMNLP 2024 | ❌ 需 28.8k GPT-4o 轨迹微调 | **多文档生成摘要级** | ✅ `[COMPLETE]` 早停 | ❌ 纯 7B 生成 | ⚠️ 隐式合成去重 | **极差**（7B Mistral 串行多轮生成，端到端耗时 **41.3s**）；但提供了 **77.5% 模型 $\le 512$ 窗口**关键论据 | **★★★★☆** 生成式对比 & 动机论据 |
| **[13]** | **AttnComp** (Luo et al.) | Findings of EMNLP 2025 | ⚠️ 0.5% 微调（含免训练变体） | **文档级 / 句子级** | ✅ **Top-P 累积注意力截断** | ❌ 纯 LLM 注意力 | ❌ 无冗余惩罚 | 中偏低（需驻留 8B 前 13 层 ~4B 参数跑万词自注意力，4090 耗时 0.91s） | **★★★★★** 动态预算核心启发 & 强基线 |
| **[14]** | **Perception Compressor** (Tang et al.) | Findings of NAACL 2025 | ✅ 免训练 | **Token 级**（含文档重排） | ⚠️ 排名双斜率分配（总比 $\tau$ 固定） | ❌ 困惑度 + 稠密子问题 | ❌ 无跨文档去重 | **差**（需 GPT-3.5 扩写 + 7B 困惑度，耗时 2.2–3.0s，18GB 显存，破坏语法损及 SLM） | **★★★★☆** 免训练 Token 级 SOTA 对比 |
| **[15]** | **CPC** (Liskavets et al.) | AAAI 2025 | ❌ 需 CQR 数据微调 7B LoRA | **句子级**（全语境跨度池化） | ❌ 固定预算 $\tau \cdot L$ | ❌ 纯稠密余弦 | ❌ 贪心 Top-K 无去重 | 速度快（0.15–0.28s）且句法完整，但 7B 双向编码器对边缘端过重 | **★★★★★** 句级优于词级核心实证 & 对比 |
| **[16]** | **Hybrid Fusion (`TM2C2`)** (Bruch et al.) | ACM TOIS 2023 | ✅ 免训练/极少样本 | 分数融合算子 | 支撑下游分差/熵感知 | ✅ **理论极值凸组合** | — | **极佳**（$O(N)$ 算术运算，保持 $[0,1]$ 有界与利普希茨连续，完胜 RRF） | **★★★★★** 双信号融合核心数学公式依据 |
| **[17]** | **DLR / DHR** (Lin & Lin) | ACM TOIS 2023 | ✅ DLR 免训练 / DHR 66M | 词项桶 + 句段向量 | — | ✅ 门控内积 + 稠密 | — | **极佳**（66M DistilBERT 追平 ColBERTv2，证明小模型双信号跨域鲁棒性） | **★★★☆☆** 轻量双信号互补理论支撑 |
| **[18]** | **PARADE** (Li et al.) | ACM TOIS 2023 | ❌ 有监督重排序 / 35M 蒸馏 | 225-token 段落聚合 | 揭示单点 vs 弥散二分规律 | ❌ 纯 PLM 交叉编码 | ❌ 无去重 | 证明单点查询多段聚合引入噪声（违背 LNC1），弥散查询需多段综合 | **★★★★☆** 查询自适应预算的 IR 公理根基 |
| **[19]** | **KeyB / KeyBLD** (Li et al.) | ACM TOIS 2023 | ✅ BM25 免训练 / BinB 微调 | **标点对齐 $\le 63$-token 细粒度块** | ❌ 固定 512 容量 | ✅ 倡导 BM25+神经级联 | ❌ 单文档内选块 | **极佳**（证明标点切块 + 局部筛选 + 原序拼接超越全长稀疏 Transformer） | **★★★★☆** 细粒度分块与保序重构依据 |
| **[20]** | **Dense Retrieval Survey** (Zhao et al.) | ACM TOIS 2024 | 综述（351 篇文献） | 检索全链路综述 | 总结查询自适应路由 | ✅ 论证零样本需词面融合 | 剖析近似重复负例与噪声脆弱性 | 系统总结双编码器 OOD 词面盲区与相似文本聚集特性 | **★★★☆☆** 权威综述背景与痛点背书 |

### 对目标论文（QACF-RAG，*Applied Sciences*）的核心创新凝练建议
通过对 `[11]`–`[20]` 的联合剖析，当前最前沿研究（2024–2025 ICLR/AAAI/ACL/EMNLP）恰好处在一个**清晰可证的研究空白交汇点**上：
1. **粒度定论**：`[11] Provence` 与 `[15] CPC` 已充分证明**句子/细粒度完整语块级抽取**在语法可读性、SLM 抗干扰性及推理速度上全面优于 `[14] Perception Compressor` 等 Token 级剪枝与 `[12] CompAct` 等慢速多轮生成压缩（41.3s）；
2. **核心空白**：即便是最新的自适应抽取器 `[11] Provence`（单文档独立打分、需 370k 银标训练）和 `[13] AttnComp`（需 4B 级 LLM 前 13 层自注意力、Top-P 纯相关性累加），**均未解决多文档检索下普遍存在的“跨文档/跨句语义同质冗余挤占预算”问题**，且压缩器本身依然过重或依赖大规模监督训练；
3. **QACF-RAG 闭环逻辑**：以 `[19] KeyBLD` 的标点对齐细粒度分句与原序重构为基础 $\to$ 采用 `[16] TM2C2` 理论极值有界凸组合融合 `[17]/[20]` 所论证的词汇精确信号与轻量上下文增强语义信号（保留利普希茨连续分差） $\to$ 引入**跨句/跨文档语义冗余惩罚（MMR 边际信息增益）**消除重复片段 $\to$ 结合 `[18] PARADE` 的单点/弥散查询二分规律与 `[13] AttnComp` 的累积分布自适应截断思想，实现**免训练、毫秒级、零幻觉的边缘 SLM-RAG 查询感知自适应上下文精炼**。