已完成对文件夹内第 **[01] 至 [10] 篇文献 PDF 全文**（含首页元数据、摘要、引言、方法架构、数学公式、中后段实验配置、消融数据、局限性及附录关键表格）的逐页精读与深度解析。现按要求逐篇汇报结构化精读报告如下，并在文末附上面向 **QACF-RAG（Applied Sciences 目标论文）** 的十篇文献横向对比矩阵与引用布局指南。

---

# 文献 [01]：LLM-DCP — 基于马尔可夫决策过程与课程学习的动态提示压缩

### 1. 精确文献元数据 (Bibliographic Metadata)
* **精确英文标题 (PDF 正文标题)**: *Dynamic Compressing Prompts for Efficient Inference of Large Language Models*（注：文件名简写为 *Dynamic Prompt Compression for Efficient Inference of Large Language Models*，引用时请以 PDF 首页标题为准）
* **完整作者列表**: Jinwu Hu$^*$, Wei Zhang$^*$, Yufeng Wang, Yu Hu, Bin Xiao (Senior Member, IEEE), Mingkui Tan$^\dagger$ (Senior Member, IEEE), Qing Du$^\dagger$（单位：South China University of Technology, Pazhou Lab, Peng Cheng Laboratory, Hong Kong Polytechnic University, Chongqing University of Posts and Telecommunications）
* **发表刊物 / 年份 / 编号**: 文件名标注目标刊物为 *IEEE Transactions on Knowledge and Data Engineering (IEEE TKDE)*, 2026；当前 PDF 为 IEEE Transactions 双栏排版预印本，页面左侧印有精确标识符：`arXiv:2504.11004v1 [cs.CL] 15 Apr 2025`（共 12 页，代码仓库：`https://github.com/Fhujinwu/DCP`）。

### 2. 文章主题与研究痛点 (Theme & Research Problem)
* **核心领域**: 任务无关（Task-Agnostic）的黑盒大模型离散 Token 级动态提示压缩（Black-Box Prompt Compression）。
* **核心痛点**:
  1. **任务局域性**: 现有任务感知型（Task-Aware）压缩方法（如 LongLLMLingua、RECOMP、TACO-RL）通常针对特定下游任务（如 QA）微调或设计动态问题条件，难以跨任务泛化至摘要等无显式查询场景。
  2. **静态单步评估忽略上下文演化**: 现有任务无关方法（Selective-Context、LLMLingua、LLMLingua-2）多利用单向因果语言模型信息熵或单次分类打分估计 Token 重要性，忽视了提示压缩本质上是一个**序贯决策过程（Sequential Decision-Making Process）**——前序 Token 的删留会动态改变后续上下文语义依赖。
  3. **高昂的黑盒大模型训练依赖**: 许多强化学习或知识蒸馏压缩方法在训练阶段频繁调用昂贵的闭源黑盒大模型（如 GPT-4）生成标注数据或提供在线奖励信号。

### 3. 核心内容与方法架构 (Core Content & Methodology)
提出 **LLM-DCP（Dynamic Compressing Prompts）** 框架，包含四大核心环节：
1. **MDP 序贯建模**: 将冗余 Token 逐步剔除建模为马尔可夫决策过程 $\langle \boldsymbol{S}, \boldsymbol{A}, \mathcal{T}, \mathcal{R}, \boldsymbol{\pi} \rangle$。初始提示转化为 Token 序列 $s_0$；在第 $t$ 步，DCP-Agent 接收当前压缩态 $s_t = \tilde{x}_{t-1} = \{x_i\}_{i=1}^{\tilde{L}_{t-1}}$，对每个保留 Token 输出二元动作 $a_t \in \{0,1\}^{\tilde{L}_{t-1}}$（0 为剔除，1 为保留），经状态转移 $s_{t+1} = \mathcal{M}_{a_t}(s_t)$ 生成更短提示，迭代至最大轨迹步长 $T_{max}$。
2. **Actor-Critic 双向编码架构**: Actor 策略网络 $\pi_\theta$ 与 Critic 价值网络 $V_\phi$ 均采用预训练双向编码器 `xlm-roberta-large` 提取全上下文特征，Actor 顶层接单层线性二分类头，Critic 接双层线性回归头。
3. **免黑盒在线调用的多目标奖励函数**: 综合考量压缩比激励 $1/\rho$、原始与压缩提示之间的关键信息保留度（采用 `BERTScore`）、压缩前后大模型生成分布的 KL 散度，以及防止过压缩/欠压缩的上下界越界惩罚（故意忽略语法流畅度以换取更高压缩比）。
4. **分布对齐代理模型 ($M_s$) 与分层提示压缩课程学习 (HPC)**: 使用 `alpaca-gpt4-data` 指令微调 `Llama-3-8B` 作为分布对齐小模型 $M_s$ 提供 KL 散度监督，免去训练时访问闭源 API；结合近端策略优化（PPO）设计 **HPC（Hierarchical Prompt Compression）** 三阶段由易到难课程学习策略，随阶段推进逐步收紧期望压缩率区间 $[c_s, c_l]$ 并缩减最大步数 $T_{max}$。

### 4. 理论基础与数学模型 (Theory & Mathematical Formulation)
* **提示压缩全局优化目标 (Eq. 1)**:
  $$\min_{\tilde{\boldsymbol{x}}} KL\big(P(\tilde{\boldsymbol{x}}_G | \tilde{\boldsymbol{x}}), P(\boldsymbol{x}_G | \boldsymbol{x})\big) + \rho, \quad \rho = \tilde{L}/L \in [0, 1]$$
* **Actor 双向特征与策略分布 (Eqs. 3, 5, 6)**:
  $$\boldsymbol{h} = f_\theta(\tilde{x}_{t-1}), \quad p(x_i, \theta) = \text{softmax}(W h_i + b)$$
* **多分量奖励函数 (Eq. 4)**:
  $$\mathcal{R}(s_t, a_t) = \alpha \frac{1}{\rho} + \beta D(s_0, s_t) - \gamma KL\big(P(s_{tG}|s_t), P(s_{0G}|s_0)\big) - \mathbb{I}(\rho < c_s)P_s - \mathbb{I}(\rho > c_l)P_l$$
  其中 $D(s_0, s_t)$ 为 `BERTScore`，$P_s=200, P_l=100$。
* **PPO 截断策略目标与 Critic TD 误差 (Eqs. 7, 9)**:
  $$\mathcal{J}(\theta) = \mathbb{E}_{\tau \sim \pi_{\theta_{old}}(\tau)} \Big[\min\big(\delta A^{\pi_{\theta_{old}}}(s_t, a_t), \text{clip}(\delta, 1-\epsilon, 1+\epsilon) A^{\pi_{\theta_{old}}}(s_t, a_t)\big)\Big], \quad \delta_t = G_t - V_\phi(s_t)$$
  其中重要性采样比 $\delta = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{old}}(a_t|s_t)}$，$\epsilon = 0.15$。
* **HPC 课程学习动态边界调度 (Eq. 8)**:
  $$\begin{cases} c_s = 0.6 - \big(P_i + \frac{t}{T_{max}}\big)\psi \\ c_l = 1.0 - \big(P_i + \frac{t}{T_{max}}\big)\psi \end{cases}, \quad \psi = 0.1, \; P_i \in \{1, 2, 3\}$$
* **代理模型分布对齐目标 (Eq. 10)**: $\min_{\theta_{M_s}} \mathbb{E}\left[\frac{1}{N}\sum_{i=1}^N \mathcal{L}(\boldsymbol{x}_i, \boldsymbol{y}_{i,\text{LLM}}; \theta_{M_s})\right]$。

### 5. 实验过程与关键数据 (Experimental Process & Quantitative Findings)
* **实验配置**: 训练硬件为 NVIDIA A800 (80GB)，从 `alpaca-gpt4-data` 采样 2,048 条提示训练 DCP-Agent 4 个 epoch；下游目标黑盒模型为 `GPT-4o-mini-2024-07-18` 与 `GLM-4-Plus`。
* **评测数据集与基线**: 覆盖对话（ShareGPT575）、摘要（Arxiv-March23，500 篇）、数学推理（GSM8K）与上下文学习（BBH 6 个子任务）；对比基线为 `Selective-Context`、`LLMLingua`、`LLMLingua-2-small`、`LLMLingua-2`。
* **核心定量结果**:
  * **ShareGPT (Table I)**: 在 `3.4x` 压缩比（175 tokens）下，BLEU 达 **64.93**（较 LLMLingua-2 的 61.97 提升 +4.8%，较 Selective-Context 38.53 相对提升 +68.5%/文中跨指标对比显著）、Rouge-1 **80.24**、Rouge-2 **65.54**、BS F1 **91.80**，全面第一。
  * **Arxiv-March23 (Table I)**: 在 `12.9x` 高压缩比（855 tokens）下，Rouge-2 达 **15.94**（较 LLMLingua-2 的 14.62 相对提升 **+9.03%**，较 LLMLingua-2-small 的 15.47 相对提升 **+3.04%**），Rouge-L 达 **21.63**，BS F1 达 **75.91**。
  * **GSM8K & BBH (Table II & V)**: GSM8K 1-shot 约束下，压缩比从 LLMLingua-2 的 `5.7x` 提升至 **`6.9x`**（相对提升 +21.1%，343 tokens），EM 从 76.87 升至 **77.03**；在 `GLM-4-Plus` half-shot 下 EM 达 **79.76**（`15.5x`），显著优于 LLMLingua-2（76.19）。BBH 1-shot / half-shot 下 EM 分别达 **83.16 (`3.1x`)** 与 **83.98 (`5.3x`)**。
  * **消融实验 (Tables III, IV)**: GSM8K 1-shot 上，去除 HPC 课程学习导致 EM 降至 76.57、压缩比退化至 `5.5x`（HPC 带来 +25.5% 压缩比增益）；奖励函数中任一权重 $\alpha, \beta, \gamma$ 置零均引发 EM 下降。

### 6. 主要结论与局限性 (Conclusions & Limitations)
* **主要结论**: 将提示压缩建模为 MDP 并引入课程强化学习（HPC），能够自适应动态上下文迭代剔除冗余 Token，在高压缩率（6.9x–15.5x）下优于单步分类器 LLMLingua-2。
* **核心局限性**:
  1. **训练与显存开销极重**: 虽无需在线调 GPT-4，但需在 80GB A800 上全量微调 `Llama-3-8B` 作为奖励代理，并同时维护两个 `xlm-roberta-large`（Actor + Critic）及计算 BERTScore/KL 散度。
  2. **多步串行推理开销**: 测试阶段需多次前向运行 355M 规模的 `xlm-roberta-large`（文中未报告压缩阶段自身延迟，实际延迟高于单次前向的 LLMLingua-2）。
  3. **语法破碎与查询盲区**: 属于**任务无关（Query-Agnostic）**且**故意放弃语法流畅度**的 Token 级剪枝（Fig. 3 显示输出支离破碎）。GPT-4o-mini 等强闭源模型可脑补破碎语法，但 **1.5B–7B 边缘端小语言模型（SLM）对语法断裂高度敏感**（参见文献 [04] 实验验证）；且在 RAG 多文档场景下缺乏查询感知能力，无法定向过滤无关文档块。

### 7. 与目标课题（QACF-RAG）的契合度判定与应用定位 (Suitability Assessment)
* **是否符合本论文需求**: **重要理论与最新前沿对比文献（代表 RL 驱动的任务无关 Token 级动态压缩最新进展）** —— 契合度评级：**★★★☆☆**
* **差异剖析与引用定位**:
  * **核心差异**: LLM-DCP 依赖重度离线 PPO 强化学习训练、采用破坏句法完整性的 Token 级剪枝且无视用户 Query；而我们的 **QACF-RAG** 面向算力受限边缘 SLM，采用**免训练（Training-Free）、保留完整语法结构的句子级（Sentence-Level）抽取、查询感知双重相关性信号与显式冗余惩罚**。
  * **在 *Applied Sciences* 论文中的应用方式**:
    * **Introduction & Related Work**: 作为 2025/2026 最新发表的动态提示压缩代表作引用，指出尽管基于 MDP/RL 的 Token 级方法（Hu et al.）改善了上下文动态依赖建模，但其高昂的训练成本、多步编码延迟以及特意牺牲语法流畅度的 Token 碎裂特性（*disregarding fluency and grammar*），在面对语法鲁棒性较弱的边缘端 SLM 以及需要强查询导向的 RAG 场景时存在结构性局限，从而顺理成章引出 QACF-RAG 的免训练句子级查询感知方案。

---

# 文献 [02]：FIT-RAG — 兼顾事实信息与子文档级 Token 削减的黑盒 RAG

### 1. 精确文献元数据 (Bibliographic Metadata)
* **精确英文标题**: *FIT-RAG: Black-Box RAG with Factual Information and Token Reduction*
* **完整作者列表**: Yuren Mao, Xuemei Dong, Wenyi Xu, Yunjun Gao, Bin Wei (Zhejiang University, China); Ying Zhang (Zhejiang Gongshang University, China)
* **发表刊物 / 年份 / 编号**: 文件名标注为 *ACM Transactions on Information Systems (ACM TOIS)*, 2025；当前 PDF 为 ACM 期刊投稿预印本格式，印有 `arXiv:2403.14374v1 [cs.CL] 21 Mar 2024`（共 24 页；注：正式刊出版本位于 *ACM Trans. Inf. Syst.*, Vol. 43, 2025）。

### 2. 文章主题与研究痛点 (Theme & Research Problem)
* **核心领域**: 面向参数冻结黑盒大模型的检索增强生成（Black-Box RAG）与上下文 Token 削减。
* **核心痛点**:
  1. **忽视事实信息（Ignorance of Factual Information）**: 现有黑盒 RAG（如 REPLUG、AAR）仅利用“拼接文档后 LLM 能否答对”（`LLM_Prefer`）监督检索器；但当 LLM 依靠内部参数记忆答对时，不含任何相关事实的无关文档（如问圣彼得堡艾尔米塔什博物馆却检索出莫斯科博物馆文档，Fig. 1）也会获得正反馈，误导检索器训练。
  2. **严重的 Token 浪费（Waste of Tokens）**: 一方面对 LLM 自身已掌握的问题盲目执行检索；另一方面直接拼接全部检索文档引入大量无关冗余内容，降低推理效率并干扰生成。

### 3. 核心内容与方法架构 (Core Content & Methodology)
**FIT-RAG** 包含五大协同组件（Fig. 2 & Alg. 1）：
1. **基于相似度的初检器 (Similarity-based Retriever)**: 基于 `Contriever` 从语料库检索 Top-100 候选文档 $\mathcal{D}_r$。
2. **双标签文档评分器 (Bi-label Document Scorer $\mathcal{S}$)**: 将 `T5-Base` 解码器替换为二分类头并用 LoRA 微调，同时预测文档是否包含标准答案（`Has_Answer`, $y_1$）以及是否有助于目标 LLM 答对（`LLM_Prefer`, $y_2$）。针对 $\{1,1\}/\{0,0\}$ 样本量远超 $\{1,0\}/\{0,1\}$ 逾 10 倍的类别失衡问题，提出**基于超梯度下降（Hypergradient Descent）的数据失衡感知双标签学习算法**。
3. **双维自知识识别器 (Bi-faceted Self-Knowledge Recognizer $\mathcal{K}$)**: 从两个维度判断 LLM 是否具备自知识以跳过检索（`No_Retrieve`）：（a）长尾/过时知识代理得分 $S_{ltod}(q)$（Top-100 文档中 `Has_Answer` 分数超阈值的比例）；（b）近邻自知识得分 $S_{nn}(q)$（T5 嵌入空间中欧氏距离最近的 $k$ 个训练集问题无需检索即可答对的比例）。若无需检索，则采用 GenRead 风格提示激发内部知识。
4. **子文档级 Token 削减器 (Sub-document-level Token Reducer $\mathcal{T}$)**: 若需检索，先按 `Has_Answer + LLM_Prefer` 等权之和重排选出 Top-10 文档；再用**窗口大小为 3 句、步长为 1 句的滑动窗口**切分子文档，每篇文档保留双标签总分最高的一个代表性三句窗口；最后按总分降序排列，结合一个 4 层 MLP **合格增强检测器（Eligible Augmentation Detector）** 执行贪心搜索（Alg. 3），从 1 个子文档起逐个累加，一旦 MLP 判定足以支撑正确回答（$s_i == 1$）立即早停输出。
5. **结构化提示构造 (Prompt Construction)**: 设计三段式指令（参考下文、充分理解题意、给出答案并解释原因）。

### 4. 理论基础与数学模型 (Theory & Mathematical Formulation)
* **数据失衡加权双标签损失 (Eqs. 1–3)**:
  $$L(\theta, D) = \frac{1}{|D|} \sum_{(x,y)\in D} \big[f(w)\cdot l(h(x,\theta), y)\big], \quad f(w) = w\delta_{y_1, y_2} + (1-w)(1-\delta_{y_1, y_2})$$
  其中 $\delta_{y_1,y_2}$ 为 Kronecker delta 函数，$l(\cdot)$ 为二元交叉熵之和。
* **双层优化与超梯度更新规则 (Eqs. 8–11)**:
  $$d_{mat} = \eta \nabla_\theta L_v^{mat}(\theta_k, D_v^{mat}) \cdot \big(\nabla_\theta L_t(\theta_{k-1}, D_t^{mat}) - \nabla_\theta L_t(\theta_{k-1}, D_t^{mis})\big)$$
  $$d_{mis} = \eta \nabla_\theta L_v^{mis}(\theta_k, D_v^{mis}) \cdot \big(\nabla_\theta L_t(\theta_{k-1}, D_t^{mat}) - \nabla_\theta L_t(\theta_{k-1}, D_t^{mis})\big)$$
  $$w_k = w_{k-1} - \alpha \frac{d_{mat} + d_{mis}}{2}$$
* **双维自知识门控准则 (Eqs. 12–14)**:
  $$S_{ltod}(q) = \frac{1}{|D_r(q)|}\sum_{x \in D_r(q)} \mathbb{1}_{[h_{ans}(x,\theta) > \delta_{ltod}]}(x), \quad S_{nn}(q) = \frac{1}{|D_n(q)|}\sum_{x \in D_n(q)} \mathbb{1}_{[l_x = \text{correct\_w/o\_retrieve}]}(x)$$
  $$\mathcal{K}(q) = \begin{cases} \text{No\_Retrieve}, & \text{if } S_{ltod}(q) > s_l \text{ and } S_{nn}(q) > s_n \\ \text{Retrieve}, & \text{otherwise} \end{cases}$$

### 5. 实验过程与关键数据 (Experimental Process & Quantitative Findings)
* **实验设置**: 检索库为 Wikipedia 2018，测试集为 TriviaQA (TQA)、Natural Questions (NQ)、PopQA；黑盒生成模型为 `Llama2-13B-Chat`（单卡 A100 40G）；基线包括无检索 `Llama2-13B-Chat`、`ChatGPT` 以及 `GenRead`、`REFEED`、`AAR`。
* **核心定量结果 (Table 1)**:
  * **全面超越基线且省一半 Token**:
    * **TriviaQA**: 准确率 **75.2%**，平均输入 **816 tokens**（对比无检索 Llama2 60.9% 提升 **+14.3%**，超越 ChatGPT 69.5% 达 +5.7%；对比 AAR 69.8%/1689 tokens 与 REFEED 71.7%/1793 tokens，准确率高出 3.5%–5.4% 且节省 **51.7%–54.5%** Token）。
    * **NQ**: 准确率 **54.0%**，平均输入 **1,059 tokens**（较无检索提升 **+19.9%**，优于 REFEED 50.5%/1766 tokens 与 AAR 47.9%/1683 tokens）。
    * **PopQA**: 准确率 **54.4%**，平均输入 **883 tokens**（较无检索提升 **+27.5%**，大幅领先 AAR 46.8%/1540 tokens）。
  * **模块消融 (Secs. 5.3–5.6)**: 双标签评分器较纯 Contriever 提升 0.4%–2.5% 准确率；子文档级 Token 削减器单独在 TQA、NQ、PopQA 上分别削减 **49%、37%、49%** 的输入 Token 而不损准确率；当输入文档数从 10 增至 20 时准确率反而因冗余信息混入而下降（Fig. 13）。

### 6. 主要结论与局限性 (Conclusions & Limitations)
* **主要结论**: 同时结合事实匹配（`Has_Answer`）与模型偏好（`LLM_Prefer`），并通过三句滑动窗口与贪心早停检测器做子文档筛选，可显著提升黑盒 RAG 准确率并削减约 50% 输入 Token。
* **核心局限性**:
  1. **强监督与特定模型耦合训练成本极高**: 必须针对特定目标 LLM（Llama2-13B-Chat）在海量问答对及子文档 skyline 组合上逐条推理打标，训练 LoRA-T5 双标签分类器、维护训练集 KNN 索引库并训练 MLP 检测器，无法免训练即插即用迁移至新领域或新边缘 SLM。
  2. **粗粒度窗口与跨文档冗余盲区**: 每篇文档硬性绑定为 3 句滑动窗口且仅取 1 个窗口代表整篇文档（若同一文档首尾各有一条多跳证据则丢失）；贪心累加子文档时仅看单子文档得分特征，**完全未建模不同检索文档之间的跨文档语义重复/冗余**！

### 7. 与目标课题（QACF-RAG）的契合度判定与应用定位 (Suitability Assessment)
* **是否符合本论文需求**: **核心直接契合（支撑“双重评分信号 + 细粒度句子/子文档选择 + 动态早停预算”思想的重要参考与对比文献）** —— 契合度评级：**★★★★★**
* **差异剖析与引用定位**:
  * **启发与差异**: FIT-RAG 证明了（1）单一检索相似度或单一偏好信号不足，双信号融合更鲁棒；（2）保持句子完整性的子文档/句子级裁剪优于破坏句法的碎片化裁剪；（3）根据证据充分性动态决定保留数量（Greedy Search 早停）可省去近半 Token；且其 Fig. 13 直接实证了冗余文档增加会导致生成退化。但 FIT-RAG 依赖昂贵的目标模型打标微调、缺少跨文档冗余抑制且绑定 3 句定长块。我们的 **QACF-RAG** 以**免训练方式结合词汇重叠与稠密语义双重查询感知信号**，并在单句粒度引入**显式跨句冗余惩罚（MMR 式去重）与查询感知自适应预算控制**，专为轻量化边缘 SLM 打造。
  * **在 *Applied Sciences* 论文中的应用方式**:
    * **Introduction / Related Work**: 作为黑盒 RAG Token 削减的代表性权威期刊文献（ACM TOIS 2025）重点评述。
    * **Methodology 动机支撑**: 引用其双准则评分与动态子文档早停机制佐证细粒度自适应上下文构建的合理性，并对比凸显 QACF-RAG 免训练、单句精细粒度及跨文档去重的设计优势。

---

# 文献 [03]：TeaRAG — 融合知识关联图 PPR 过滤与过程感知 DPO 的高 Token 效率智能体 RAG

### 1. 精确文献元数据 (Bibliographic Metadata)
* **精确英文标题**: *TeaRAG: A Token-Efficient Agentic Retrieval-Augmented Generation Framework*
* **完整作者列表**: Chao Zhang, Yuhao Wang, Derong Xu, Haoxin Zhang, Yuanjie Lyu, Yuhao Chen, Shuochen Liu, Tong Xu$^*$, Xiangyu Zhao$^*$, Yan Gao, Yao Hu, Enhong Chen（单位：University of Science and Technology of China, City University of Hong Kong, Xiaohongshu Inc.）
* **发表刊物 / 年份 / 编号**: *ACM Transactions on Information Systems (ACM Trans. Inf. Syst.)*, Vol. 1, No. 1, Publication date: January 2026, 34 pages, DOI: `https://doi.org/10.1145/3818621`, `arXiv:2511.05385v2 [cs.IR]`（代码：`https://github.com/Applied-Machine-Learning-Lab/TeaRAG`）。

### 2. 文章主题与研究痛点 (Theme & Research Problem)
* **核心领域**: 高 Token 效率的多轮自主智能体检索增强生成（Token-Efficient Agentic RAG）与图增强上下文过滤。
* **核心痛点**:
  1. **过度思考与冗余检索导致严重 Token 膨胀**: 现有基于结果奖励 RL 训练的 Agentic RAG（如 Search-R1、R1-Searcher）只优化最终准确率，导致即使在占测试集 44% 的简单单跳问题上也执行多轮冗余检索与冗长思考（Overthinking）。
  2. **文本块信息密度低 vs. 纯三元组缺乏上下文**: 传统语义分块检索（Chunk Retrieval）混入大量无关背景噪声，而纯知识图谱三元组检索丢失语境且未在大规模维基百科全量图谱上验证，直接拼接二者又会加剧噪声与长度负担。
  3. **在线 RL 训练低效昂贵**: PPO/GRPO 需多机协同与持续在线检索请求，或依赖昂贵的 GPT-4o 标注中间过程奖励。

### 3. 核心内容与方法架构 (Core Content & Methodology)
**TeaRAG** 从“单次检索内容高密度化”与“多步推理路径精简化”双向压缩 Token（Fig. 3 & Fig. 5）：
1. **大规模离线知识图谱构建**: 用 `Qwen2.5-14B-Instruct` 对英文维基百科（2,101 万个文本块）抽取实体与关系，构建含 **5,106 万实体、1.309 亿三元组** 的大规模知识图谱（耗费约 389 A100-80G GPU 小时）。
2. **混合检索与知识关联图（KAG）+ 个性化 PageRank（PPR）过滤**:
   * 每步推理识别锚点实体 $\rightarrow$ 生成子查询 $q_i$ $\rightarrow$ 并行执行文本块语义检索（E5-base-V2 + BGE-reranker-v2 保留 $k_d=5$ 块）与两阶段图三元组检索（保留 $k_t=10$ 条三元组）。
   * 构建包含四类节点（子查询、文本块、三元组、实体）和两类无向边（权重为 1 的结构**共现边 Co-occurrence Edge**，以及基于检索分数的**相关性边 Relevance Edge**）的异构图 **KAG**。
   * 以子查询节点（偏置 1.0）和识别出的关键实体节点（偏置 0.5）作为个性化向量 $p$，运行 $N=200$ 轮 **PPR**，选出得分最高的 $k_f=5$ 个内容节点（利用块与三元组的共现置信度滤除噪声块，并用高密度三元组替代冗长文本块）。
3. **两阶段精简推理训练（SFT + IP-DPO）**:
   * **Stage 1 (SFT)**: 基于 MuSiQue 与 `Qwen2.5-72B-Instruct` 合成 7,357 条规范化推理链，对 `<Reference>` 检索内容区间施加 Loss Mask 进行监督微调。
   * **Stage 2 (IP-DPO)**: 提出**迭代过程感知直接偏好优化**。在 10,000 条单跳/多跳样本上每题采样 $R=8$ 条路径，融合结果 F1 奖励、格式奖励与**过程奖励**（实体-子查询精确覆盖一致性 `CEM` + 基于重排器匹配黄金证据的子查询/上下文/摘要三维过程记忆向量，**除以推理总步数 $k$ 进行步数惩罚归一化**），构造正负偏好对执行 3 轮迭代 `DPO + SFT` 联合优化。

### 4. 理论基础与数学模型 (Theory & Mathematical Formulation)
* **KAG 相关性边权重定义 (Eqs. 1–2)**:
  $$w(n_d, n_{q_i}) = \text{sigmoid}(\text{sim}_{\mathcal{R}}(d, q_i)), \quad w(n_e, n_{q_i}) = \max\big(\text{sigmoid}(\text{sim}_{\mathcal{R}}(e, q_i)) - \tau, 0\big)$$
* **个性化 PageRank 迭代过滤 (Eq. 3)**:
  $$\pi = \alpha W \pi + (1 - \alpha)p, \quad \alpha = 0.5$$
* **过程证据匹配记忆向量与步数惩罚奖励 (Eqs. 9–13)**:
  $$m_t^q = \max_{i=1}^k \text{sim}_\theta(g_t, q_i), \quad m_t^c = \max_{i=1}^k \max_{context \in \mathcal{C}_{q_i}} \text{sim}_\theta(g_t, context), \quad m_t^s = \max_{i=1}^k \text{sim}_\theta(g_t, s_i)$$
  $$r_q(\mathcal{P}_k) = \frac{\sum \mathcal{M}^q}{k}, \; r_c(\mathcal{P}_k) = \frac{\sum \mathcal{M}^c}{k}, \; r_s(\mathcal{P}_k) = \frac{\sum \mathcal{M}^s}{k}$$
  $$r_{process}(\mathcal{P}_k) = 0.1 r_{\text{consistency}}(\mathcal{P}_k) + 0.3 r_q(\mathcal{P}_k) + 0.3 r_c(\mathcal{P}_k) + 0.3 r_s(\mathcal{P}_k)$$
  （单跳问题直接令 $r_{outcome} \leftarrow r_{outcome}/k$，激励一步完成检索作答。）
* **IP-DPO 混合训练损失 (Eq. 17)**: $\mathcal{L}_{ALL} = \eta \mathcal{L}_{SFT} + \mathcal{L}_{DPO}$（防止多轮迭代偏好偏移）。

### 5. 实验过程与关键数据 (Experimental Process & Quantitative Findings)
* **实验设置**: 6 大 QA 基准——单跳（NQ、PopQA）与多跳（HotpotQA、2WikiMultiHopQA、MuSiQue、Bamboogle）；骨干模型为 `Llama3-8B-Instruct` 与 `Qwen2.5-14B-Instruct`（8×A100 80G LoRA 训练）；对比 Zero-shot、RAG、Rerank、`RECOMP_abs`、`MixPR-RAG`、`IRCoT`、`SelfRAG`、`R1-Searcher`、`Search-R1 (+R)`。
* **核心定量结果 (Table 7, Figs. 6–7, Table 12)**:
  * **精度与 Token 双优**:
    * `TeaRAG-8B` 六数据集平均 **EM 45.12 / F1 54.45**（显著超越最强基线 `Search-R1-base-7B+R` 的 43.37 EM / 52.33 F1，平均 EM 相对提升约 **4%**，更是大幅高于单轮 `RECOMP_abs` 的 24.14 EM），同时将总输出推理路径 Token 从 2,281 降至 **884**（**削减 61%**！单次检索内容 Token 从 811 降至 **618**，削减 **23.80%**；一步推理完成率高达 **73.18%**）。
    * `TeaRAG-14B` 平均 **EM 47.41 / F1 57.11**（超越 `Search-R1-base-14B+R` 的 46.47 EM），总输出 Token 从 2,295 降至 **938**（**削减 59%**）。
  * **延迟与图计算效率 (Table 12)**: 在 2Wiki 开发集（12,576 题）上，`TeaRAG-8B (Parallel)` 总耗时仅 **820s**，比 `Search-R1-base-7B+R`（2,243s）**快 2.74 倍**；其中 **KAG 构建 + PPR 过滤每步平均仅需 1 ms**（总计 22s）！

### 6. 主要结论与局限性 (Conclusions & Limitations)
* **主要结论**: 利用共现异构图 PPR 将冗长块替换为高密度三元组，配合步数归一化的过程感知 DPO，可显著压缩 Agentic RAG 的检索上下文与推理轮数。
* **核心局限性**:
  1. **重资产离线基建与多模型训练依赖**: 离线构建全库 KG 需 **389 A100 GPU 小时** 及 13.1 GB 额外图索引内存；训练阶段依赖 `Qwen2.5-72B` 合成 SFT 数据、人工标注的多跳黄金证据段计算过程奖励，以及 8×A100 多轮迭代采样训练（约 11–12.5 小时）。
  2. **不适用于零训练/轻量边缘单轮 RAG**: 当端侧无法承担百亿三元组索引维护与 LLM 本身的参数微调（SFT+DPO）时，无法直接部署。

### 7. 与目标课题（QACF-RAG）的契合度判定与应用定位 (Suitability Assessment)
* **是否符合本论文需求**: **重要理论与模块参考 / 前沿边界对比文献（代表 2026 Agentic/Graph RAG 方向的 Token 效率最新工作）** —— 契合度评级：**★★★★☆**
* **差异剖析与引用定位**:
  * **启发与差异**: TeaRAG 揭示了两个极具价值的洞见：（1）**提升检索上下文的信息密度（Information Density）**比单纯堆砌原始 Chunk 更能帮助 8B 级模型准确推理；（2）**根据查询复杂度（单跳 vs 多跳）自适应控制信息获取预算**至关重要；且图算法（如 PPR）在 CPU/内存上仅需毫秒级开销。但 TeaRAG 走的是“重离线 KG 抽取 + Agentic SFT/IP-DPO 微调生成模型”路线，而 **QACF-RAG** 走的是**“零知识图谱构建开销、零模型微调开销”的后检索即时句子级双重评分压缩与动态预算路由**路线。
  * **在 *Applied Sciences* 论文中的应用方式**:
    * **Introduction & Related Work**: 作为 2026 ACM TOIS 最新发表的 Token-Efficient RAG 标杆文献引用，区分“Agentic/Graph 训练型 Token 压缩（TeaRAG）”与“轻量化端侧免训练后检索上下文压缩（QACF-RAG）”两条技术路线，论证在不允许微调骨干 SLM 和构建重型图谱的边缘场景下 QACF-RAG 的不可替代性。

---

# 文献 [04]：SelfCP — 利用冻结大模型自身压缩超限提示的软提示方法

### 1. 精确文献元数据 (Bibliographic Metadata)
* **精确英文标题**: *SelfCP: Compressing Over-Limit Prompt via the Frozen Large Language Model Itself*
* **完整作者列表**: Jun Gao, Ziqiang Cao$^*$, Wenjie Li（单位：Institute of Artificial Intelligence, Soochow University, Suzhou, China；Hong Kong Polytechnic University）
* **发表刊物 / 年份 / 编号**: 文件名标注刊物为 *Information Processing & Management (IPM)*, 2024；当前 PDF 为 Elsevier 投稿预印本版式，印有 `arXiv:2405.17052v2 [cs.CL] 18 Jun 2024`（共 16 页，正文编号 Page 1 of 15；代码：`https://github.com/jungao1106/SelfCP`）。

### 2. 文章主题与研究痛点 (Theme & Research Problem)
* **核心领域**: 面向超窗口限制提示的白盒软提示/记忆向量压缩（Soft Prompt / Memory Token Compression）。
* **核心痛点**: 指出现有提示压缩面临**“训练成本、推理延迟、生成质量”不可能三角**：
  1. 离散 Token 剪枝方法（如 Selective-Context、LLMLingua）存在压缩器与目标模型之间的分布外（OoD）鸿沟，**离散残缺 Token 极易使 7B 规模的开源模型产生困惑（Confused）**。
  2. 现有软提示压缩方法（AutoCompressor、ICAE、Gist）要么需要从头或全量微调大模型，要么递归串行压缩导致吞吐率极低（AutoCompressor），要么无差别把所有提示全部压成软向量而浪费了模型原本允许的上下文窗口并加剧生成难度（ICAE）。

### 3. 核心内容与方法架构 (Core Content & Methodology)
提出 **SelfCP（Self-Compressor）**，让**同一个参数冻结的目标 LLM 同时充当压缩器与生成器**：
1. **极轻量可学习组件（仅 17M 参数，占 7B 模型的 0.24%）**: 仅引入一个可学习的特殊记忆标签嵌入 `[M]`（置于待压缩片段末尾吸收语义：$I_C = Q \oplus S_c \oplus [M]\times k$）和一个**单层线性投影连接器 $W_p$**，将压缩器顶层在 `[M]` 位置输出的隐状态 $H^m$ 映射为生成器可读的稠密记忆 Token $\tilde{H}^m$。
2. **仅压缩超限部分的多元位置策略**: 充分利用允许窗口 $L$（实验中设 $L=512$），保留重要片段 $S_u$ 原文不压，仅将超出限制的次要片段 $S_c$ 压缩为 $1/12$ 长度的记忆 Token：
   * **Former Compression**: 压前半段，记忆 Token 置于未压缩后半段之前（适用于中文法律起诉书等首部背景次要场景）。
   * **Latter Compression**: 压后半段，记忆 Token 置于未压缩前半段之后（适用于新闻摘要等导语重要场景）。
   * **Concatenated Compression**: 当总长 $N > 2L$ 时，将超限部分切分为 $\lceil N/L - 1 \rceil$ 个互不重叠片段**并行独立压缩**后水平拼接。
3. **面向 ICL 的记忆示例库 (MDB)**: 离线独立压缩各少样本示例并缓存其记忆 Token，以首个记忆 Token 的余弦相似度检索最优示例直接复用，免去在线重复压缩。

### 4. 理论基础与数学模型 (Theory & Mathematical Formulation)
* **自压缩隐状态提取与线性连接投影 (Eqs. 1–2)**:
  $$I_C = Q \oplus S_c \oplus \mathcal{M}, \quad \_, H^m = \text{Compressor}(I_C), \quad \tilde{H}^m = W_p \cdot H^m$$
* **冻结骨干下的连接器监督语言建模目标 (Eq. 3)**:
  $$\text{loss} = \text{maximize}_{\Theta} \prod_{i=0}^{|Y|} \mathcal{P}(y_i \mid I_G \oplus y_{<i}), \quad \Theta \in \{W_p, [M]\}, \quad I_G = Q \oplus \tilde{H}^m \oplus S_u$$
* **MDB 示例检索打分 (Eq. 4)** 与 **并行压缩步数复杂度**:
  $$score_i = \text{cosine}(q, k_i), \qquad \text{Steps} = \left\lceil \frac{N - L}{L \times k_{\text{batch}}} \right\rceil$$

### 5. 实验过程与关键数据 (Experimental Process & Quantitative Findings)
* **实验设置**: 基于 `Vicuna-7b`（英文）与 `BlueLM-7b`（中文）两个 7B 骨干，窗口上限 $L=512$，默认压缩比 **`12x`**（512 tokens $\rightarrow$ 43 memory tokens）；在 42k 混合数据（XSUM、CICERO、SUPER-NI）上用 8×A5000 (24GB) 训练连接器；评测域内（XSUM、CICERO）、域外（DUC 2007 查询聚焦摘要、CLCV 中文刑事判决生成）及 ICL（XSUM、ARXIV、CoLA）；对比 `AutoCompressor`、`ICAE`、`LLMLingua` 及截断/LoRA 基线。
* **核心定量结果**:
  * **域内与域外生成 (Tables 2–3)**: XSUM 上 `Vicuna-7b + SelfCP` 取得 **30.5 R-1 / 22.7 R-L**（远超 512 截断的 19.9 R-1 及 +LoRA 的 25.4 R-1，逼近 `Vicuna-1k+LoRA` 的 31.2）；域外 DUC 上达 **33.6 R-1**（超越 LLMLingua 32.5、AutoCompressor 31.7、ICAE 30.6）；中文 CLCV 上 `BlueLM-7b + SelfCP` 达 **36.6 R-1 / 27.2 R-L**（超越 LLMLingua 35.1）。
  * **极具启示的 7B 模型 ICL 崩溃现象 (Tables 4–5)**: 在 `Vicuna-7b` 和 `BlueLM-7b` 的少样本 ICL 实验（XSUM 与 ARXIV）中，**`LLMLingua` 过滤后的离散 Token 提示全面劣于 0-shot 不给示例的基线**（例如 Vicuna XSUM 5-shot LLMLingua 仅 **18.6 R-1** < 0-shot **19.9 R-1**，而 SelfCP† 达 **30.0 R-1**）！作者明确指出：ChatGPT-3.5 理解残缺离散 Token 的能力强，但 **7B 规模模型容易被无意义的破碎离散 Token 严重误导**！
  * **显存与吞吐效率 (Table 7, Fig. 6)**: 24GB 显存下原始 `Vicuna-7b` 最多支持 4-shot 即 OOM，而 `SelfCP` 可扩展至 **64-shot** 且整体耗时（1.6 GPUHours / 22,437 TFLOPs）低于 `Vicuna-1k`（1.9 GPUHours / 31,664 TFLOPs）。

### 6. 主要结论与局限性 (Conclusions & Limitations)
* **主要结论**: 冻结 LLM 配合 17M 线性连接器可将超限部分 12 倍压缩为软记忆向量，兼顾吞吐率与生成质量。
* **核心局限性**:
  1. **强白盒嵌入层注入绑定**: 必须侵入目标 LLM 的底层 Embedding 输入接口注入连续向量 $\tilde{H}^m$，**无法兼容标准文本接口的推理引擎（如 Ollama、llama.cpp、vLLM 标准 OpenAI API 或多模型异构路由）**；且更换任意一款 SLM 都必须重新在 42k 数据集和多卡 GPU 上训练专属连接器 $W_p$。
  2. **缺乏细粒度相关性筛选与去重**: 按固定位置（前半或后半）一刀切压缩，无法针对 RAG 多篇无序检索文档中的散落关键证据做动态抽取与冗余剔除；压缩比超过 `12x`（到 `16x`）时性能陡降（Fig. 5）。

### 7. 与目标课题（QACF-RAG）的契合度判定与应用定位 (Suitability Assessment)
* **是否符合本论文需求**: **重要背景与边界对比文献（软提示压缩代表作 + 证明“7B 级小模型无法容忍 Token 级破碎文本”的关键实验佐证）** —— 契合度评级：**★★★☆☆**
* **差异剖析与引用定位**:
  * **关键价值**: SelfCP 在两处为我们提供了极佳论据：（1）作为软提示（Soft Prompt）流派代表，对比说明软提示虽紧凑但破坏了跨模型文本通用性且需针对每个骨干单独微调投影层；（2）**其 Section 4.5.2 & 4.5.3 的实验直接证明了 LLMLingua 等 Token 级删除产生的破碎离散词串会让 7B 规模小模型产生严重理解混乱甚至不如 0-shot**！这为我们 **QACF-RAG 面向小语言模型（SLM）坚持采用“保持语法完整性的句子级抽取压缩（Sentence-Level Extractive Compression）”** 提供了强有力的第三方文献背书！
  * **在 *Applied Sciences* 论文中的应用方式**: 在 **Introduction** 和 **Related Work (Soft vs. Hard Prompt Compression)** 中引用，一方面划清与白盒软提示微调方法的界限，另一方面引用其在 7B 模型上的实证发现来论证 SLM-RAG 必须保护自然语言句法连贯性。

---

# 文献 [05]：FINCH — 免微调提示引导的大模型逐层自适应 KV Cache 压缩

### 1. 精确文献元数据 (Bibliographic Metadata)
* **精确英文标题**: *FINCH: Prompt-guided Key-Value Cache Compression for Large Language Models*
* **完整作者列表**: Giulio Corallo (SAP Labs, France; EURECOM, France), Paolo Papotti (EURECOM, France)
* **发表刊物 / 年份 / 编号**: 文件名标注刊物为 *Transactions of the Association for Computational Linguistics (TACL)*, 2024；当前 PDF 为 TACL 版式预印本，印有 `arXiv:2408.00167v2 [cs.AI] 13 Aug 2024`（共 16 页；注：正式发表于 *TACL*, Vol. 12, 2024）。

### 2. 文章主题与研究痛点 (Theme & Research Problem)
* **核心领域**: 免训练白盒推理期提示引导键值缓存压缩（Prompt-Guided Prefill KV Cache Compression）。
* **核心痛点**: 长文本与 RAG 场景受限于预训练上下文窗口上限 $n_{max}$ 以及随序列长度线性/二次膨胀的 GPU KV Cache 显存瓶颈；而现有压缩方案要么需要重训练/微调，要么需要调用外部独立压缩模型（如 LongLLMLingua 中的外部 SLM），增加系统复杂度。

### 3. 核心内容与方法架构 (Core Content & Methodology)
提出即插即用、零训练的 **FINCH** 预填充（Prefill）阶段分块流式 KV 压缩机制（Figs. 1–3）：
1. **分块流式预填充 (Document Segmentation)**: 给定目标缓存预算大小 $k$，将超长文档切分为长度 $m \le n_{max} - k$ 的文档块（Chunk）。每步 Prefill 将 `[上一步保留的缓存 KV (c) + 当前文档块 (m) + 用户查询提示 (n^{que})]` 拼入模型前向计算。
2. **提示引导的逐层 Top-$r$ 注意力筛选**: 在 Transformer 每一层 $l$，将多头自注意力矩阵沿注意力头求和，截取**用户 Prompt Token（Query）对文档块与历史缓存 Token（Key）的交叉注意力子矩阵**（不同层允许保留各自关注的不同语法或高层语义位置）。
3. **因果位置偏置消除归一化 (Positional Bias Normalization)**: 由于因果下三角掩码机制，序列靠前的 Token 天然拥有非零注意力累积优势；FINCH 按每列非零注意力计数进行缩放校准，再沿 Prompt 维度求和选出 Top-$r$ 位置（$r$ 随迭代步动态增长并最终收敛于预算 $k$）。
4. **缓存紧致化与 RoPE 旋转重定位**: 丢弃未选中位置的 KV 向量，并仿照 Attention Sinks 重新计算保留向量的旋转位置编码（RoPE）相对位置，最终仅以长度为 $k$ 的浓缩缓存 $(\tilde{\mathbf{K}}, \tilde{\mathbf{V}})$ 进入解码生成阶段。

### 4. 理论基础与数学模型 (Theory & Mathematical Formulation)
* **KV 压缩形式化目标 (Eq. 1)**: $\min_{\tilde{\mathbf{K}}, \tilde{\mathbf{V}} \in \mathbb{R}^{k \times d}} f(\tilde{\mathbf{y}}, \mathbf{y})$，压缩倍率 $\sigma = \frac{n^{\text{cont}}}{k}$。
* **多头聚合与 Prompt 引导子矩阵提取**:
  $$A_{ij}^{(l)\text{sum}} = \sum_{h=1}^H A_{hij}^{(l)}, \qquad A_{i,j}^{(l)\text{cont}} = A_{m+i, j}^{(l)\text{sum}}, \; \forall i \in \{1,\dots,n^{\text{que}}\}, \; j \in \{1,\dots,m+c\}$$
* **消除因果位置偏置的注意力归一化与动态 Top-$r$ 更新规则**:
  $$A^{(l)\text{norm}} = A^{(l)\text{cont}} \cdot \left(\frac{\text{count}(A^{(l)\text{cont}} \neq 0)}{m + c}\right), \qquad A_i^{(l)\text{agg}} = \sum_{p=1}^{n^{\text{que}}} A_{p,i}^{(l)\text{norm}}$$
  $$\mathbf{t} = \text{top-r}\big(A^{(l)\text{agg}}, r_{it+1}\big), \qquad r_{it+1} = \frac{m_{it+1}}{\sigma} + c_{it}$$
* **计算复杂度对比 (Tables 1–2)**: Prefill 单层复杂度由 $O(n^2 d)$ 降至 $O(mcd + m^2 d)$（共 $O(n/m)$ 次串行步）；解码阶段初始缓存由 $n$ 降至 $n/\sigma$。

### 5. 实验过程与关键数据 (Experimental Process & Quantitative Findings)
* **实验设置**: 骨干模型为 4-bit NF4 量化的 **`Llama 2 7B-chat`** 与 **`Mistral 7B-Instruct-v0.2`**（典型 7B 级小模型设置！）；评测基准涵盖 SQuAD v2、Lost-in-the-Middle（20 篇文档，$n=4096, \sigma=4$）与 LongBench（16 个长文本子任务，目标缓存预算 $k \in \{512, 1000, 2000\}$，压缩比跨度 **`2.16x` 至 `93.17x`**）；对比基线为 `Vanilla`、`Truncate`、`LongLLMLingua`（配 `phi-2` 压缩器）及 `RAG`（`all-mpnet-base-v2` 切块检索）。
* **核心定量结果**:
  * **SQuAD v2 & Lost-in-the-Middle (Table 3, Fig. 4)**: `2.35x` 压缩下保持无损生成质量，`3.76x` 下保留 90% 准确率且在无答案（NoAns）子集上反超 Vanilla（因滤除了误导噪声）；在 Lost-in-the-Middle 上较 Vanilla 最高提升 **+13.3 个绝对百分点**（Idx 0: 38.0% vs 24.7%；Idx 9 中间位置: 38.2% vs 28.2%），首尾最大位置落差从 15.3 点缩小至 9.8 点。
  * **LongBench 全面超越 LongLLMLingua (Tables 4–5)**: 在 Mistral 7B 上 6 类任务中有 5 类击败 LongLLMLingua（例如 $k=512$ 时单文档 QA F1 **24.97 vs 14.05**，多文档 QA **19.49 vs 12.29**），在 Llama 2 7B 上 4/6 类胜出，并在 15/18 组实验中反超不压缩的 Vanilla 全文输入！
  * **显存节省 (Table 6)**: 在 $n=4096$ 4-bit Llama 2 7B（模型权重 4.33 GB）上，初始 KV Cache 显存从 Vanilla 的 **4.52 GB** 降至 **2.38 GB ($\sigma=2$)**、**1.30 GB ($\sigma=4$)** 与 **0.60 GB ($\sigma=8$)**。

### 6. 主要结论与局限性 (Conclusions & Limitations)
* **主要结论**: 免训练地利用模型内部 Prompt-to-Context 自注意力权重逐层筛选 KV 对，可在 7B 量化模型上实现最高 93x 压缩并缓解“迷失在中间”现象。
* **核心局限性**:
  1. **深度侵入底层推理引擎的白盒约束**: 必须逐层拦截并修改 Transformer 内部自注意力矩阵、KV Cache 张量结构以及逐位置动态重算 RoPE 旋转角度，**无法作为解耦的文本级前处理模块用于黑盒 API 或高度优化的闭源/标准算子库（如 FlashAttention 标准内核无法直接吐出完整 $A^{(l)}$ 注意力矩阵而不退化显存/速度！）**。
  2. **仍需对全部文档执行完整 LLM Prefill**: FINCH 并未减少进入 7B 模型前向计算的原始文档量（甚至需按小块 $m$ 串行多次调用 7B 模型，当 $m=64$ 时延迟高达十余秒，Fig. 8），且其论文第 8 节明确承认“每个块固定选取相同比例的 KV 状态，未跳过完全无关的块”是未来待解缺陷！

### 7. 与目标课题（QACF-RAG）的契合度判定与应用定位 (Suitability Assessment)
* **是否符合本论文需求**: **重要架构对比文献（免训练白盒 KV Cache 压缩的顶刊代表作）** —— 契合度评级：**★★★☆☆**
* **差异剖析与引用定位**:
  * **核心对比价值**: FINCH 与 QACF-RAG 同属**免训练（Training-Free）、查询引导（Prompt/Query-Guided）且面向 7B 及以下量化模型显存/效率瓶颈**的工作，但二者处于完全正交的系统层级：FINCH 是**模型内部白盒 KV Cache 逐层淘汰**（仍需用生成模型逐块 Prefill 全部检索噪声，且与 FlashAttention 等不输出显式注意力矩阵的加速内核冲突），而 **QACF-RAG** 是**模型前解耦的文本级句子筛选与动态预算压缩**，在进入 SLM Prefill **之前**就彻底切掉无关与冗余文本，无需改动推理框架底层算子，甚至在理论上可与 KV 压缩正交叠加。
  * **在 *Applied Sciences* 论文中的应用方式**: 在 **Related Work (KV Cache & White-Box Compression vs. Post-Retrieval Textual Compression)** 中重点评述对比，同时引用其 Fig. 6 消融结论（*Prompt-guided conditioning significantly outperforms document-only self-attention*）强化我们“查询感知（Query-Aware）”设计的理论依据。

---

# 文献 [06]：LLMLingua-2 — 基于数据蒸馏与双向编码器分类的高效忠实任务无关提示压缩

### 1. 精确文献元数据 (Bibliographic Metadata)
* **精确英文标题**: *LLMLingua-2: Data Distillation for Efficient and Faithful Task-Agnostic Prompt Compression*
* **完整作者列表**: Zhuoshi Pan$^{1\dagger}$, Qianhui Wu$^{2\ddagger}$, Huiqiang Jiang$^2$, Menglin Xia$^2$, Xufang Luo$^2$, Jue Zhang$^2$, Qingwei Lin$^2$, Victor Rühle$^2$, Yuqing Yang$^2$, Chin-Yew Lin$^2$, H. Vicky Zhao$^1$, Lili Qiu$^2$, Dongmei Zhang$^2$（单位：$^1$Tsinghua University, $^2$Microsoft Corporation）
* **发表刊物 / 年份 / 编号**: *Findings of the Association for Computational Linguistics: ACL 2024*, pages 963–981, August 11–16, 2024（代码：`https://aka.ms/LLMLingua-2`）。

### 2. 文章主题与研究痛点 (Theme & Research Problem)
* **核心领域**: 任务无关（Task-Agnostic）的快速轻量级抽取式 Token 分类提示压缩。
* **核心痛点**: 剖析了第一代基于 7B 因果语言模型信息熵/困惑度的压缩方法（Selective-Context、LLMLingua）的两大根本缺陷：
  1. **目标错位**: 经验性的信息熵指标与下游提示压缩的真实信息保留目标并不一致。
  2. **单向注意力盲区与高推理延迟**: 因果语言模型（如 LLaMA-2-7B）仅能看到前向单侧上下文，无法利用完整双向上下文判断某个词是否可删，且 7B 压缩器本身占用 16GB+ 显存、推理较慢。

### 3. 核心内容与方法架构 (Core Content & Methodology)
**LLMLingua-2** 将提示压缩重构为**基于双向 Transformer 编码器的单次前向二分类问题**（Fig. 1）：
1. **分块无定比约束的 GPT-4 数据蒸馏**: 将 MeetingBank 会议记录切分为 $\le 512$ tokens 的完整句结尾文本块（共 41,746 块），设计包含 5 条严苛抽取约束（仅允许删词，严禁改词、调序、缩写或添词，且不设固定压缩率上限以适应信息密度差异）的指令提示 `GPT-4-32k` 生成浓缩文本。
2. **模糊滑窗词对齐标注与双重质量控制**: 设计双向滑动窗口 + SpaCy 词形还原匹配算法（Alg. 1），将浓缩文本映射回原文本词级的 `{True, False}` 标签；提出**变异率（Variation Rate, VR）**剔除最高 5% 幻觉样本，提出**对齐间隙（Alignment Gap, AG）**剔除最高 10% 低质对齐样本。
3. **轻量双向编码器压缩器**: 采用 `xlm-roberta-large`（355M，`LLMLingua-2`）和 `multilingual-BERT`（110M，`LLMLingua-2-small`）单次前向预测每个词的保留概率 $p_{\text{preserve}}$（多子词取均值以保持词完整性），按目标压缩率 $\tau$ 直接截取 Top-$\tilde{N}$ 高概率词按原序拼接。此外在附录 K 与 L 探讨了结合 LongLLMLingua 粗粒度文档打分（`LLMLingua-2+`）与样本级动态压缩率（`DCR`）。

### 4. 理论基础与数学模型 (Theory & Mathematical Formulation)
* **蒸馏数据质量控制指标 (Eqs. 1–4)**:
  $$VR = \frac{1}{|\mathbb{S}_{comp}|} \sum_{w \in \mathbb{S}_{comp}} \mathbb{I}(w \notin \mathbb{S}_{ori}), \quad MR = \frac{1}{|\mathbb{S}_{ori}|} \sum_{w \in \mathbb{S}_{ori}} \mathbb{I}(l(w) = True)$$
  $$HR = \frac{1}{|\mathbb{S}_{ori}|} \sum_{w \in \mathbb{S}_{comp}} \mathbb{I}(w \in \mathbb{S}_{ori}), \quad AG = HR - MR$$
* **双向 Token 分类压缩模型与交叉熵训练目标 (Eqs. 5–7)**:
  $$\boldsymbol{h} = f_\theta(\boldsymbol{x}), \quad p(x_i, \Theta) = \text{softmax}(W h_i + b) \in \mathbb{R}^2$$
  $$\mathcal{L}(\Theta) = \frac{1}{N}\sum_{i=1}^N \text{CrossEntropy}\big(y_i, p(x_i, \Theta)\big)$$
  推理期保留原序 Top-$\tilde{N} = \tau N$ 词构成压缩提示 $\tilde{\boldsymbol{x}}$。

### 5. 实验过程与关键数据 (Experimental Process & Quantitative Findings)
* **实验设置**: 评测域内 MeetingBank（QA 与摘要）及域外 LongBench、ZeroSCROLLS、GSM8K、BBH、NaturalQuestions（20 文档）；目标生成模型为 `GPT-3.5-Turbo-0613` 与 **`Mistral-7B-v0.1`**；对比 `Selective-Context`、`LLMLingua` 及任务感知方法（SBERT、OpenAI、LongLLMLingua）。
* **核心定量结果**:
  * **域内与开源 7B 模型增益显著 (Tables 1 & 4)**: MeetingBank 上（`3.1x` 压缩），QA EM 达 **86.92**（远超 LLMLingua 的 67.52 与 Selective-Context 的 66.28，逼近原文 87.75）；以 **`Mistral-7B`** 为目标模型时（Table 4），MeetingBank QA 从原文 66.95 跃升至 **76.22 (+9.27 EM)**，LongBench 单文档 QA 在 `7.4x` 压缩下从原文 24.5 升至 **26.8**！
  * **极低延迟与极小显存开销 (Table 5 & App. I, V100-32G)**: 压缩器自身耗时仅 **0.4s–0.5s**（比 LLMLingua 的 1.5s–2.9s **快 3x–6x**，比 Selective-Context 的 15.5s **快逾 30 倍**），带来 **1.6x–2.9x** 端到端加速；峰值显存仅 **2.1 GB**（对比 LLMLingua 16.6 GB、Selective-Context 26.5 GB，**显存降低 8 倍**！）。
  * **在 RAG / 多文档 QA 上的致命短板暴露 (Tables 2 & 11)**: 由于 LLMLingua-2 **完全是问题无关（Question-Agnostic）的**，在 LongBench `2,000-token`（5x）约束下平均分 **39.1** 显著落后于问题感知的 `LongLLMLingua`（**48.0**，差距达 8.9 分！）；尤其在 **NaturalQuestions 20 篇检索文档 RAG 基准（Table 11, 4x 压缩）** 上，纯 `LLMLingua-2` 准确率暴跌至 **46.2%**（远低于原文 75.7% 和 LongLLMLingua 75.5%），直到外挂 LongLLMLingua 的查询感知粗粒度文档预算分配（`LLMLingua-2+`）后才恢复至 **71.9%**！

### 6. 主要结论与局限性 (Conclusions & Limitations)
* **主要结论**: 基于 GPT-4 蒸馏训练的 110M–355M 双向编码器分类器大幅降低了提示压缩延迟与显存占用（2.1 GB），在通用任务无关压缩上表现优异。
* **核心局限性**:
  1. **严重的查询盲区（Query-Agnostic Blindness）**: 对所有检索文档等比例删词，在包含大量干扰文档的 RAG 场景中保留了无关文档的骨干词却删掉了黄金证据文档的关键细节（Table 11 铁证）。
  2. **Token 级删词破坏句法连贯性**: 压缩结果是电报式断续词串（如 `"Item 15, City Manager Recommendation adopt three resolutions. Join Victory Pace program..."`，Fig. 1），对更小规模边缘 SLM（如 1.5B/3B）存在理解退化风险。
  3. **无跨文档去重机制且需昂贵 GPT-4 离线蒸馏建库**: 训练需调用 `GPT-4-32k` 压缩 4.17 万个块并在 V100 上训练 16–23 小时。

### 7. 与目标课题（QACF-RAG）的契合度判定与应用定位 (Suitability Assessment)
* **是否符合本论文需求**: **核心必选实验对比基线（SOTA 轻量级任务无关提示压缩基线）** —— 契合度评级：**★★★★★**
* **差异剖析与引用定位**:
  * **为什么是最佳基线之一**: `LLMLingua-2` / `LLMLingua-2-small`（110M–355M，仅占 2.1 GB 显存，开源权重可直接调用）完美契合边缘端低显存预算！在我们的实验设计中，将其作为核心基线可以直接验证两个核心科学假设：（1）在多文档 RAG 噪声环境下，**缺乏查询感知与跨句冗余过滤的任务无关压缩（LLMLingua-2）为何会严重丢分**（正如其自身 Table 11 所示）；（2）在边缘 SLM（如 Qwen2.5-1.5B/3B、Llama-3.2-3B）上，**保留句法结构的句子级压缩（QACF-RAG）相比电报式 Token 删减（LLMLingua-2）的准确性与免训练优势**。
  * **在 *Applied Sciences* 论文中的应用方式**: **Introduction、Related Work、Experimental Baselines（核心必跑基线！）** 全方位重点引用与对比，并引用其 Appendix L（样本级动态压缩率 DCR 优于固定压缩率 FR +4.5 分，Table 12）作为我们设计“自适应预算控制”的佐证。

---

# 文献 [07]：LongLLMLingua — 基于对比困惑度、文档重排与动态预算的长上下文提示压缩

### 1. 精确文献元数据 (Bibliographic Metadata)
* **精确英文标题**: *LongLLMLingua: Accelerating and Enhancing LLMs in Long Context Scenarios via Prompt Compression*
* **完整作者列表**: Huiqiang Jiang, Qianhui Wu, Xufang Luo, Dongsheng Li, Chin-Yew Lin, Yuqing Yang, Lili Qiu（单位：Microsoft Corporation）
* **发表刊物 / 年份 / 编号**: *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pages 1658–1677, August 11–16, 2024（代码：`https://aka.ms/LLMLingua`）。

### 2. 文章主题与研究痛点 (Theme & Research Problem)
* **核心领域**: 面向长上下文与多文档 RAG 场景的**问题感知（Question-Aware）**由粗到细提示压缩。
* **核心痛点**: 长上下文 RAG 面临三大挑战：（1）API 与推理延迟成本高昂；（2）检索引入的大量无关/冗余文档稀释关键信息密度并干扰生成；（3）大模型存在严重的**位置偏置（Position Bias / "Lost in the Middle"）**；而早期压缩方法（Selective-Context、LLMLingua）在压缩时完全不看用户问题 $\mathbf{x}^{\text{que}}$，导致在多文档 QA 中表现甚至不如 Zero-Shot。

### 3. 核心内容与方法架构 (Core Content & Methodology)
**LongLLMLingua** 在 LLMLingua 基础上专门面向长文本/RAG 提出了四大核心模块（Fig. 2）：
1. **问题感知粗粒度文档评估 ($r_k$)**: 不计算噪声极大的 $p(\mathbf{x}_k^{\text{doc}} | \mathbf{x}^{\text{que}})$，而是反过来利用小语言模型（`LLaMA-2-7B-Chat`）计算**给定候选文档 $\mathbf{x}_k^{\text{doc}}$ 条件下生成“问题 + 约束声明（`We can get the answer to this question in the given documents`）”的条件对数似然均值 $r_k$**，筛除低分无关文档。
2. **缓解“迷失在中间”的文档重排 (Document Reordering)**: 按照粗粒度重要性得分 $r_k$ 降序重排保留的 $K'$ 篇文档，将最相关文档置于提示词最前端。
3. **基于对比困惑度（Contrastive Perplexity）的细粒度压缩与线性动态预算分配**:
   * **对比困惑度 $s_i$**: 度量引入问题 $\mathbf{x}^{\text{que}}$ 前后每个上下文 Token $x_i$ 的困惑度下降量（数学上等价于条件点互信息 PMI），精准突显与问题强相关的实体与线索词。
   * **自适应细粒度动态预算 ($\tau_k^{\text{doc}}$)**: 依据粗粒度文档排名 $I(r_k)$ 通过线性调度器为高排名文档分配更高 Token 保留率，低排名文档分配更苛刻压缩率。
4. **压缩后子序列恢复 (Post-Compression Subsequence Recovery)**: 针对 Token 级删减常把专有名词/年份截断（如 `"Wilhelm Conrad Röntgen"` 压成 `"Wilhelmrad"`，`"2019"` 压成 `"209"` 导致 LLM 照抄出错，Figs. 4, 6, 7）的顽疾，设计基于原提示、压缩提示与生成回复三者最长公共子串/最短包含子序列映射的后处理恢复算法（Alg. 1）。

### 4. 理论基础与数学模型 (Theory & Mathematical Formulation)
* **带文档置换的全局压缩目标 (Eq. 1)**: $\min_{\tilde{\mathbf{x}}} D_\phi(\mathbf{y}, \tilde{\mathbf{y}}) + \lambda \|\tilde{\mathbf{x}}\|_0$。
* **粗粒度文档关联得分 (Eq. 2)**:
  $$r_k = -\frac{1}{N_c} \sum_{i=1}^{N_c} \log p\big(x_i^{\text{que,restrict}} \mid \mathbf{x}_k^{\text{doc}}\big), \quad k \in \{1, 2, \dots, K\}$$
* **细粒度对比困惑度及贝叶斯/互信息等价推导 (Eqs. 3, 6–8)**:
  $$s_i = \text{perplexity}(x_i \mid x_{<i}) - \text{perplexity}(x_i \mid x^{\text{que}}, x_{<i}) = q(x_i)\log\frac{p(x_i \mid x^{\text{que}}, x_{<i})}{p(x_i \mid x_{<i})} \propto p(\mathbf{x}^{\text{que}} \mid x_i, x_{<i})$$
* **文档排名驱动的线性动态压缩预算调度 (Eq. 5)**:
  $$\tau_k^{\text{doc}} = \max\left(\min\left(\left(1 - \frac{2I(r_k)}{K'}\right)\delta\tau + \tau^{\text{doc}}, \; 1\right), \; 0\right)$$

### 5. 实验过程与关键数据 (Experimental Process & Quantitative Findings)
* **实验设置**: 压缩器使用 **`LLaMA-2-7B-Chat`**（消融中测试 `GPT2-dolly`），目标生成模型为 `GPT-3.5-Turbo-0613/16k` 与 `LongChat-13B-16k`（单卡 V100-32G 测速）；评测 NaturalQuestions Multi-doc QA（20 文档，答案分别位于第 1/5/10/15/20 位）、LongBench、ZeroSCROLLS、MuSiQue、LooGLE（平均 24k–30k tokens）；对比 5 种检索法（BM25、Gzip、SBERT、OpenAI Embedding）与 2 种压缩法（Selective-Context、LLMLingua）。
* **核心定量结果**:
  * **NQ 多文档 RAG 性能暴涨 (Table 1)**: 在 `4x` 压缩（2,946 $\rightarrow$ 748 tokens）下，GPT-3.5 配合重排达 **75.5%** 准确率；答案位于第 10 位时从原文 54.1% 提升至 **71.2% (+17.1 个绝对百分点，文中摘要最高达 +21.4% 提升)**，而无视问题的 `LLMLingua` 仅为 **23.5%–27.0%**！端到端延迟加速 **2.0x**（4.1s $\rightarrow$ 2.1s）。
  * **LongBench / MuSiQue / LooGLE 全面领先 (Tables 2, 7, 8)**: LongBench 2,000-token（`6x`）约束下平均分 **48.3** 超越不压缩原文 **44.0**，端到端加速 **2.6x**（15.6s $\rightarrow$ 6.1s）；MuSiQue（`2.3x`）F1 从原文 45.8 提升至 **51.2 (+5.4)**；LooGLE（`10x` 压缩，30,546 $\rightarrow$ 3,121 tokens）平均分从 22.6 升至 **32.1**，API 成本降低 **94.0%**。
  * **详尽消融 (Tables 3, 4, 7)**: 去掉粗粒度问题感知导致 NQ 暴跌逾 30 分（77.2 $\rightarrow$ 42.1）；去掉细粒度对比困惑度、动态预算、文档重排或子序列恢复均导致全线退化。

### 6. 主要结论与局限性 (Conclusions & Limitations)
* **主要结论**: 问题感知的粗细两级评估、文档重排与非均匀动态预算分配能同时提升 RAG 准确率并大幅降低长上下文开销。
* **核心局限性（对边缘 SLM-RAG 极其关键！）**:
  1. **压缩器本身就是一个 7B 大模型且需双重前向推理（本末倒置）**: 默认采用 `LLaMA-2-7B-Chat` 作为压缩器，且计算对比困惑度 $s_i$ 需对文档运行**无问题条件与有问题条件两次前向推理**（作者在 Limitation 中自承计算开销是 LLMLingua 的 **2 倍**；文献 [10] Table 2 实测其压缩阶段消耗高达 **46.39 TFLOPs**，是 8B 阅读器直接读原文 13.04 TFLOPs 的 **3.5 倍**！）。当我们的下游生成器本身就是 1.5B–7B 的边缘端 SLM 时，用 7B 模型做双倍前向压缩完全得不偿失！
  2. **Token 级剪枝破坏实体与句法**: 即便加了启发式 Subsequence Recovery 补丁，当实体导致推理判断错误（如文献 [10] Table 20 Case 3 删掉了关键实体 `"Romania"` 导致误答 `"China"`）时，后处理字符串替换根本无力回天。
  3. **缺乏跨文档内容级冗余过滤**: 多篇高相关性检索文档往往重复陈述同一事实，按排名给高分文档分配高预算会保留大量重复信息。

### 7. 与目标课题（QACF-RAG）的契合度判定与应用定位 (Suitability Assessment)
* **是否符合本论文需求**: **核心直接契合 & 头号标杆对比基线（Query-Aware 压缩领域的经典奠基文献）** —— 契合度评级：**★★★★★**
* **差异剖析与引用定位**:
  * **核心传承与超越点**: LongLLMLingua 的“粗细联动动态预算分配”和“相关性重排防迷失”极具借鉴价值；但它在 **SLM-RAG** 场景存在三大痛点：**（1）压缩算力倒挂（46.39 TFLOPs 7B 双前向压缩器 > SLM 阅读器本身）；（2）Token 级截断损坏专有名词与边缘 SLM 句法理解；（3）无视跨文档冗余克隆内容**。我们的 **QACF-RAG** 正是针对这三大痛点，以极轻量双信号句子级评分 + 显式跨句冗余惩罚 + 查询自适应预算控制，在毫秒级开销下为 SLM 提供完整、无冗余、高密度的压缩上下文！
  * **在 *Applied Sciences* 论文中的应用方式**: **Introduction、Related Work、Methodology（动态预算与重排理论呼应）、Experimental Baselines（核心必比问题感知基线！）** 全程核心对标。

---

# 文献 [08]：LLMLingua — 基于预算控制器与迭代困惑度的由粗到细提示压缩奠基作

### 1. 精确文献元数据 (Bibliographic Metadata)
* **精确英文标题**: *LLMLingua: Compressing Prompts for Accelerated Inference of Large Language Models*
* **完整作者列表**: Huiqiang Jiang, Qianhui Wu, Chin-Yew Lin, Yuqing Yang, Lili Qiu（单位：Microsoft Corporation）
* **发表刊物 / 年份 / 编号**: *Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing (EMNLP 2023)*, pages 13358–13376, December 6–10, 2023（代码：`https://aka.ms/LLMLingua`）。

### 2. 文章主题与研究痛点 (Theme & Research Problem)
* **核心领域**: 面向黑盒 API 大模型（如 GPT-3.5、Claude）的由粗到细困惑度提示压缩（Coarse-to-Fine Perplexity-based Prompt Compression）。
* **核心痛点**: 针对早期信息熵剪枝方法 `Selective-Context` 的三大不足：（1）对指令、示例和问题一视同仁进行高比例 Token 丢弃会破坏关键指令与问题语义；（2）一次性独立计算各 Token 自信息违背了删词后上下文条件概率动态变化的依赖关系；（3）小压缩模型与目标黑盒大模型之间存在输出分布偏移。

### 3. 核心内容与方法架构 (Core Content & Methodology)
确立了影响深远的 **LLMLingua** 三模块框架（Fig. 1）：
1. **预算控制器 (Budget Controller)**: 区分提示组件敏感度——为指令（$\tau_{\text{ins}}=0.85$）与问题（$\tau_{\text{que}}=0.90$）预设高保留预算，将主要压缩压力分配给冗余度高的少样本示例集 $\mathbf{x}^{\text{dems}}$；先用小模型 $M_s$（`Alpaca-7B` 或 `GPT2-Alpaca`）按示例级平均困惑度降序保留总长不超过 $k \cdot \tau_{\text{dems}} L_{\text{dems}}$（$k=2$）的高信息量完整示例，再将结余预算 $\Delta\tau$ 回补给指令与问题。
2. **迭代式 Token 级提示压缩 (ITPC)**: 将粗筛后的文本切分为长度 100 tokens 的片段序列 $\{s_1, \dots, s_m\}$；从前向后逐段推理，**将前序片段已压缩的结果 $\tilde{\mathbf{s}}_{<j}$ 拼入条件上下文**计算当前段各 Token 的条件困惑度，保留高于分位数阈值 $\gamma_j$ 的高困惑度（高信息增益）Token。
3. **指令微调分布对齐 (Distribution Alignment)**: 使用目标大模型生成的 `(instruction, response)` 数据（Alpaca 数据集）对预训练小模型 $M_s$ 进行监督微调，缩小与黑盒大模型的分布差距。

### 4. 理论基础与数学模型 (Theory & Mathematical Formulation)
* **KL 散度最小化目标 (Eq. 1)**: $\min_{\tilde{\mathbf{x}}, \tau} \text{KL}\big(P(\tilde{\mathbf{x}}_G \mid \tilde{\mathbf{x}}), P(\mathbf{x}_G \mid \mathbf{x})\big)$。
* **异构组件预算分配公式 (Eqs. 2–3)**:
  $$\tau_{\text{dems}} = \frac{\tau L - (\tau_{\text{ins}}L_{\text{ins}} + \tau_{\text{que}}L_{\text{que}})}{L_{\text{dems}}}, \qquad \Delta\tau = \frac{k \cdot \tau_{\text{dems}} L_{\text{dems}} - \tilde{L}_{\mathcal{D}}}{L_{\text{ins}} + L_{\text{que}}}$$
* **分段条件概率近似与阈值截断 (Eqs. 5–7)**:
  $$p(\tilde{\mathbf{s}}_j) \approx \prod_{i=1}^{L_{s,j} + \sum_{k=1}^{j-1}\tilde{L}_{s,k}} p(s_{j,i} \mid s_{j,<i}, \tilde{\mathbf{s}}_{<j}), \qquad \tilde{\mathbf{s}}_j = \{s_{j,i} \mid \text{PPL}(s_{j,i}) > \gamma_j\}$$
* **系统总计算开销模型 (Eq. 9)**:
  $$c = \left(L + \frac{kL}{\tau} + \frac{L}{\tau}\right)\cdot c_{\text{small}} + \frac{L}{\tau}\cdot c_{\text{LLMs}}$$
  （**注：该公式极具理论剖析价值！** 文中之所以算出 `5x` 压缩能省 4 倍算力，是因为假设 $c_{\text{small}} / c_{\text{LLMs}} = \text{7B} / \text{175B} = 1/25$！一旦在我们的 **SLM-RAG** 场景中 $c_{\text{LLMs}}$ 也是 3B–7B 模型，$c_{\text{small}} \approx c_{\text{LLMs}}$，代入 Eq. (9) 立得 $c > 1.6 L c_{\text{SLM}} > L c_{\text{SLM}}$——即用 7B 小模型压缩反而比不压缩直接跑 SLM 更慢更耗算力！！）

### 5. 实验过程与关键数据 (Experimental Process & Quantitative Findings)
* **实验设置**: 评测 GSM8K（复杂多步 CoT，2,366 tokens）、BBH（3-shot CoT，774 tokens）、ShareGPT（575 对话）、Arxiv-March23（500 论文）；目标模型为 `GPT-3.5-Turbo-0301` 与 `Claude-v1.3`；压缩器为 `Alpaca-7B` 与 `GPT2-Alpaca`；对比 `Selective-Context`、`GPT4-Generation`（10 种压缩提示词）、随机句子选择。
* **核心定量结果**:
  * **高倍率 CoT 压缩表现惊艳 (Table 2)**: GSM8K 上 `5x` 压缩（446 tokens）取得 **79.08 EM**（略超 Full-shot 78.85，远超 Selective-Context 53.98）；在极端 **`20x` 压缩**（quarter-shot, 117 tokens）下仍保持 **77.33 EM**（仅降 1.52 点，领先 Selective-Context 的 44.20 达 **+33.13 点**！）。BBH 1-shot（`3x`）达 **70.11 EM**（超 Full-shot 70.07）。
  * **对话与摘要及端到端加速 (Tables 1 & 6)**: Arxiv-March23 在 `9x` 压缩下 BS F1 达 **89.03**；GSM8K 在 V100+API 设置下实现 **1.7x (`2x` 压缩) $\rightarrow$ 3.3x (`5x` 压缩) $\rightarrow$ 5.7x (`10x` 压缩)** 端到端加速。

### 6. 主要结论与局限性 (Conclusions & Limitations)
* **主要结论**: 基于信息论高困惑度词保留与分段迭代评估，可面向 175B 级闭源大模型实现最高 20x 压缩。
* **核心局限性**:
  1. **问题无关导致 RAG 检索噪声下彻底失效**: 高困惑度恰恰偏爱保留生僻无关噪声词（在文献 [07] NQ 多文档 QA 中从 75.7% 跌至 25.5%）。
  2. **Eq. (9) 揭示的 SLM 算力倒挂悖论**: 依赖因果 LM 分段串行自回归推理，当下游阅读器为边缘端 SLM 时，压缩开销抵消甚至超出阅读收益。
  3. **严重破坏可读性与小模型理解力**: 生成类似 `"Afterelling these boxes there 36030lters ese00 of three"`（p.3 Fig. 1）的乱码式拼贴词，附录脚注 9 甚至指出**连 GPT-3.5-Turbo 都无法重构恢复其压缩文本，只有 GPT-4 具备该涌现恢复能力**——直接证明了边缘端 SLM 绝不能使用此类激进 Token 剪枝！

### 7. 与目标课题（QACF-RAG）的契合度判定与应用定位 (Suitability Assessment)
* **是否符合本论文需求**: **核心理论参照与经典基线文献（提示压缩开山代表作 + Eq. (9) 算力倒挂数学证明来源）** —— 契合度评级：**★★★★☆**
* **差异剖析与引用定位**:
  * **独特学术妙用**: 除了作为经典基线引用外，LLMLingua 的 **公式 (9) 及其附录脚注 9（连 GPT-3.5 都难以还原破碎压缩文本，仅 GPT-4 能恢复）** 是我们在 **Introduction 和 Methodology** 中论证**“为什么面向 175B 闭源云端大模型设计的 PPL Token 压缩范式在面向 1.5B–7B 边缘 SLM-RAG 时会发生‘算力倒挂’与‘语义崩溃’双重失效”**的绝佳数学与实证武器！

---

# 文献 [09]：RECOMP — 面向检索增强语言模型的抽取/生成双范式压缩与选择性增强

### 1. 精确文献元数据 (Bibliographic Metadata)
* **精确英文标题**: *RECOMP: Improving Retrieval-Augmented LMs with Compression and Selective Augmentation*
* **完整作者列表**: Fangyuan Xu$^1$, Weijia Shi$^2$, Eunsol Choi$^1$（单位：$^1$Department of Computer Science, The University of Texas at Austin; $^2$University of Washington）
* **发表刊物 / 年份 / 编号**: *Published as a conference paper at ICLR 2024*（The Twelfth International Conference on Learning Representations, 2024，共 25 页；代码：`https://github.com/carriex/recomp`）。

### 2. 文章主题与研究痛点 (Theme & Research Problem)
* **核心领域**: 面向黑盒检索增强语言模型（RALM）的后检索查询聚焦压缩（Retrieve-Compress-Prepend）与选择性增强（Selective Augmentation）。
* **核心痛点**: 直接将检索出的多篇长文档（数百词）拼接进上下文存在三大弊端：（1）编码大量 Token 导致推理成本激增；（2）长上下文存在“迷失在中间”现象；（3）当检索文档与查询无关或无额外增益时，强行拼接反而干扰模型导致性能下降。

### 3. 核心内容与方法架构 (Core Content & Methodology)
提出在检索与拼接之间插入轻量级查询感知压缩器 $c_\theta$，并设计了两种利用下游目标 LM 端任务信号训练的压缩器：
1. **抽取式压缩器 (`RECOMP-Extr`, 110M 参数)**:
   * 以 `contriever` / `contriever-ms-marco` 初始化双塔编码器 $\text{enc}_\theta$，将检索出的 Top-5 文档切分为单句（每句前置维基百科页面标题以消除指代歧义 Decontextualization），分别编码输入查询 $\mathbf{x}$ 与候选句 $\mathbf{s}_i$ 的 `[CLS]` 向量并通过内积计算相关性，选取 Top-$N$ 句（单跳 QA 固定取 1 句，HotpotQA 固定取 2 句）拼接。
   * **端任务对比学习训练 (Fig. 2 & Fig. 6)**: 将单句拼入目标 LM $M$ 测量端任务收益 $\text{Score}(M, \mathbf{y}_i, [\mathbf{s}_j; \mathbf{x}_i])$（语言建模用对数似然，QA 用 Exact Match），选最高收益句为正样本 $\mathbf{p}_i$，从 Contriever 得分最高但端任务收益显著低于 $\mathbf{p}_i$ 的句子中挖掘最多 5 个困难负样本 $\mathcal{N}_i$ 进行 InfoNCE 对比学习微调。
2. **生成式压缩器 (`RECOMP-Abst`, 775M 参数)**:
   * 以 `T5-large` 初始化编码-解码模型 $\text{encdec}_\theta$。采用**带 Critic 过滤的符号知识蒸馏（Fig. 3 & Fig. 7）**：提示教师大模型 `gpt-3.5-turbo` 针对查询和 Top-5 文档生成查询聚焦摘要 $\mathbf{s}_j$，用目标 LM $M$ 比较“拼接摘要后的端任务得分 $v_s$”与“不检索直接回答得分 $v_d$”——**若拼接摘要反而降低性能（$v_s < v_d$），则将训练目标设为空字符串 $\emptyset$**，从而赋予压缩器**选择性增强（Selective Augmentation）**能力！

### 4. 理论基础与数学模型 (Theory & Mathematical Formulation)
* **端任务效用评分函数**:
  $$\text{Score}(M, \mathbf{y}_i, [\mathbf{s}_j; \mathbf{x}_i]) = \log p_M(\mathbf{y}_i \mid [\mathbf{s}_j; \mathbf{x}_i]) \quad (\text{或 QA Exact Match})$$
* **抽取式双塔 InfoNCE 对比损失 (Sec. 3.1)**:
  $$\mathcal{L}_{\text{extr}} = -\log \frac{e^{\text{sim}(\mathbf{x}_i, \mathbf{p}_i)}}{e^{\text{sim}(\mathbf{x}_i, \mathbf{p}_i)} + \sum_{\mathbf{n}_j \in \mathcal{N}_i} e^{\text{sim}(\mathbf{x}_i, \mathbf{n}_j)}}, \quad \text{sim}(\mathbf{x}, \mathbf{s}) = \langle \text{enc}_\theta(\mathbf{x}), \text{enc}_\theta(\mathbf{s}) \rangle$$
* **生成式选择性增强蒸馏标签构造准则 (Fig. 7)**:
  $$\mathbf{s}_{\text{target}} = \begin{cases} \emptyset, & \text{if } \text{Score}(M, \mathbf{y}_i, [\mathbf{s}_i; \mathbf{x}_i]) < \text{Score}(M, \mathbf{y}_i, [\mathbf{x}_i]) \\ \mathbf{s}_i, & \text{otherwise} \end{cases}$$

### 5. 实验过程与关键数据 (Experimental Process & Quantitative Findings)
* **实验设置**: 语言建模在 WikiText-103（基于 `GPT-2` 117M 训练，迁移评测 `GPT2-XL` 1.5B 与 `GPT-J` 6B）；开放域 QA 在 NQ、TriviaQA、HotpotQA（基于 `Flan-UL2` 20B 训练，迁移评测 `LLaMA-13B`）；对比不压缩 Top-1/Top-5 文档（660–684 tokens）、词袋 BoW、命名实体 NE、BM25、DPR、Contriever、原生 T5-large、GPT-3.5 摘要及 Oracle 上界。
* **核心定量结果**:
  * **高压缩率与推理加速 (Tables 1, 2, 6)**:
    * **NQ (`Flan-UL2` 20B)**: Top-5 原文 660 tokens 取得 39.39 EM / 48.28 F1；`RECOMP-Abst` 仅用 **36 tokens（压缩率 5.5%）** 取得 **37.04 EM / 45.47 F1**；`RECOMP-Extr` 用 **37 tokens（5.6%）** 取得 **36.57 EM / 44.22 F1**（显著优于原生 Contriever 选句的 30.06 EM 和词级 NE 的 23.60 EM）。
    * **HotpotQA 多跳推理反转**: 在需要跨文档多跳整合的 HotpotQA 上，**抽取式 `RECOMP-Extr`（30.40 EM / 40.14 F1）反超生成式 `RECOMP-Abst`（28.20 EM / 37.91 F1）**！人工忠实度评估（Table 4）揭示 `RECOMP-Abst` 在 HotpotQA 上存在 **33% 的不忠实幻觉率**，真正既忠实又全面的摘要仅占 40%！
    * **速度对比 (Table 6, A40 GPU)**: NQ 开发集上，`RECOMP-Extr` 压缩耗时仅 **113s**（总耗时 4,993s vs 原文 10,584s，**端到端吞吐提升 2.12x**），而自回归生成的 `RECOMP-Abst` 压缩耗时高达 **871s**（慢 7.7 倍）！
    * **致命缺陷数据支撑**: （1）抽取式 `Oracle` 上界（NQ **60.22 EM**，TQA **79.29 EM**，远超不压缩全文 39.39 / 62.37 EM！）证明**句子级抽取潜力巨大**，但 `RECOMP-Extr` 僵化固定选 1–2 句且缺乏上下文与冗余建模，距离上界差距悬殊；（2）跨模型迁移失败（Appendix A.5.3, Table 11）：在 `Flan-UL2` 上训练的压缩器迁移至 `LLaMA-13B` 时，在 TQA 和 HotpotQA 上甚至**不如未微调的原生 Contriever**（TQA: 65.28 vs 65.88；HotpotQA: 33.20 vs 34.60）！

### 6. 主要结论与局限性 (Conclusions & Limitations)
* **主要结论**: 句子级抽取（`RECOMP-Extr`）极快且无生成幻觉，生成式摘要（`RECOMP-Abst`）压缩率极高但速度慢、多跳易产生幻觉；剔除无关文档的选择性增强能有效减少模型误抄率（从 81% 降至 39%）。
* **核心局限性**:
  1. **僵化的固定句数截断（Non-Adaptive Selection）**: `RECOMP-Extr` 对整个数据集死板固定选 1 句或 2 句（Sec. 6 明确承认未在抽取式上实现自适应长度或空输出），面对复杂多跳查询证据不足，面对无关检索又强行塞入噪声。
  2. **孤立单句双塔内积忽略跨句冗余与互补性**: Top-2 句极可能来自两篇重复描述同一跳事实的文档，导致多跳另一跳证据缺失（在文献 [10] 2WikiMultiHopQA 评测中 EM 暴跌至 11.2%，比不压缩 16.1% 還低 4.9 点！）。
  3. **强模型/强数据集耦合训练，跨模型泛化差**: 每个数据集需单独跑大模型打标训练专属压缩器，且不同规模模型参数知识边界不同导致跨模型迁移退化。

### 7. 与目标课题（QACF-RAG）的契合度判定与应用定位 (Suitability Assessment)
* **是否符合本论文需求**: **核心直接契合 & 最核心必比实验基线（RAG 上下文压缩领域的里程碑文献）** —— 契合度评级：**★★★★★**
* **差异剖析与引用定位**:
  * **为什么是 QACF-RAG 的最佳垫脚石**: RECOMP 用 Oracle 实验（NQ 39.39 $\rightarrow$ 60.22 EM）雄辩证明了**句子级抽取压缩**的天花板极高，同时其 `RECOMP-Extr` 暴露出的三大短板——**（1）需要针对特定数据集/LM 微调且跨模型迁移差；（2）仅靠单一稠密向量内积、缺乏词汇精确匹配互补信号；（3）死板固定选 $K$ 句、缺乏跨句冗余过滤与动态预算/空返回机制**——恰恰与我们 **QACF-RAG 的三大核心创新点一一精准对应**！且 `RECOMP-Extr`（110M Contriever 双塔）开源轻量，是极其公平、极具说服力的实验对比基线！
  * **在 *Applied Sciences* 论文中的应用方式**: **Introduction、Related Work、Methodology（Selective Augmentation / Decontextualization 参考）、Experimental Baselines（核心必跑基线！）** 全面深度对标。

---

# 文献 [10]：EXIT — 面向 RAG 增效提速的上下文感知并行抽取式句子压缩

### 1. 精确文献元数据 (Bibliographic Metadata)
* **精确英文标题**: *EXIT: Context-Aware Extractive Compression for Enhancing Retrieval-Augmented Generation*
* **完整作者列表**: Taeho Hwang$^1$, Sukmin Cho$^1$, Soyeong Jeong$^2$, Hoyun Song$^1$, SeungYoon Han$^1$, Jong C. Park$^{1*}$（单位：$^1$School of Computing, $^2$Graduate School of AI, Korea Advanced Institute of Science and Technology - KAIST）
* **发表刊物 / 年份 / 编号**: *Findings of the Association for Computational Linguistics: ACL 2025*, pages 4895–4924, July 27 – August 1, 2025（代码：`https://github.com/ThisIsHwang/EXIT`）。

### 2. 文章主题与研究痛点 (Theme & Research Problem)
* **核心领域**: 面向单步/多跳 RAG 的上下文感知自适应抽取式句子压缩（Context-Aware Adaptive Extractive Sentence Compression）。
* **核心痛点**: 精准指出现有 RAG 上下文压缩的**“精度-延迟两难困境”**：
  1. **生成式压缩延迟灾难**: `RECOMP-Abst`、`CompAct`（Mistral-7B）、`Refiner`（Llama2-7B）采用逐 Token 自回归生成，压缩 5 篇文档耗时高达 1.8s–28s，**比完全不压缩直接让 8B 阅读器读原文（1.0s）还要慢数倍至十余倍**，且存在摘要幻觉与漏掉关键实体问题！
  2. **传统抽取式压缩僵化且割裂上下文**: `RECOMP-Extr` 将句子脱离原段落孤立编码且固定选取少量句子，无法适应查询复杂度与检索质量变化；而 `LongLLMLingua` 等 Token 级方法破坏短语结构、误删关键实体（如 Case Study 3 误删 `"Romania"`）。

### 3. 核心内容与方法架构 (Core Content & Methodology)
提出三阶段即插即用抽取框架 **EXIT**（Fig. 2）：
1. **句子级切分 (Sentence-Level Decomposition)**: 使用 SpaCy 将每篇检索文档 $d_i \in D$ 切分为完整句子集合 $S_i = \{s_{i1}, \dots, s_{in}\}$，从源头保护实体关系与句法完整性。
2. **上下文感知单 Token 并行相关性分类 (Context-Aware Relevance Classification)**:
   * 将 `(查询 q, 完整所属文档段落 d_i, 待评估单句 s_{ij})` 填入分类提示模板（Table 6），输入经 4-bit QLoRA 微调的 **`Gemma-2B-it`** 分类器，仅做**单步单 Token（`"Yes"` / `"No"`）似然预测**（跨所有句子批量并行执行）。
   * **自适应保留策略**: 保留所有相关性概率 $r_{ij} > \tau$（经验设定 $\tau=0.5$）的句子，使保留句数随查询复杂度与检索质量动态伸缩（当所有文档均无关时可自适应输出空上下文，Table 19）。
3. **保序文档重组 (Document Reassembly)**: 将所有入选句子**严格按原文档中的自然顺序重新拼接**（Appendix C.12 Table 16 消融证明“保持原序”优于按得分升序/降序或随机排列）。
4. **三类样本均衡监督训练**: 利用 HotpotQA 人工句子级支撑事实标注构建 42.7 万条训练样本（21.3 万正样本 + 10.7 万同文档困难负样本 Hard-Neg + 10.7 万跨查询随机负样本 Neg），单卡 A100 训练 **约 90 GPU 小时**。

### 4. 理论基础与数学模型 (Theory & Mathematical Formulation)
* **RAG 压缩流水线形式化 (Eqs. 1–3)**:
  $$D = \text{Retriever}(q, \mathcal{C}), \quad D' = \text{Compressor}(q, D) \;\text{s.t.}\; l(D') \ll l(D), \quad a = \text{LLM}(q, D')$$
* **上下文感知单 Token 二分类概率打分 (Eq. 4)**:
  $$r_{ij} = \frac{P(\text{“Yes”} \mid q, d_i, s_{ij})}{P(\text{“Yes”} \mid q, d_i, s_{ij}) + P(\text{“No”} \mid q, d_i, s_{ij})}, \qquad D' = \bigoplus_{r_{ij} > \tau} s_{ij}$$
* **分类器二元交叉熵训练损失 (Eq. 5)**:
  $$\mathcal{L} = -\mathbb{1}_{l=\text{“Yes”}} \log P(\text{“Yes”}) - (1 - \mathbb{1}_{l=\text{“Yes”}}) \log P(\text{“No”})$$

### 5. 实验过程与关键数据 (Experimental Process & Quantitative Findings)
* **实验设置**: 评测单跳（NQ、TQA）、多跳（HotpotQA、2WikiMultiHopQA、MuSiQue）及专业领域（BioASQ 生物医学、COVID-QA）；检索器为 `Contriever-MSMARCO` 与 `BM25`（$k \in \{1, 5, 10, 20, 30\}$）；阅读器为 `Llama-3.1-8B-Instruct`（单卡 A100-80G）、`Llama-3.1-70B-Instruct`（4×A100-80G）与 `GPT-4o`；对比 `Original Docs`、`RECOMP-Abst`、`CompAct`、`Refiner`、`RECOMP-Extr`、`LongLLMLingua` 及 6 种重排器（`bge-m3`、`bge-reranker-v2-gemma`、`RepLLaMA` 等）。
* **核心定量结果**:
  * **精度全面第一且端到端加速 (Table 1, Top-5 Contriever)**:
    * `Llama-3.1-8B-Instruct` 阅读器下：EXIT 仅在 HQA 上训练即可零样本泛化至全部数据集，取得 **37.9 平均 EM / 47.5 平均 F1**（保留约 **31.2%** 即 228.4 tokens），全面超越 Original Docs（34.4 EM / 44.8 F1）、LongLLMLingua（34.8 EM / 43.7 F1）、CompAct（34.2 EM）与 RECOMP-Extr（31.4 EM）；尤其在域外多跳 **2WIKI** 上取得 **24.2 EM**（较原文 16.1 暴涨 **+8.1 点**，较 RECOMP-Extr 11.2 暴涨 **+13.0 点**！）。平均端到端总延迟为 **0.8s**（压缩 0.36s + 阅读 0.43s，比原文 1.03s 快 **23.3%**，比 CompAct 8.4s 快 **10.5 倍**）。
    * `Llama-3.1-70B-Instruct` 阅读器下：Top-5 平均 **42.5 EM / 52.0 F1**，总延迟 **3.5s**（原文 38.8 EM / 8.4s，**提速 2.4 倍且涨 +3.7 EM**）；Top-20 文档下（Table 21）总延迟从原文 **26.0s 降至 4.7s（提速 5.5 倍）**！
    * **大检索集扩展鲁棒性 (Fig. 3)**: HQA 上检索文档从 $k=1$ 增至 $k=30$ 时，EXIT 将 4,497.1 tokens 压缩 86.8% 至 594.4 tokens，EM 从 28.2 单调升至 **33.1**（而 RECOMP 与 Refiner 在高 $k$ 时因噪声混入出现性能倒退）。
  * **揭露其自身算力本质的关键数据 (Table 2, Sec. 6.3)**: DeepSpeed FlopsProfiler 实测显示，在单次查询上，**EXIT 的压缩阶段计算量高达 `35.44 TFLOPs`**（阅读阶段 2.96 TFLOPs），而 **8B 阅读器不压缩直接读原文总共才 `13.04 TFLOPs`**，`RECOMP-Extr` 压缩仅需 **`0.27 TFLOPs`**（相差 **131 倍**）！

### 6. 主要结论与局限性 (Conclusions & Limitations)
* **主要结论**: 句子级粒度 + 段落上下文感知 + 自适应阈值筛选，是解决 RAG 生成式压缩高延迟与 Token 级压缩语义破碎的有效范式，“端到端总延迟而非单纯 Token 数才是衡量 RAG 压缩效率的金标准”（Sec. 6.2）。
* **核心局限性（为我们 QACF-RAG 留出了极其清晰的突破空间！）**:
  1. **巨额算力消耗（35.44 TFLOPs）对边缘端 SLM 设备极不友好**: EXIT 之所以需要 35.44 TFLOPs，是因为如果 5 篇文档共切出 40 个句子，它需要把 `(Query + 整篇原文档 + 第 j 句)` **重复拼接 40 次送入 20 亿参数的 `Gemma-2B` 大模型**！在 80GB SXM4 A100 数据中心显卡上靠超大 Batch 并行掩盖了算力开销（0.36s），但在**算力受限、显存紧缺的边缘端/本地消费级硬件（面向 1.5B–7B SLM 的典型部署环境）**上，额外部署一个 2B LLM 并对每句重复编码整篇文档会导致严重的计算阻塞与显存争抢！
  2. **重度依赖人工句子级标注与 90 A100 GPU 小时监督微调**: 依赖 HotpotQA 人工逐句黄金支撑标注训练 90 小时；在无标注新领域若不训练（Frozen Gemma-2B Zero-shot，Table 13），其在 HQA/2WIKI 上几乎无法压缩 Token（735 $\rightarrow$ 727 tokens，压缩率仅 1%！）。
  3. **完全缺乏跨句子/跨文档冗余过滤（Redundancy Filtering）**: 每个句子在各自文档内**独立并行判断 `"Yes"/"No"`**，若检索出的 Top-10 文档中有 8 篇都包含同一句热门背景答案句，EXIT 会将这 8 句高度雷同的句子**全部判为 `"Yes"` 并悉数塞入上下文**（导致其在 NQ Top-20 时保留了高达 1,001.2 tokens，占原文 34.6%，Table 23）！

### 7. 与目标课题（QACF-RAG）的契合度判定与应用定位 (Suitability Assessment)
* **是否符合本论文需求**: **核心直接契合 & 最直接前沿对标文献（ACL 2025 最新句子级自适应 RAG 压缩 SOTA）** —— 契合度评级：**★★★★★**
* **差异剖析与引用定位**:
  * **战略级学术定位**: EXIT（ACL 2025）是我们撰写 QACF-RAG 论文时**最重要的学术盟友与直接超越对象**：
    * **作为盟友（强力支撑我们的设计哲学）**: 我们可以直接引用 EXIT 的丰富实验证明：（a）**句子级抽取（Sentence-Level Extraction）**在保持实体与句法完整性上全面优于 LLMLingua 系列的 Token 级剪枝，在端到端延迟与抗幻觉上全面碾压生成式压缩；（b）**自适应保留句数（Adaptive Selection）**优于 RECOMP-Extr 的静态固定 Top-$K$；（c）**保序重组（Original Order）**有利于维持篇章连贯性；（d）评估 RAG 压缩必须看**端到端总延迟（压缩时间 + 阅读时间）**。
    * **作为超越对象（凸显 QACF-RAG 的核心原创贡献）**: 我们可以精准切中 EXIT 的三大软肋——**① 35.44 TFLOPs 的 2B 模型重复全段编码开销与 90 A100 小时监督训练门槛，无法适配免训练轻量边缘 SLM；② 各句独立二分类导致严重的跨文档同质句子冗余堆积（如 NQ Top-20 残留逾千 Token）；③ 固定全局硬阈值 $\tau=0.5$ 未结合评分分布形态与目标预算上限做动态截断**。而我们的 **QACF-RAG** 通过**免训练超轻量双信号（词汇精确匹配 + 稠密语义相似度，计算开销降至 `<0.5 TFLOPs` 级）+ 跨文档冗余惩罚机制 + 查询感知自适应动态预算分配**，在零训练成本和极低端侧算力下同时攻克相关性、去重与动态预算三大难题！
  * **在 *Applied Sciences* 论文中的应用方式**: 在 **Introduction、Related Work、Methodology（句子级切分、保序重组、端到端延迟准则参考）以及 Discussion / Baseline Analysis** 中作为最核心的 2025 SOTA 对标文献深入剖析。

---

# 附：十篇文献横向对比总表与 *Applied Sciences*（QACF-RAG）引用布局指南

| 编号 | 文献简称 (发表出处) | 压缩粒度与范式 | 查询感知 | 是否免训练 | 跨文档去重 | 动态预算控制 | 边缘 SLM 友好度与主要瓶颈 | 契合评级 | 建议在 QACF-RAG 论文中的定位 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: | :--- |
| **[01]** | **LLM-DCP** (*IEEE TKDE 2026* / arXiv'25) | Token 级抽取 (MDP+PPO) | 否 | 否 (A800 PPO+8B对齐) | 否 | 步长控制 | 低（训练极重、语法破碎伤 SLM、无视 Query） | ★★★☆☆ | 引言 & 相关工作（最新 RL 动态 Token 压缩代表） |
| **[02]** | **FIT-RAG** (*ACM TOIS 2025*) | 3句滑窗子文档抽取 | 是 | 否 (LoRA-T5+MLP打标) | 否 | 是 (MLP贪心早停) | 中（需目标 LLM 海量打标训练，绑死 3 句块） | ★★★★★ | 引言、相关工作、方法论动机（双信号+动态早停参考） |
| **[03]** | **TeaRAG** (*ACM TOIS 2026*) | 块+KG三元组混合 (PPR) | 是 | 否 (389h建KG+IP-DPO) | 共现图隐式 | 过程步数惩罚 | 低（需全库大模型抽三元组 + 多卡微调骨干） | ★★★★☆ | 引言 & 相关工作（2026 Agentic/Graph 提效路线对比） |
| **[04]** | **SelfCP** (*IPM 2024*) | 软提示连续记忆向量 | 是 | 否 (训练 17M 连接器) | 否 | 否 (固定 12x) | 低（侵入白盒嵌入层；**但实证了 7B 畏惧破碎 Token！**） | ★★★☆☆ | 引言 & 相关工作（软提示代表 + 句子级必要性核心铁证） |
| **[05]** | **FINCH** (*TACL 2024*) | 白盒逐层 KV Cache 筛选 | 是 | **是 (Training-Free)** | 否 | 否 (固定目标 $k$) | 中（免训练，但需改底层算子且仍需全量分块 Prefill） | ★★★☆☆ | 相关工作（免训练白盒 KV 压缩正交对比） |
| **[06]** | **LLMLingua-2** (*ACL Findings 2024*) | 词/Token 级二分类抽取 | 否 | 否 (GPT-4 蒸馏训练) | 否 | 附录 DCR 可选 | 中高（仅 2.1GB/0.4s，但无视 Query 在 RAG 严重丢分） | ★★★★★ | **核心实验基线 1** + 相关工作（轻量任务无关 SOTA） |
| **[07]** | **LongLLMLingua** (*ACL 2024*) | 文档粗筛 + Token 对比 PPL | **是** | 准免训练 (需 7B 压缩器) | 否 | **是 (排名线性预算)** | 低（**46.4 TFLOPs 7B 双前向算力倒挂** + 破坏实体句法） | ★★★★★ | **核心实验基线 2** + 方法论对标（问题感知压缩奠基作） |
| **[08]** | **LLMLingua** (*EMNLP 2023*) | 示例粗筛 + 迭代 Token PPL | 否 | 否 (需 Alpaca 对齐) | 否 | 组件预算分配 | 低（**Eq.(9) 证明 SLM 算力倒挂**；GPT-3.5 都难恢复） | ★★★★☆ | 引言（算力倒挂数学依据 Eq.9）+ 经典基线 |
| **[09]** | **RECOMP** (*ICLR 2024*) | 单句抽取(110M) / T5生成 | **是** | 否 (端任务对比/蒸馏) | 否 | 生成式支持空输出 | 中高（`RECOMP-Extr` 仅 0.27 TFLOPs，但定长僵化且无去重） | ★★★★★ | **核心实验基线 3** + 方法论直接改进靶点 |
| **[10]** | **EXIT** (*ACL Findings 2025*) | 段落感知单句并行分类 | **是** | 否 (90h A100 逐句标注) | **否 (独立判别)** | **是 (阈值自适应)** | 中（精度高，但 **35.4 TFLOPs 2B 重复编码** + 无跨文档去重） | ★★★★★ | **核心实验基线 4 / 头号前沿对标**（句子级自适应 SOTA） |

以上为第 [01]–[10] 篇文献的完整深度解析报告，所有元数据、公式编号与实验数值均已与原始 PDF 逐项核验无误，可直接用于后续文献综述撰写、方法论形式化推导及对比实验设计。