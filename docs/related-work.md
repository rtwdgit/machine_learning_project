# 门控注意力与证据定位的实验参考

截至 2026 年 12 月 13 日，共核对 18 篇原始论文。以 [Qiu 等的 NeurIPS 2025 主会论文](paper.md)为复现对象，其余研究用于设计对照和解释结果。年份按正式发表年计，尚无正式出版信息的工作标为 arXiv 预印本。

| 需要检验的问题 | 采用的处理 | 重点参考 |
| --- | --- | --- |
| 首词权重下降是否伴随更好的定位能力 | 同一批提示同时记录首词注意力和选段结果 | Qiu、Kim、Rizwan 等 |
| 证据在中间时是否更难找 | 保持三段内容固定，轮换位置，分开统计定位和换序稳定性 | Cuconasu、Byerly 等 |
| 位置结果是否混入字母偏好 | 平衡六种展示标签，另记每个字母的选择数，三次打分按原段号对齐 | Lee、Fatemi 等 |
| 除了比较字母输出，还能怎样给段落打分 | 对比提问前后候选段被关注的程度，同时保留关键词检索对照 | Chen、Karypis 等 |

下列数字来自各篇论文的模型和数据。本项目的测试条件见[实验方案](protocol.md)，测量结果见[首词权重汇总](../results/attention/summary.csv)和[证据定位汇总](../results/evidence/summary.csv)。

## 门控与首词注意力

下文的“首词”指模型读到的第一个词元。许多位置都把较高的注意力权重分给同一位置时，就形成了注意力汇聚（attention sink）。本项目分别测量首词分到的权重和模型选对证据段落的比例。

### [Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free](https://proceedings.neurips.cc/paper_files/paper/2025/file/904e89bb4e632e75fb47f093b620b257-Paper-Conference.pdf#page=8)

**Qiu 等，NeurIPS 2025，主论文，图 2、表 4。** 作者在注意力完成加权求和后，用当前词元生成的门值调节输出。无门控、逐头门控和逐元素门控的首词平均权重分别为 46.7%、7.3% 和 4.8%。原图展示 24 层模型，本项目使用公开的 28 层稠密模型和 SQuAD 段落，复现重点是三者的排序和逐层变化。模型配置和测试文本不同，绝对数值可能有差异。

### [When Attention Sink Emerges in Language Models: An Empirical View](https://proceedings.iclr.cc/paper_files/paper/2025/file/f1b04face60081b689ba740d39ea8f37-Paper-Conference.pdf#page=5)

**Gu 等，ICLR 2025，第 3.2–3.3 节、表 1。** 作者统计首词平均权重超过 0.3 的注意力头占比。在自然文本、随机词元、重复同一词元三种输入下，LLaMA3-8B Base 的占比分别为 99.02%、91.23% 和 0%。GPT2-XL 在重复输入下仍有 62.28%。本项目让三个模型读取相同的 64 词元片段，直接比较平均权重，不能与论文的头占比换算。

### [Attention Sinks as Spectral Spikes: A Mechanism Analysis of Gated Attention](https://arxiv.org/pdf/2611.20403#page=6)

**Kim 等，2026 年 arXiv 预印本，图 1、表 1、附录 C。** 作者与本项目使用相同的无门控和逐元素门控权重，取 16 段各 512 词元的 WikiText 文本。逐元素门控后，与注意力汇聚高度相关的表示方向保留了 74.0% 的标准化协方差能量，相关性较弱的方向保留了 94.5%。把各特征的门值取平均后，两组变为 95.7% 和 99.0%。这一对照显示门控会选择性地抑制部分信号，证据定位是否改善还需另测。

### [Attention Sinks: A ‘Catch, Tag, Release’ Mechanism for Embeddings](https://papers.nips.cc/paper_files/paper/2025/file/77cd5a17edf97293eab706caf9bfee39-Paper-Conference.pdf#page=6)

**Zhang 等，NeurIPS 2025，第 4 节、表 1。** 作者用 400 条城市所属国家的真假陈述构建分类器，另用 200 条验证。将 Qwen2.5-7B 句末句号的内部表示拆开后，仅用汇聚相关的标签成分可判对 94.5%，仅用其余成分为 50.0%，完整表示为 83.0%。特定注意力头的汇聚可能携带语义信息。本项目不能单凭首词权重较低就认定模型理解得更好。

### [Why do LLMs attend to the first token?](https://openreview.net/pdf?id=tu4dFUsW5z#page=10)

**Barbero 等，COLM 2025，表 3、第 6 节。** [作者公开版第 10 页](https://arxiv.org/pdf/2504.02732#page=10)也给出了同一组数据。 推理时删去序列起始标记后，Gemma 7B 的 HellaSwag 得分从 80.61 降至 27.35，长度为 4096 词元的 RULER 得分从 82.57 降至 0。作者认为首位汇聚可能限制词元之间过度混合。删除起始标记也改变了输入分布，结果不能直接外推到训练时引入门控的模型。本项目比较权重时保持输入一致。

### [Do New Attention Mechanisms Actually Fix Attention Sinks at Million-Token Context?](https://arxiv.org/html/2609.08574v1)

**Rizwan 等，2026 年 arXiv 预印本，式（1）、表 VIII–IX、表 XII。** 作者用 3 个随机种子训练小模型做符号键值检索，实测最长 768 词元。长度为 96 时，加门控后首词平均权重从 0.316 降至 0.261，检索正确率从 32.0% 变为 28.1%。种子间波动较大，尚不能断言门控导致下降。本项目沿用排除首行的统计口径，并调换同一问题的证据位置，单独检验检索效果。

## 证据位置与干扰段落

### [The Distracting Effect: Understanding Irrelevant Passages in RAG](https://aclanthology.org/2025.acl-long.892.pdf#page=7)

Amiraz 等，ACL 2025 主会，§3.1 式（1）、表 1。作者用模型只读无关段时仍愿作答的概率衡量干扰强度。在 Natural Questions 上，Qwen2.5-7B 只读证据段时答对 82.4%，加入弱、强干扰段后分别为 80.4%、73.7%，两种顺序取平均。本项目按问题与段落的共有词数挑选同篇候选，不能据此断定模型受到的干扰有多强。

### [Do RAG Systems Really Suffer From Positional Bias?](https://aclanthology.org/2025.emnlp-main.1422.pdf#page=3)

Cuconasu 等，EMNLP 2025 主会，表 1。三个问答数据集共抽取 1,500 题，证据固定在五段中的第二段。其余全为弱干扰时，Qwen2.5-7B 答对 79.00%。将一个强干扰段放在第三或第五位时，正确率分别为 73.80%、71.53%。本项目固定同一题的三段内容再轮换位置。轮换时干扰段也移动，不能将全部差异归因于证据位置。

### [Mitigate Position Bias in LLMs via Scaling a Single Hidden States Channel](https://aclanthology.org/2025.findings-acl.316.pdf#page=8)

Yu 等，Findings of ACL 2025，图 5、表 1。作者在计算末词元注意力时缩放一个对位置敏感的隐藏状态通道。在 20 篇文档的问答中，Qwen1.5-7B-Chat 的五个位置平均正确率从 56.8% 升至 58.3%，证据居首时却从 72.4% 降至 67.4%。这一干预与门控机制不同。本项目比较三种模型时需分别查看首、中、尾的定位表现。

### [A Controllable Examination for Long-Context Language Models](https://proceedings.neurips.cc/paper_files/paper/2025/file/7f2e5a0fb94c5abd5a6c22d7fa488024-Paper-Datasets_and_Benchmarks_Track.pdf#page=18)

Yang 等，NeurIPS 2025 数据集与基准赛道，附录 E 图 8。合成传记长度固定，证据位于全文 40%–60% 处。其他人物出现同类属性的概率从 0.2 提到 1.0 时，Qwen2.5-7B-Instruct-1M 的计算得分从 60 降至 39，代词检索从 90 降至 80。干扰效应随任务变化，本项目的三段定位结果不能外推到长文本推理。

### [Self-Consistency Falls Short! The Adverse Effects of Positional Bias on Long-Context Problems](https://aclanthology.org/2026.tacl-1.15.pdf#page=10)

Byerly 和 Khashabi，TACL 2026，第 14 卷，表 1、图 3–4。作者用 NQ-Open 的 2,655 题分别测生成答案和选出证据文档。重复采样后汇总答案时，问答在中间位置较差，定位则随证据后移而下降。在 30 篇文档中证据居末时，近六成题连续 8 次采样都选错文档。本项目只测证据定位，选对段落也不能证明模型答对了原题。

### [Failure Modes in Multi-Hop QA: The Weakest Link Effect and the Recognition Bottleneck](https://aclanthology.org/2026.acl-long.1937.pdf#page=6)

Zhang 等，ACL 2026 主会，§4.1、图 2–3。MuSiQue 的 1,246 题每题有 18 篇文档。两篇证据同在首部、同在中部、分处首部与中部时，Ministral-8B-Instruct 的答案精确匹配率分别为 29.71%、18.67%、21.54%。作者认为较难定位的证据会限制多步推理。本项目每题只有一段证据，不能检验跨文档整合能力。

## 选项偏差与候选段评分

### 从问题词到候选段的注意力

#### [Attention in Large Language Models Yields Efficient Zero-Shot Re-Rankers](https://proceedings.iclr.cc/paper_files/paper/2025/file/b5b1890a7c1a79fe9b32b0f442347089-Paper-Conference.pdf#page=4)

Chen 等，ICLR 2025，§3.2–3.3、图 2、表 4。ICR 对问题词取平均，跨层和注意力头求和，得到每个文档词收到的注意力。再减去用 `N/A` 替换问题时的分数，过滤异常负值，按文档求和。Llama-3.1-8B 在 SciFact 上的前十名排序得分（nDCG@10）为 76.1，去掉校准后为 71.3。本项目借鉴问题到段落的评分方式，三选一命中率与该指标口径不同。

#### [How Calibration Content Shapes Attention-Based Reranking](https://aclanthology.org/2026.findings-emnlp.2176/)

Karypis 等，Findings of EMNLP 2026。以下数字引用[预印本 §2.3、表 1](https://arxiv.org/pdf/2609.17764#page=3)。作者在 SciFact 和 NFCorpus 各抽 80 个问题，每题测试 5 种文档顺序。Qwen3-4B 在 SciFact 上用 `N/A` 校准后，原序与乱序排名的平均 Kendall 相关系数从 0.292 升至 0.437，仍低于完全一致的 1。详细指令也可能让校准过程减掉有用信息。本项目分别检查选对证据的比例和换序后仍选同一段的比例。

### 区分标签偏好、展示顺序和上下文影响

#### [Beyond Output-Level Correction: Tracing Positional Bias to Early-Layer Commitment in Transformer Multiple-Choice Evaluation](https://aclanthology.org/2026.emnlp-main.1059.pdf#page=7)

Lee 与 Lee，EMNLP 2026 主会，§5.4、表 4。在 MMLU 上，Qwen3-4B 只换选项标签时，各层因果效应与常规循环换序结果的相关系数为 0.918。固定标签与内容的对应关系、只换展示顺序时为 −0.955。该结果衡量模型内部效应。若本项目始终用 A、B、C 标记首、中、尾段，换序实验就同时改变了同一段的标签与位置，二者的影响难以分开。

#### [Guided Permutation Scoring (GPS): Option-Order Permutation for Multiple-Choice Question Answering](https://aclanthology.org/2026.findings-emnlp.1290.pdf#page=5)

Fatemi 等，Findings of EMNLP 2026，§4–5、表 1、表 10。GPS 先用正序和倒序估计题目对换序的敏感程度，再用训练过的评分器为敏感题选择排列。CommonsenseQA 的 1,221 道测试题上，Mistral-7B 原序、随机排列和 GPS 的准确率分别为 53.73%、53.15% 和 59.95%。GPS 需要训练样本与隐藏层输出。本项目比较不同顺序时，应按原段号对齐预测，单独列出推理次数。

#### [Mitigating Selection Bias with Node Pruning and Auxiliary Options](https://aclanthology.org/2025.acl-long.259.pdf#page=6)

Choi 等，ACL 2025 主会，§3–4、表 1。作者剪除输出层中与选择偏差相关的节点，并在提示中加入“我不知道”，最终仍从原选项作答。ARC-Challenge 上，Llama-3-8B 两法合用使准确率从 52.3% 升至 65.3%。Mistral-7B 单加选项得 69.8%，合用得 69.5%。收益随模型变化，本项目可对照正确段落处于首、中、尾时的命中率，检验总体得分是否掩盖位置差异。

#### [No-Worse Context-Aware Decoding: Preventing Neutral Regression in Context-Conditioned Generation](https://aclanthology.org/2026.findings-acl.473.pdf)

Tao 与 Agrawal，Findings of ACL 2026，§5.1、表 3、附录 C。作者保留同一问题，分别提供和移除上下文，依据两路预测决定如何生成答案。每组 100 例的消融中，Llama-3.1-8B 在强干扰组无上下文、有上下文和完整方法的准确率分别为 50%、29% 和 31%。该方法需要逐词预测分数。它与 ICR 保留候选段、替换问题的操作相反，本项目应写清每种对照移除了哪部分输入。
