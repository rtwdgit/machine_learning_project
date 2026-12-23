# 研究依据与复现范围

Zihan Qiu 等，*Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free*。NeurIPS 2025 主会，DOI 为 10.52202/085713-3345。NeurIPS 列入[中国计算机学会人工智能方向 A 类会议目录](https://www.ccf.org.cn/Academic_Evaluation/AI/)。

- [正式收录页](https://proceedings.neurips.cc/paper_files/paper/2025/hash/904e89bb4e632e75fb47f093b620b257-Abstract-Conference.html)、[正式版全文](https://proceedings.neurips.cc/paper_files/paper/2025/file/904e89bb4e632e75fb47f093b620b257-Paper-Conference.pdf)、[arXiv 版本](https://arxiv.org/abs/2505.06708)
- [作者代码](https://github.com/qiuzh20/gated_attention)、[示例脚本](https://github.com/qiuzh20/gated_attention/blob/main/demo.py)、[本次使用的模型版本](https://huggingface.co/QwQZh/gated_attention/tree/aad415c45ec6b4fa727ef3ff3f4e9f62f958d49b)
- [相关研究](related-work.md)收录主论文及 17 篇相关工作，分别标注正式版本与预印本。

## 两个实验分别回答什么问题

| 实验 | 对照设计 | 可以核查的结果 |
| --- | --- | --- |
| 首词注意力复现 | 依据原文图 2、表 4，对相同的 60 段文本分别运行无门控、逐头门控和逐元素门控模型。另用作者的同一句话核对 12 张热图 | [首词权重汇总](../results/attention/summary.csv)、[逐层数据](../results/attention/by_layer.csv)、[热图比对](../results/attention/demo_comparison.csv) |
| 三段证据定位 | 使用相同的三个模型，在 60 道真实问题上轮换候选段顺序，比较直接选字母与按注意力选段的命中率 | [实验设计](protocol.md)、[逐题结果与字段说明](../results/evidence/README.md) |

原文图 2 使用 24 层混合专家模型。本项目使用作者公开的 28 层稠密模型，评测文本取自 SQuAD 1.1 开发集。复现关注三套模型的变化方向与排序，绝对权重受模型结构和输入文本影响。证据定位属于本项目的扩展实验，选对段落不代表模型能生成正确答案。
