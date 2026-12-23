# 门控注意力与多段落证据定位

[查看 8 页实验报告](report/gated-attention.pdf) · [LaTeX 源码](report/) · [实验设计](docs/protocol.md) · [复现工作流](reproducibility/workflow.md) · [GitHub 仓库](https://github.com/rtwdgit/machine_learning_project)

**模型减少对首词元的关注后，会更容易找到能回答问题的段落吗？** 我们复现了 Qiu 等在 [NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/904e89bb4e632e75fb47f093b620b257-Abstract-Conference.html) 报告的首词元权重下降趋势，再用 60 道问题做换序实验。证据位于中间时，三套模型都最容易选错。按提问前后的注意力比值给段落排序，可以纠正部分错误，但会损失一部分末段命中。

## 原论文方法与复现

注意力头先对值向量加权求和，再用当前位置生成的 Sigmoid 门控制各通道的输出。图中 G1 位于多头拼接之前。首词元权重取自门控前的注意力矩阵。计算细节见[模型实现](src/gated_attention/attention_model.py)和[报告第 1 至 3 页](report/gated-attention.pdf)。

![G1 张量计算。注意力矩阵乘上值矩阵后再乘门值，下方展示逐头广播、逐元素门控和多头拼接](docs/figures/gated-layer.png)

原文图 2 使用 24 层混合专家模型。复现采用作者公开的 28 层稠密模型和 60 个 SQuAD 1.1 自然段，每段取前 64 个词元，排除只能看自身的首行。变化方向与排序一致，绝对值受模型和语料影响。

[逐层权重曲线](results/attention/layer_attention.png) · [示例注意力热图](results/attention/demo_heatmaps.png) · [原始数组](results/attention/attention.npz)

## 证据位置与直接选段

每道问题配三个候选段，循环换序使证据在首、中、末各出现一次。下表首词元权重来自短文本实验，选段指标来自多段落实验。两套门控模型的总命中数相同，证据在首段时逐头门控多选对 10 题。

| 模型 | 首词元平均权重 | 证据在首段 | 在中段 | 在末段 | 总命中 | 三次均选对 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 无门控 | 53.06% | 53/60 | 21/60 | 37/60 | 111/180 | 11/60 |
| 逐头门控 | 13.53% | 56/60 | 24/60 | 41/60 | 121/180 | 16/60 |
| 逐元素门控 | 7.94% | 46/60 | 27/60 | 48/60 | 121/180 | 19/60 |

![正确证据放置位置与选项字母对模型选择的影响](results/evidence/position.png)

## 提问前后的注意力能否帮助选段？

模型先读三段文字，再读问题。用它读到问题标题时对各段的平均注意力作为参照，比较读到问题正文后的变化。两组数值取自同一次前向计算，无需额外训练。每个模型对 60 道题各做三次选择，合计 540 次。

![第 4 题左移一段。因果注意力矩阵中两组查询行对应三个候选段。无门控模型按问题正文注意力选第 38 段，按对数比值选第 39 段](docs/figures/passage-calibration.png)

| 单次选段规则 | 三模型合计命中 | 命中率 |
| --- | ---: | ---: |
| 直接比较字母分数 | 353/540 | 65.37% |
| 按问题正文对段落的平均注意力排序 | 487/540 | 90.19% |
| 用正文与标题的注意力之比取自然对数 | 515/540 | 95.37% |
| 用正文注意力减去标题注意力，事后追加对照 | 524/540 | 97.04% |

按文章配对重采样 10,000 次，比值法相对只用问题正文的提升为 **5.19 个百分点**，95% 区间为 2.04 至 8.70。差值法比比值法多命中 9 次，差值的 95% 区间为 −0.56 至 3.89 个百分点，仍包含零。题目来自 30 篇文章，540 次选择共享问题和原文。这组结果只衡量三段中的证据定位能力，不能推断生成答案的正确率。

![两种校准方法在不同位置的配对命中率差与按文章重采样的区间](results/evidence/position_effects.png)

从问题注意力改成比值校准，首、中、末段的净命中变化分别为 **+14、+31、−17**。第 4 题同时展示了纠正和退步。正确段移到中间时，比值校准纠正了一次错误。正确段位于末尾时，较高的背景注意力反而让它失去第一名。复算细节见[逐题示例](results/evidence/README.md#第-4-题的校准得失)与[分位置统计](results/evidence/position_effects.csv)。

[方法比较](results/evidence/methods.csv) · [配对区间](results/evidence/paired.csv) · [逐题结果与字段说明](results/evidence/README.md)

## 快速复算

使用 Python 3.10，在仓库根目录运行。安装依赖后可从随仓库发布的原始分数离线重建统计表，无需下载模型。

```shell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/summarize_evidence.py --output-dir .cache/recheck
```

将 `.cache/recheck/` 中的六张 CSV 表与 [results/evidence/](results/evidence/) 比较。只需要表格时可加 `--no-plots`。要逐题核对原文和模型选择，运行以下命令下载公开数据集与分词器，然后打开 `.cache/evidence-viewer.html`。

```shell
python scripts/prepare_data.py --no-weights --output-dir .cache/prep
python scripts/verify_inputs.py --no-models --no-images
python scripts/build_viewer.py
```

从模型推理开始复现时，按[完整流程](reproducibility/workflow.md)准备三套权重，合计约 10.34 GB。原始数据集、模型和包含原文的查看器均保留在本地 `.cache/` 下。

## 重新生成报告

在根目录运行 `python scripts/export_report_data.py --check` 核对图表数据。实验结果更改后去掉 `--check` 重新导出，再进入 `report/` 目录执行两次 `xelatex gated-attention.tex`。仓库已提供绘图数据，直接编译只需要完整的 TeX Live 环境。模板与署名版的编译方式见[工作流](reproducibility/workflow.md#编译实验报告)。

## 项目结构

| 路径 | 内容 |
| --- | --- |
| [src/gated_attention/](src/gated_attention/) | 模型前向计算、题单抽样、选段评分、统计绘图和查看器模板 |
| [scripts/](scripts/) · [tests/](tests/) | 命令行入口与自动化测试 |
| [data/evidence/](data/evidence/) | 固定的 60 道题、筛选记录与候选段特征 |
| [results/attention/](results/attention/) · [results/evidence/](results/evidence/) | 注意力数组、逐次分数、汇总表、热图及对照图 |
| [docs/](docs/) | [论文与作者实现](docs/paper.md)、[相关研究](docs/related-work.md)、[实验约定](docs/protocol.md) |
| [report/](report/) | 可打印 PDF、[正文](report/gated-attention.tex)、[TikZ 图形](report/figures.tex)及[由结果导出的数据](report/experiment-data.tex) |
| [reproducibility/](reproducibility/) · [skills/](skills/) | [Agent 对话记录](reproducibility/agent-conversation.md)、[实验工作流](reproducibility/workflow.md)、[项目专属核验技能](skills/gated-evidence-check/SKILL.md) |
