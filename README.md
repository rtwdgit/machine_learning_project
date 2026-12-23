# 门控注意力与多段落证据定位

[实验报告 · PDF](report/gated-attention.pdf)　[LaTeX 源码](report/gated-attention.tex)　[实验设计](docs/protocol.md)　[复现指南](reproducibility/workflow.md)　[GitHub 仓库](https://github.com/rtwdgit/machine_learning_project)

**当语言模型减少对开头的关注，它会更容易找到答案所在的段落吗？** 本项目复现 Qiu 等人在 [NeurIPS 2025 论文](https://proceedings.neurips.cc/paper_files/paper/2025/hash/904e89bb4e632e75fb47f093b620b257-Abstract-Conference.html)中观察到的首词元注意力变化，再用一组换序实验检验它与选段表现的关系。

## 主要结果

在 SQuAD 1.1 开发集的 60 个自然段中，两套门控模型都降低了首词元得到的平均注意力。换成三段选一的任务后，模型最容易漏掉中间段。两套门控模型总命中数相同，正确证据在首段时，逐头门控比逐元素门控多选对 10 题。

| 模型 | 首词元平均权重 | 证据在首段 | 在中段 | 在末段 | 总命中 | 三次均选对 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 无门控 | 53.06% | 53/60 | 21/60 | 37/60 | 111/180 | 11/60 |
| 逐头门控 | 13.53% | 56/60 | 24/60 | 41/60 | 121/180 | 16/60 |
| 逐元素门控 | 7.94% | 46/60 | 27/60 | 48/60 | 121/180 | 19/60 |

首词元权重来自[短文本复测](results/attention/summary.csv)，每段取前 64 个词元，排除只能看自身的首行。原论文图 2 使用 24 层混合专家模型，本项目运行作者公开的 28 层稠密模型，复现范围限于变化方向和排序。[选段结果](results/evidence/summary.csv)来自独立设计的 60 道题，每题轮换三次，直接比较模型输出 A、B、C 的分数。

![正确证据放置位置与选项字母对模型选择的影响](results/evidence/position.png)

## 提问前后的注意力能否帮助选段？

模型先读三段文字，再读问题。用它读到问题标题时对各段的平均注意力作为参照，比较读到问题正文后的变化。两组数值取自同一次前向计算，无需额外训练。每个模型对 60 道题各做三次选择，合计 540 次。

| 单次选段规则 | 三模型合计命中 | 命中率 |
| --- | ---: | ---: |
| 直接比较字母分数 | 353/540 | 65.37% |
| 按问题正文对段落的平均注意力排序 | 487/540 | 90.19% |
| 用正文与标题的注意力之比取自然对数 | 515/540 | 95.37% |
| 用正文注意力减去标题注意力，事后追加对照 | 524/540 | 97.04% |

按文章配对重采样 10,000 次，比值法相对只用问题正文的提升为 **5.19 个百分点**，95% 区间为 2.04 至 8.70。差值法比比值法多命中 9 次，差值的 95% 区间为 −0.56 至 3.89 个百分点，仍包含零。题目来自 30 篇文章，540 次选择共享问题和原文。这组结果只衡量三段中的证据定位能力，不能推断生成答案的正确率。

[方法比较](results/evidence/methods.csv) · [配对区间](results/evidence/paired.csv) · [逐题结果与字段说明](results/evidence/README.md)

## 快速复算

使用 Python 3.10，在仓库根目录运行。安装依赖后可从随仓库发布的原始分数离线重建统计表，无需下载模型。

```shell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/summarize_evidence.py --output-dir .cache/recheck
```

将 `.cache/recheck/` 中的五张 CSV 表与 [results/evidence/](results/evidence/) 比较。只需要表格时可加 `--no-plots`。要逐题核对原文和模型选择，运行以下命令下载公开数据集与分词器，然后打开 `.cache/evidence-viewer.html`。

```shell
python scripts/prepare_data.py --no-weights --output-dir .cache/prep
python scripts/verify_inputs.py --no-models --no-images
python scripts/build_viewer.py
```

从模型推理开始复现时，按[完整流程](reproducibility/workflow.md)准备三套权重，合计约 10.34 GB。原始数据集、模型和包含原文的查看器均保留在本地 `.cache/` 下。

## 项目结构

| 路径 | 内容 |
| --- | --- |
| [src/gated_attention/](src/gated_attention/) | 模型前向计算、题单抽样、选段评分、统计绘图和查看器模板 |
| [scripts/](scripts/) · [tests/](tests/) | 命令行入口与自动化测试 |
| [data/evidence/](data/evidence/) | 固定的 60 道题、筛选记录与候选段特征 |
| [results/attention/](results/attention/) · [results/evidence/](results/evidence/) | 注意力数组、逐次分数、汇总表、热图及对照图 |
| [docs/](docs/) | [论文与作者实现](docs/paper.md)、[相关研究](docs/related-work.md)、[实验约定](docs/protocol.md) |
| [report/](report/) | 课程实验报告与独立的 LaTeX 源文件。在该目录下运行两次 `xelatex gated-attention.tex` 即可重新生成 PDF |
| [reproducibility/](reproducibility/) · [skills/](skills/) | [Agent 对话记录](reproducibility/agent-conversation.md)、[实验工作流](reproducibility/workflow.md)、[项目专属核验技能](skills/gated-evidence-check/SKILL.md) |
