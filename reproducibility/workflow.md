# 实验复现与结果核验

从仓库根目录运行命令。使用 Python 3.10 和 [requirements.txt](../requirements.txt) 中锁定的依赖版本。下载数据时需要 curl。以下命令将复核结果写进 `.cache/`，保留发布版的题单、原始分数、统计表和图形。

| 需要核查的内容 | 需要的材料 | 操作 |
| --- | --- | --- |
| 结果是否能从原始读数复算 | 仓库已包含输入清单、逐层注意力和候选段得分 | 离线复算与测试 |
| 原题、原文和模型选择是否对应 | 另需 SQuAD 1.1 开发集与分词器 | 生成本地查看器 |
| 公开权重能否重现模型读数 | 另需三套模型，权重文件共约 10.34 GB | 重新运行推理 |
| 更换抽题规则、提示或样本 | 新题单和单独的结果目录 | 复核题面，重新计算输入指纹及分数 |

## 离线复算与测试

首次设置环境时执行 `python -m pip install -r requirements.txt`。已安装依赖后，以下命令无需联网，不读取模型权重。

```shell
python -m unittest discover -s tests -v
python scripts/summarize_evidence.py --output-dir .cache/recheck
```

将 `.cache/recheck/` 中的 `summary.csv`、`methods.csv`、`by_question.csv`、`predictions.csv`、`paired.csv` 和 `position_effects.csv` 与[发布版](../results/evidence/)逐项比较。图表可能因系统字体而有所差别。仅核查数据时可追加 `--no-plots`。

- **首词注意力。** 对每段第 2 至第 64 个位置分给首词元的权重取平均，再按层及段落等权平均。无门控、逐头门控和逐元素门控应分别得到 53.06%、13.53% 和 7.94%。首行只能看自身，包含首行时须与另一列结果比较。
- **证据定位。** 每套模型包含 540 个候选分数，对应 180 次选择。按文章内原段号核对预测。三套模型直接选段分别命中 111、121、121 次。注意力首列的变化与证据选对率分别统计。
- **补充对照。** 首轮实验结束后复用已有读数。将问题正文对段落的平均注意力减去标题对该段的平均注意力，与原来的比值法逐条比较。减法命中 524 次，比值法命中 515 次，其中 510 次两者都选对。在 `paired.csv` 中核对 `model_mean` 的区间，同一题的三种排列与三套模型一起参与文章级抽样。

## 生成本地查看器

```shell
python scripts/prepare_data.py --no-weights --output-dir .cache/prep
python scripts/verify_inputs.py --no-models --no-images
python scripts/build_viewer.py
```

双击 `.cache/evidence-viewer.html`。查看器展示完整题单和原文，生成后可离线使用。选择第 1 题并切换顺序，无门控模型依次选中第 42、45、42 段。此题直接选段命中两次，三序平均后选中正确的第 42 段。详见[逐题核查示例](../results/evidence/README.md)。

## 重新运行推理

依据[正式论文和作者代码](../docs/paper.md)，先运行作者示例及 60 段自然文本，再对三段证据定位题单推理。下列命令会下载缺少的文件。准备脚本会复用已下载的权重。

```shell
python scripts/prepare_data.py --output-dir .cache/prep
python scripts/verify_inputs.py --no-images
python scripts/measure_attention.py --input-file .cache/prep/inputs.json --output-dir .cache/attention
python scripts/verify_heatmaps.py --result-dir .cache/attention
python scripts/verify_inputs.py
python scripts/build_questions.py --output-dir .cache/questions
python scripts/run_evidence.py --question-file .cache/questions/questions.json --output-dir .cache/evidence
python scripts/summarize_evidence.py --question-dir .cache/questions --result-dir .cache/evidence --output-dir .cache/evidence
python scripts/build_viewer.py --question-dir .cache/questions --result-dir .cache/evidence
```

1. **区分论文图表和公开权重。** 图 2 使用 24 层混合专家模型，公开权重为 28 层稠密模型。按每个键值组内的实际通道布局拆分逐头门控与逐元素门控。复现重点是相同输入下三个模型的变化方向和相对排序。
2. **对照作者示例。** 核对第 1、7、21、28 层的 12 个热图面板。已发布结果中 768 个中心像素有 765 个同色，另 3 个的颜色通道值相差不超过 1。若差异扩大，依次检查输入词元、层号、门控拆分、因果掩码、色阶和图像尺寸。颜色只反映分级后的结果。
3. **固定题单与输入。** 参考[相关研究](../docs/related-work.md)区分首词汇聚、证据位置和选项偏差。初筛后，Agent 分三组核读 60 题的候选段，替换了 8 道有歧义或标注缺陷的题。原题与修改理由保存在[题单](../data/evidence/questions.json)的 `review` 字段中。核对换题后的 120 个干扰段，只有第 12 题原文第 5 段的 `overlap` 为 0。推理前，检查三序词元的 SHA-256 与[候选特征](../data/evidence/candidates.csv)相符。
4. **对齐评分和统计。** 同题三个版本组成同一批，模型逐层计算，每套模型完成后保存原始分数。按原段号对齐三次得分，比较单次选择、三序均分和关键词检索。若推理中断，可用 `--models` 指定需要补跑的模型。
5. **复核并归档。** 从无本地缓存的仓库副本运行离线测试。核查[实验方案](../docs/protocol.md)、[Agent 对话记录](agent-conversation.md)及[项目技能](../skills/gated-evidence-check/SKILL.md)与当前流程一致。推理日志和历史对话保留当时的入口名。模型、原始数据集和含原文的查看器保存在本机 `.cache/`。

## 试跑或修改抽样

只复测前两题和一种模型时，推理和汇总使用相同的模型名和题号。

```shell
python scripts/run_evidence.py --models baseline --samples 1 2 --output-dir .cache/subset
python scripts/summarize_evidence.py --models baseline --samples 1 2 --result-dir .cache/subset --output-dir .cache/subset
```

更换题库筛选参数时，在 [build_questions.py](../scripts/build_questions.py) 中设定新参数，另存题单和结果。先复核问题是否指代明确、干扰段能否独立回答、答案是否与原文一致，记录替换理由。修改提示或编码后须重新生成题单及候选特征，确保分数与输入指纹对应。发布版测试中的固定样本数与检查值仅适用于原始题单。

## 编译实验报告

[主文件](../report/gated-attention.tex)加载[图形定义](../report/figures.tex)和[实验数据](../report/experiment-data.tex)。三份文件放在同一目录即可用完整的 TeX Live 编译。图 1 用矩阵示意张量形状和门值广播。图 5(a) 用分块示意因果注意力的取值区域，格数不代表实际词元数。图 5(b)、(c) 和表 5 共用[无门控模型的原始分数](../results/evidence/raw/baseline.csv)，图中取第 4 题左移一段的三条记录。核对时应先按原始精度计算对数比值，再四舍五入到三位小数。

从仓库根目录执行以下命令。默认检查现有绘图和表格数据，不下载权重。

```shell
python scripts/export_report_data.py --check
cd report
xelatex -halt-on-error gated-attention.tex
xelatex -halt-on-error gated-attention.tex
```

更改实验结果后，在仓库根目录执行 `python scripts/export_report_data.py` 重新导出，再编译。脚本按原题单的三模型、60 题和第 4 题检查数据。若换题，正文中的数值、文字分析及示例也需要随新的实验修改。

公开版默认保留空白姓名和学号栏。在本机单独编译署名版时，可将下列三行写入同目录的 `student.local.tex`，在空括号内填写个人信息。直接运行两次 `xelatex student.local.tex`，得到 `student.local.pdf`。这两个文件均已由 Git 排除。

```tex
\newcommand{\studentname}{}
\newcommand{\studentid}{}
\input{gated-attention.tex}
```
