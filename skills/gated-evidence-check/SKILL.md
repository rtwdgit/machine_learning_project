---
name: gated-evidence-check
description: 在本仓库复核门控注意力与三段证据定位实验。用于校验作者示例、核查题单与原始分数、重算换序统计或判断结论的适用范围。
---

# 门控注意力与证据定位核验

从仓库根目录操作。先查看[项目说明](../../README.md)和[实验方案](../../docs/protocol.md)。常用命令、默认结果和复现实例见[复现工作流](../../reproducibility/workflow.md)。已有分数足够回答统计问题时，优先离线复算。

## 复算已有分数

1. 运行 `python -m unittest discover -s tests -v`。对发布版应核查全部检查项。若有跳过，说明对应缺失的数据及尚未验证的结论。
2. 运行 `python scripts/summarize_evidence.py --output-dir .cache/recheck`。比较输出与 [results/evidence/](../../results/evidence/) 中六张 CSV 的数值。系统字体会影响图像文件字节。不要以图片文件是否完全相同代替数据核验。
3. [题单](../../data/evidence/questions.json)含 30 篇文章、60 个问题和 180 个不重复段落。每套模型 540 行候选分数对应 180 次选择。按 `sample`、`rotation`、`position` 核对顺序。同一题的三种排列共同生成 `input_sha256`，应与 [candidates.csv](../../data/evidence/candidates.csv) 一致。
4. 根据原文段号 `paragraph` 与 `gold` 判断命中，分别核对首、中、尾的命中率、同题三次全对和改选次数。三序平均须将每段的三个分数按原段号对齐，再选均值最高者。字母和显示位置均随换序而改变。参考[第 1 题](../../results/evidence/README.md)。
5. 核对事后增加的 `difference` 时，用同一输入中的 `density` 减去 `reference`，不要再乘段长。与原先的对数比值 `lift` 逐条比较，记录两者各自单独选对的次数。
6. 检查 `paired.csv` 的比较方向。先按题计算差值，跨模型比较中的 `model_mean` 对同一题的各模型等权平均。按文章成组重采样，保留同一问题的三个版本。95% 区间包含零时，现有数据不足以确认差异方向。结合候选筛选、模型结构差异和多项比较说明结论边界。
7. 在 [position_effects.csv](../../results/evidence/position_effects.csv) 核对纠正次数减新增错误等于净增命中数。三个位置的净变化之和应等于总体变化。按问题编号和模型检查第 4 题的原段号，防止把显示字母当成原段号。
8. 运行 `python scripts/export_report_data.py --check`。若报告数据与本次测量不一致，先核实结果目录、模型和原题单。重新导出后核对图表和正文中的数字，再编译。

## 核查原文或重跑推理

- 查看题面和候选文本时，运行 `python scripts/prepare_data.py --no-weights --output-dir .cache/prep` 和 `python scripts/build_viewer.py`，再打开 `.cache/evidence-viewer.html`。查看器需要整份题单的原始分数。
- 重跑模型前检查本地缓存。三套权重共约 10.34 GB。按[复现工作流](../../reproducibility/workflow.md)运行 `scripts/prepare_data.py` 和 `scripts/verify_inputs.py`。使用新的输出目录，保留原始结果。
- 首词实验依次运行 `scripts/measure_attention.py` 和 `scripts/verify_heatmaps.py`。主指标排除只能关注自身的首行。作者示例每套模型四个面板，每个面板 64 格。颜色比对只能检验色阶。
- 新题单用 `scripts/build_questions.py` 生成。先核查候选段原文、标注答案和题目的指代。若存在多个可答段、缺少前提或证据与标注不符，在接触新模型结果前更换并记录理由。
- 用 `scripts/run_evidence.py` 逐模型推理。保留分段编码、实际字母顺序和问题前导空格，避免把原段号或标注答案作为提示信息。同一次推理同时读取问题正文和标题 `Question:` 对各段的平均注意力。中断后只补跑缺失模型。抽样试跑时，推理与汇总须匹配题单、模型名和题号。
- 给出分子、分母、对照方式和输入次数。分别说明直接选字母、三序平均、注意力排序和 BM25。首词权重下降、选对证据和生成正确答案是三项不同指标。
